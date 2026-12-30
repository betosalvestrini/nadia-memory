"""Model residency planning, MoE admission, and memory reservation tracking."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from nadia_profiler.models import HardwareProfile, MemoryBudget, StorageClass
from pydantic import BaseModel, Field


class ResidencyPlan(BaseModel):
    """Per-model memory residency policy emitted before launching a backend."""

    use_mmap: bool = True
    use_mlock: bool = False
    cpu_moe: bool = False
    n_cpu_moe: int | None = None
    moe_cache_mib: int | None = None
    moe_cache_cpu_share: float | None = None
    storage_throttle_policy: Literal["none", "sata_conservative", "hdd_strict"] = "none"
    ubatch_size: int | None = None
    admitted: bool = True
    reason: str
    warnings: list[str] = Field(default_factory=list)


class MemoryReservation(BaseModel):
    """Tracked memory reservation held by a loaded model or sidecar."""

    reservation_id: str
    owner: str
    reserved_gb: float = Field(gt=0)
    vram_gb: float = Field(default=0.0, ge=0)
    pinned: bool = False


class MemoryReservationManager:
    """In-process reservation tracker enforcing safe RAM (and optional VRAM) budgets."""

    def __init__(self, budget_gb: float, vram_budget_gb: float | None = None) -> None:
        self.budget_gb = budget_gb
        self.vram_budget_gb = vram_budget_gb
        self._reservations: dict[str, MemoryReservation] = {}

    @property
    def used_gb(self) -> float:
        return round(sum(r.reserved_gb for r in self._reservations.values()), 3)

    @property
    def remaining_gb(self) -> float:
        return round(max(self.budget_gb - self.used_gb, 0.0), 3)

    @property
    def used_vram_gb(self) -> float:
        return round(sum(r.vram_gb for r in self._reservations.values()), 3)

    @property
    def remaining_vram_gb(self) -> float | None:
        if self.vram_budget_gb is None:
            return None
        return round(max(self.vram_budget_gb - self.used_vram_gb, 0.0), 3)

    def can_fit(self, ram_gb: float, vram_gb: float = 0.0) -> bool:
        if ram_gb > self.remaining_gb:
            return False
        if self.vram_budget_gb is not None and vram_gb > (self.remaining_vram_gb or 0.0):
            return False
        return True

    def list_reservations(self) -> list[MemoryReservation]:
        return list(self._reservations.values())

    def reserve(
        self,
        owner: str,
        amount_gb: float,
        *,
        vram_gb: float = 0.0,
        pinned: bool = False,
    ) -> MemoryReservation:
        if amount_gb > self.remaining_gb:
            raise MemoryError(
                f"Cannot reserve {amount_gb:.2f} GB for '{owner}': "
                f"only {self.remaining_gb:.2f} GB remaining in budget."
            )
        if self.vram_budget_gb is not None and vram_gb > (self.remaining_vram_gb or 0.0):
            raise MemoryError(
                f"Cannot reserve {vram_gb:.2f} GB VRAM for '{owner}': "
                f"only {self.remaining_vram_gb:.2f} GB VRAM remaining."
            )
        rid = f"res-{uuid.uuid4().hex[:8]}"
        entry = MemoryReservation(
            reservation_id=rid,
            owner=owner,
            reserved_gb=amount_gb,
            vram_gb=max(vram_gb, 0.0),
            pinned=pinned,
        )
        self._reservations[rid] = entry
        return entry

    def release(self, reservation_id: str) -> None:
        self._reservations.pop(reservation_id, None)

    @contextmanager
    def hold(
        self,
        owner: str,
        amount_gb: float,
        *,
        vram_gb: float = 0.0,
        pinned: bool = False,
    ) -> Iterator[MemoryReservation]:
        """Context manager that reserves memory and guarantees release on exit."""
        res = self.reserve(owner, amount_gb, vram_gb=vram_gb, pinned=pinned)
        try:
            yield res
        finally:
            self.release(res.reservation_id)


def plan_residency(
    profile: HardwareProfile,
    budget: MemoryBudget,
    disk_gb: float,
    active_ram_gb: float,
    is_moe: bool = False,
    gpu_layers: int = 0,
) -> ResidencyPlan:
    """Determine safe mmap/mlock/MoE-cache settings for a specific model load."""
    warnings: list[str] = []
    use_mmap = True
    use_mlock = False
    moe_cache_mib: int | None = None
    moe_cache_cpu_share: float | None = None
    cpu_moe = False
    n_cpu_moe: int | None = None
    storage_throttle_policy: Literal["none", "sata_conservative", "hdd_strict"] = "none"
    ubatch_size: int | None = None
    admitted = active_ram_gb <= profile.total_ram_gb * 0.90

    if not admitted:
        warnings.append(
            f"Active RAM ({active_ram_gb:.2f} GB) exceeds safe host ceiling "
            f"({profile.total_ram_gb * 0.90:.2f} GB)."
        )

    if is_moe:
        # Never lock memory for MoE models larger than RAM; OS mmap paging handles cold experts.
        use_mlock = False
        if profile.storage_class == StorageClass.HDD:
            storage_throttle_policy = "hdd_strict"
            ubatch_size = 128
            warnings.append("MoE model backed by HDD: expect severe stalls on cold-expert reads.")
        elif profile.storage_class == StorageClass.SATA_SSD:
            storage_throttle_policy = "sata_conservative"
            ubatch_size = 256
            warnings.append("MoE model backed by SATA SSD: cold-expert reads slower than NVMe.")

        if gpu_layers > 0:
            # Keep MoE expert FFNs on CPU/mmap while offloading attention/shared layers + hot cache.
            cpu_moe = True
            cache_gb = max(min(budget.active_weights_gb * 0.5, 4.0), 0.5)
            moe_cache_mib = int(cache_gb * 1024)
            moe_cache_cpu_share = 0.75
            reason = (
                f"MoE hybrid mmap residency (--cpu-moe + GPU attention + {moe_cache_mib} MiB "
                "expert cache, cpu_share=0.75)."
            )
        else:
            reason = (
                "MoE CPU-only residency via OS mmap (mlock disabled; GPU expert cache "
                "flags omitted without GPU layers)."
            )
    else:
        fits_for_mlock = disk_gb <= profile.available_ram_gb * 0.85
        use_mlock = bool(budget.allow_mlock and fits_for_mlock)
        if profile.ram_tier.value == "4gb" and ubatch_size is None:
            ubatch_size = 256
        reason = (
            "Dense model pinned via mlock + mmap."
            if use_mlock
            else "Dense model loaded via mmap (mlock disabled)."
        )

    return ResidencyPlan(
        use_mmap=use_mmap,
        use_mlock=use_mlock,
        cpu_moe=cpu_moe,
        n_cpu_moe=n_cpu_moe,
        moe_cache_mib=moe_cache_mib,
        moe_cache_cpu_share=moe_cache_cpu_share,
        storage_throttle_policy=storage_throttle_policy,
        ubatch_size=ubatch_size,
        admitted=admitted,
        reason=reason,
        warnings=warnings,
    )
