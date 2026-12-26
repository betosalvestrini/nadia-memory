"""Unit tests for nadia-memory."""

from __future__ import annotations

import pytest
from nadia_profiler import StorageClass, compute_memory_budget, simulate_profile

from nadia_memory import MemoryReservationManager, plan_residency


def test_moe_cpu_disables_mlock_and_gpu_cache_flags() -> None:
    profile = simulate_profile(16, StorageClass.NVME, channels=2, os_name="linux")
    budget = compute_memory_budget(profile)
    plan = plan_residency(
        profile, budget, disk_gb=19.0, active_ram_gb=8.5, is_moe=True, gpu_layers=0
    )
    assert plan.use_mmap is True
    assert plan.use_mlock is False
    assert plan.moe_cache_mib is None
    assert plan.moe_cache_cpu_share is None


def test_moe_gpu_enables_cache_mib_and_share() -> None:
    profile = simulate_profile(16, StorageClass.NVME, channels=2, os_name="linux")
    budget = compute_memory_budget(profile)
    plan = plan_residency(
        profile, budget, disk_gb=19.0, active_ram_gb=8.5, is_moe=True, gpu_layers=99
    )
    assert plan.use_mlock is False
    assert plan.moe_cache_mib is not None and plan.moe_cache_mib >= 512
    assert plan.moe_cache_cpu_share == 0.75


def test_reservation_manager() -> None:
    mgr = MemoryReservationManager(budget_gb=2.5)
    r = mgr.reserve("llm", 1.5)
    assert mgr.remaining_gb == 1.0
    with pytest.raises(MemoryError):
        mgr.reserve("huge-stt", 1.5)
    mgr.release(r.reservation_id)
    assert mgr.remaining_gb == 2.5


def test_reservation_manager_hold_context_manager() -> None:
    mgr = MemoryReservationManager(budget_gb=2.5)
    with mgr.hold("ocr-worker", 0.25) as res:
        assert res.owner == "ocr-worker"
        assert mgr.remaining_gb == 2.25
    assert mgr.remaining_gb == 2.5

    with pytest.raises(RuntimeError, match="boom"):
        with mgr.hold("stt-worker", 0.5):
            assert mgr.remaining_gb == 2.0
            raise RuntimeError("boom")
    assert mgr.remaining_gb == 2.5
