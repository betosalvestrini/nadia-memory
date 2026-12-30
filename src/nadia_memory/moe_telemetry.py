"""Phase 3 ClassLRU hot-expert cache telemetry and dynamic storage-pressure throttling."""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Literal

import psutil
from nadia_profiler.models import StorageClass
from pydantic import BaseModel, Field

StoragePressure = Literal["ok", "elevated", "throttled"]

_STORAGE_THRESHOLDS_MB_S: dict[StorageClass, tuple[float, float]] = {
    StorageClass.NVME: (400.0, 900.0),
    StorageClass.SATA_SSD: (80.0, 180.0),
    StorageClass.HDD: (25.0, 60.0),
    StorageClass.UNKNOWN: (100.0, 250.0),
}

_THROTTLE_UBATCH: dict[StorageClass, int] = {
    StorageClass.NVME: 512,
    StorageClass.SATA_SSD: 256,
    StorageClass.HDD: 128,
    StorageClass.UNKNOWN: 256,
}


class MoeCacheTelemetry(BaseModel):
    """Live MoE expert-streaming and storage-pressure telemetry snapshot."""

    backend_pid: int | None = None
    rss_gib: float | None = None
    disk_read_bytes_total: int | None = None
    disk_read_mb_s: float = 0.0
    estimated_hit_rate: float | None = None
    class_lru_hit_rate: float | None = None
    storage_class: str = StorageClass.UNKNOWN.value
    storage_pressure: StoragePressure = "ok"
    recommended_ubatch: int | None = None
    notes: list[str] = Field(default_factory=list)


def _proc_tree_rss_and_io(pid: int) -> tuple[int, int | None]:
    rss_total = 0
    read_bytes: int | None = None
    try:
        parent = psutil.Process(pid)
        procs = [parent, *parent.children(recursive=True)]
    except psutil.Error:
        return 0, None

    for proc in procs:
        try:
            rss_total += proc.memory_info().rss
        except psutil.Error:
            pass
        try:
            io = proc.io_counters()
            read_bytes = (read_bytes or 0) + int(io.read_bytes)
        except (psutil.Error, AttributeError, OSError):
            pass
    return rss_total, read_bytes


class ClassLruTracker:
    """Tracks ClassLRU hot-expert hits and live process disk-read pressure for MoE streaming."""

    def __init__(
        self,
        storage_class: StorageClass = StorageClass.UNKNOWN,
        capacity_experts: int = 256,
    ) -> None:
        self.storage_class = storage_class
        self.capacity_experts = max(1, capacity_experts)
        self._hot_ring: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._last_pid: int | None = None
        self._cached_proc: psutil.Process | None = None
        self._last_read_bytes: int | None = None
        self._last_sample_ts: float | None = None

    def record_expert_access(self, layer: int, expert_id: int) -> bool:
        """Record an expert activation; returns True on hot-ring cache hit."""
        key = (layer, expert_id)
        if key in self._hot_ring:
            self._hot_ring[key] += 1
            self._hot_ring.move_to_end(key)
            self._hits += 1
            return True

        self._misses += 1
        self._hot_ring[key] = 1
        if len(self._hot_ring) > self.capacity_experts:
            self._hot_ring.popitem(last=False)
        return False

    @property
    def class_lru_hit_rate(self) -> float | None:
        total = self._hits + self._misses
        if total == 0:
            return None
        return round(self._hits / total, 4)

    def classify_pressure(self, disk_read_mb_s: float) -> tuple[StoragePressure, int | None]:
        elevated, throttled = _STORAGE_THRESHOLDS_MB_S.get(
            self.storage_class, _STORAGE_THRESHOLDS_MB_S[StorageClass.UNKNOWN]
        )
        if disk_read_mb_s >= throttled:
            return "throttled", _THROTTLE_UBATCH.get(self.storage_class, 256)
        if disk_read_mb_s >= elevated:
            return "elevated", _THROTTLE_UBATCH.get(self.storage_class, 256)
        return "ok", None

    def sample_process(
        self,
        backend_pid: int | None,
        active_bytes_per_token: int | None = None,
        tokens_delta: int = 0,
    ) -> MoeCacheTelemetry:
        """Sample live backend process-tree RSS and disk IO to estimate MoE pressure."""
        notes: list[str] = []
        if backend_pid is None:
            return MoeCacheTelemetry(
                storage_class=self.storage_class.value,
                class_lru_hit_rate=self.class_lru_hit_rate,
                notes=["No backend process PID attached."],
            )

        now = time.perf_counter()
        if self._last_pid != backend_pid or self._cached_proc is None:
            try:
                self._cached_proc = psutil.Process(backend_pid)
            except psutil.Error:
                self._cached_proc = None
        rss_bytes = 0
        read_bytes: int | None = None
        if self._cached_proc is not None:
            try:
                procs = [self._cached_proc, *self._cached_proc.children(recursive=True)]
                for proc in procs:
                    try:
                        rss_bytes += proc.memory_info().rss
                    except psutil.Error:
                        pass
                    try:
                        io = proc.io_counters()
                        read_bytes = (read_bytes or 0) + int(io.read_bytes)
                    except (psutil.Error, AttributeError, OSError):
                        pass
            except psutil.Error:
                self._cached_proc = None
                rss_bytes, read_bytes = _proc_tree_rss_and_io(backend_pid)
        disk_read_mb_s = 0.0
        read_delta = 0

        if (
            read_bytes is not None
            and self._last_pid == backend_pid
            and self._last_read_bytes is not None
            and self._last_sample_ts is not None
            and now > self._last_sample_ts
        ):
            dt = now - self._last_sample_ts
            read_delta = max(0, read_bytes - self._last_read_bytes)
            disk_read_mb_s = round((read_delta / (1024**2)) / dt, 2)
        elif read_bytes is None:
            notes.append("Process IO counters unavailable on this platform/permission level.")

        self._last_pid = backend_pid
        self._last_read_bytes = read_bytes
        self._last_sample_ts = now

        est_hit_rate: float | None = None
        if active_bytes_per_token and tokens_delta > 0 and read_bytes is not None:
            expected_bytes = active_bytes_per_token * tokens_delta
            miss_ratio = min(1.0, max(0.0, read_delta / max(expected_bytes, 1)))
            est_hit_rate = round(1.0 - miss_ratio, 4)

        pressure, rec_ubatch = self.classify_pressure(disk_read_mb_s)
        if pressure == "throttled":
            notes.append(
                f"Disk read rate ({disk_read_mb_s:.1f} MB/s) exceeds {self.storage_class.value} "
                f"throttle ceiling; recommend -ub {rec_ubatch}."
            )
        elif pressure == "elevated":
            notes.append(
                f"Elevated disk read rate ({disk_read_mb_s:.1f} MB/s) on "
                f"{self.storage_class.value}; monitor cold-expert paging."
            )

        return MoeCacheTelemetry(
            backend_pid=backend_pid,
            rss_gib=round(rss_bytes / (1024**3), 3),
            disk_read_bytes_total=read_bytes,
            disk_read_mb_s=disk_read_mb_s,
            estimated_hit_rate=est_hit_rate,
            class_lru_hit_rate=self.class_lru_hit_rate,
            storage_class=self.storage_class.value,
            storage_pressure=pressure,
            recommended_ubatch=rec_ubatch,
            notes=notes,
        )
