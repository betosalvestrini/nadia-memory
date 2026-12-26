"""N.A.D.I.A. Layer 4 (Service 4): Memory, MoE Residency & KV Session Persistence."""

from nadia_memory.kv_store import (
    KvCompressionStats,
    KvSessionStore,
    SessionSaveCancelled,
    byte_shuffle,
    byte_unshuffle,
    compress_kv_tensor,
    decompress_kv_tensor,
    parse_llama_f16_slot,
)
from nadia_memory.moe_telemetry import ClassLruTracker, MoeCacheTelemetry
from nadia_memory.residency import (
    MemoryReservation,
    MemoryReservationManager,
    ResidencyPlan,
    plan_residency,
)

__version__ = "0.1.0"

__all__ = [
    "ClassLruTracker",
    "KvCompressionStats",
    "KvSessionStore",
    "SessionSaveCancelled",
    "MemoryReservation",
    "MemoryReservationManager",
    "MoeCacheTelemetry",
    "ResidencyPlan",
    "byte_shuffle",
    "byte_unshuffle",
    "compress_kv_tensor",
    "decompress_kv_tensor",
    "parse_llama_f16_slot",
    "plan_residency",
]
