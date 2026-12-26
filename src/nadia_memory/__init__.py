"""N.A.D.I.A. Layer 4 (Service 4): Memory & MoE Residency Manager."""

from nadia_memory.residency import (
    MemoryReservation,
    MemoryReservationManager,
    ResidencyPlan,
    plan_residency,
)

__version__ = "0.1.0"

__all__ = [
    "MemoryReservation",
    "MemoryReservationManager",
    "ResidencyPlan",
    "plan_residency",
]
