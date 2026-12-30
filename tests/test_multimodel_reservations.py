"""Tests for multi-model VRAM-aware & pinned memory reservations."""

from __future__ import annotations

import pytest

from nadia_memory import MemoryReservationManager


def test_vram_and_pinned_reservations() -> None:
    mgr = MemoryReservationManager(budget_gb=24.0, vram_budget_gb=12.0)
    assert mgr.can_fit(6.0, vram_gb=4.0) is True
    r1 = mgr.reserve("general", 4.0, vram_gb=2.0, pinned=True)
    r2 = mgr.reserve("coding", 10.0, vram_gb=8.0, pinned=False)
    assert mgr.used_gb == 14.0
    assert mgr.remaining_gb == 10.0
    assert mgr.used_vram_gb == 10.0
    assert mgr.remaining_vram_gb == 2.0
    assert mgr.can_fit(2.0, vram_gb=4.0) is False
    assert len(mgr.list_reservations()) == 2
    assert r1.pinned is True
    assert r2.pinned is False

    with pytest.raises(MemoryError, match="VRAM"):
        mgr.reserve("extra", 1.0, vram_gb=3.0)

    mgr.release(r2.reservation_id)
    assert mgr.remaining_vram_gb == 10.0
    assert mgr.can_fit(2.0, vram_gb=4.0) is True
