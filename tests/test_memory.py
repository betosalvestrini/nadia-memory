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


def test_kv_session_store_lossless_roundtrip_and_shuffle(tmp_path) -> None:
    import hashlib

    from nadia_memory import KvSessionStore, byte_shuffle, byte_unshuffle

    # Structured 16-bit-like KV stream where MSB repeats heavily
    raw = (b"\x01\x3c\x02\x3c\x03\x3c\x04\x3c" * 2048) + b"\xaa"
    assert byte_unshuffle(byte_shuffle(raw, stride=2), stride=2) == raw

    raw_file = tmp_path / "slot0.bin"
    raw_file.write_bytes(raw)
    store = KvSessionStore(tmp_path / "sessions")
    stats = store.save_slot_file("sess-1", raw_file, shuffle_stride=2, remove_raw=True)
    assert not raw_file.exists()
    assert stats.compression_ratio > 5.0
    assert stats.sha256_raw == hashlib.sha256(raw).hexdigest()
    assert len(store.list_sessions()) == 1

    restored_path, dec_ms = store.restore_slot_file("sess-1", tmp_path / "restored.bin")
    assert dec_ms >= 0.0
    assert restored_path.read_bytes() == raw
    assert store.delete_session("sess-1") is True
    assert store.list_sessions() == []


def test_kvtc_tensor_compression_ratio_and_fidelity() -> None:
    import numpy as np

    from nadia_memory import compress_kv_tensor, decompress_kv_tensor

    rng = np.random.default_rng(42)
    # Realistic low-rank attention KV matrix (512 tokens x 128 head dim)
    latent = rng.normal(0, 1, size=(512, 8)).astype(np.float32)
    proj = rng.normal(0, 1, size=(8, 128)).astype(np.float32)
    kv = latent @ proj

    blob, stats = compress_kv_tensor(kv, rank_ratio=0.125, bits=4)
    assert stats["compression_ratio"] >= 5.0
    assert stats["cosine_similarity"] >= 0.95
    recon = decompress_kv_tensor(blob)
    assert recon.shape == kv.shape
