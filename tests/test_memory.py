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


def test_kvtc_slot_nkv2_roundtrip_on_qsgg_f16_blob(tmp_path) -> None:
    import struct

    import numpy as np

    from nadia_memory import KvSessionStore, parse_llama_f16_slot

    rng = np.random.default_rng(7)
    n_cells, dim, n_slabs = 128, 128, 4  # 2 layers K + 2 layers V
    size_row = dim * 2
    prefix = b"qsgg" + b"\x00" * 124
    parts = [prefix]
    orig_slabs = []
    for _ in range(n_slabs):
        mat = (
            rng.normal(0, 1, size=(n_cells, 6)).astype(np.float32)
            @ rng.normal(0, 1, size=(6, dim)).astype(np.float32)
        ).astype(np.float16)
        orig_slabs.append(mat)
        parts.append(struct.pack("<IQ", 1, size_row))
        parts.append(mat.tobytes())
    raw = b"".join(parts)

    parsed_prefix, parsed_cells, slabs = parse_llama_f16_slot(raw)
    assert parsed_prefix == prefix
    assert parsed_cells == n_cells
    assert len(slabs) == n_slabs

    slot_file = tmp_path / "slot_f16.bin"
    slot_file.write_bytes(raw)
    store = KvSessionStore(tmp_path / "sessions")
    stats = store.save_kvtc_slot_file(
        "kvtc-demo",
        slot_file,
        rank_ratio=0.125,
        bits=4,
        sink_tokens=0,
        recent_tokens=0,
        remove_raw=True,
    )
    assert not slot_file.exists()
    assert stats.method.startswith("kvtc-slot(")
    assert stats.compression_ratio >= 5.0

    restored_path, dec_ms = store.restore_slot_file("kvtc-demo", tmp_path / "restored_f16.bin")
    assert dec_ms >= 0.0
    restored = restored_path.read_bytes()
    assert len(restored) == len(raw)
    assert restored[: len(prefix)] == prefix

    _, _, r_slabs = parse_llama_f16_slot(restored)
    assert len(r_slabs) == n_slabs
    for orig, (_, _, _, d_off) in zip(orig_slabs, r_slabs, strict=True):
        recon = np.frombuffer(
            restored[d_off : d_off + n_cells * size_row], dtype=np.float16
        ).reshape(n_cells, dim).astype(np.float32)
        o32 = orig.astype(np.float32)
        cos = float(np.sum(o32 * recon) / (np.linalg.norm(o32) * np.linalg.norm(recon)))
        assert cos >= 0.94


def test_kvt2_sink_recent_and_asymmetric_kvtc_slot(tmp_path) -> None:
    import struct

    import numpy as np

    from nadia_memory import KvSessionStore, compress_kv_tensor, decompress_kv_tensor

    rng = np.random.default_rng(19)
    n_cells, dim, n_slabs = 256, 128, 4
    size_row = dim * 2
    kv = (
        rng.normal(0, 1, size=(n_cells, 6)).astype(np.float32)
        @ rng.normal(0, 1, size=(6, dim)).astype(np.float32)
    ).astype(np.float16).astype(np.float32)

    blob, stats = compress_kv_tensor(
        kv,
        rank_ratio=0.125,
        bits=4,
        sink_tokens=8,
        recent_tokens=32,
        use_randomized_svd=True,
    )
    assert blob[:4] == b"KVT2"
    assert stats["sink_tokens"] == 8 and stats["recent_tokens"] == 32
    recon = decompress_kv_tensor(blob)
    assert np.allclose(recon[:8], kv[:8], atol=1e-2)
    assert np.allclose(recon[-32:], kv[-32:], atol=1e-2)

    prefix = b"qsgg" + b"\x00" * 60
    parts = [prefix]
    for _ in range(n_slabs):
        parts.append(struct.pack("<IQ", 1, size_row))
        parts.append(kv.astype(np.float16).tobytes())
    raw_file = tmp_path / "asym_f16.bin"
    raw_file.write_bytes(b"".join(parts))

    store = KvSessionStore(tmp_path / "sessions")
    s_stats = store.save_kvtc_slot_file(
        "asym-demo",
        raw_file,
        k_rank_ratio=0.5,
        v_rank_ratio=0.25,
        k_bits=8,
        v_bits=4,
        sink_tokens=8,
        recent_tokens=32,
    )
    assert "K=0.5/8b,V=0.25/4b" in s_stats.method
    out_path, _ = store.restore_slot_file("asym-demo", tmp_path / "asym_restored.bin")
    assert len(out_path.read_bytes()) == raw_file.stat().st_size


def test_class_lru_tracker_and_storage_throttling() -> None:
    import os

    from nadia_memory import ClassLruTracker

    tracker = ClassLruTracker(storage_class=StorageClass.SATA_SSD, capacity_experts=2)
    assert tracker.record_expert_access(0, 1) is False
    assert tracker.record_expert_access(0, 2) is False
    assert tracker.record_expert_access(0, 1) is True
    assert tracker.record_expert_access(0, 3) is False  # evicts (0, 2)
    assert tracker.record_expert_access(0, 2) is False
    assert tracker.class_lru_hit_rate == 0.2

    assert tracker.classify_pressure(20.0) == ("ok", None)
    assert tracker.classify_pressure(100.0) == ("elevated", 256)
    assert tracker.classify_pressure(220.0) == ("throttled", 256)

    tel = tracker.sample_process(os.getpid())
    assert tel.backend_pid == os.getpid()
    assert tel.rss_gib is not None and tel.rss_gib > 0

    profile_sata = simulate_profile(16, StorageClass.SATA_SSD, channels=2, os_name="windows")
    plan_sata = plan_residency(
        profile_sata,
        compute_memory_budget(profile_sata),
        disk_gb=10.5,
        active_ram_gb=6.5,
        is_moe=True,
        gpu_layers=99,
    )
    assert plan_sata.cpu_moe is True
    assert plan_sata.storage_throttle_policy == "sata_conservative"
    assert plan_sata.ubatch_size == 256

    profile_hdd = simulate_profile(16, StorageClass.HDD, channels=1, os_name="linux")
    plan_hdd = plan_residency(
        profile_hdd,
        compute_memory_budget(profile_hdd),
        disk_gb=19.0,
        active_ram_gb=8.5,
        is_moe=True,
        gpu_layers=0,
    )
    assert plan_hdd.cpu_moe is False
    assert plan_hdd.storage_throttle_policy == "hdd_strict"
    assert plan_hdd.ubatch_size == 128


def test_kv_session_store_zstd_nkv3_roundtrip_and_zlib_compat(tmp_path) -> None:
    import hashlib

    from nadia_memory import KvSessionStore

    pytest.importorskip("zstandard")
    raw = (b"\x01\x3c\x02\x3c\x03\x3c\x04\x3c" * 4096) + b"\x55\xaa"
    raw_file = tmp_path / "slot_zstd.bin"
    raw_file.write_bytes(raw)

    store = KvSessionStore(tmp_path / "sessions")
    z_stats = store.save_slot_file("sess-zstd", raw_file, compression="zstd", level=1)
    assert "zstd(L1)" in z_stats.method
    assert z_stats.sha256_raw == hashlib.sha256(raw).hexdigest()
    assert (tmp_path / "sessions" / "sess-zstd.nkv").read_bytes()[:4] == b"NKV3"
    z_out, _ = store.restore_slot_file("sess-zstd", tmp_path / "out_zstd.bin")
    assert z_out.read_bytes() == raw

    l_stats = store.save_slot_file("sess-zlib", raw_file, compression="zlib", level=1)
    assert "zlib(L1)" in l_stats.method
    assert (tmp_path / "sessions" / "sess-zlib.nkv").read_bytes()[:4] == b"NKV1"
    l_out, _ = store.restore_slot_file("sess-zlib", tmp_path / "out_zlib.bin")
    assert l_out.read_bytes() == raw

    with pytest.raises(ValueError, match="Unsupported compression"):
        store.save_slot_file("sess-bad", raw_file, compression="lz4")


def test_kv_session_store_atomic_writes_progress_cancel_and_recovery(tmp_path) -> None:
    import struct
    import threading

    import numpy as np

    from nadia_memory import KvSessionStore, SessionSaveCancelled

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    stale_tmp = sessions_dir / "orphan.nkv.tmp.1234.deadbeef"
    stale_tmp.write_bytes(b"partial")

    store = KvSessionStore(sessions_dir)
    assert store.cleanup_stale_tmp_files() == 1
    assert not stale_tmp.exists()

    rng = np.random.default_rng(19)
    n_cells, dim, n_slabs = 96, 128, 4
    size_row = dim * 2
    parts = [b"qsgg" + b"\x00" * 60]
    for _ in range(n_slabs):
        mat = (
            rng.normal(0, 1, size=(n_cells, 4)).astype(np.float32)
            @ rng.normal(0, 1, size=(4, dim)).astype(np.float32)
        ).astype(np.float16)
        parts.append(struct.pack("<IQ", 1, size_row))
        parts.append(mat.tobytes())
    raw_file = tmp_path / "atomic_f16.bin"
    raw_file.write_bytes(b"".join(parts))

    progress_events: list[float] = []

    def _on_prog(p: float, _stage: str) -> None:
        progress_events.append(p)

    stats = store.save_kvtc_slot_file(
        "atomic-ok",
        raw_file,
        k_rank_ratio=0.5,
        v_rank_ratio=0.25,
        k_bits=4,
        v_bits=4,
        sink_tokens=8,
        recent_tokens=32,
        progress_cb=_on_prog,
    )
    assert stats.compression_ratio > 1.0
    assert progress_events and progress_events[-1] == 1.0
    assert progress_events == sorted(progress_events)
    assert list(sessions_dir.glob("*.tmp.*")) == []

    # Cancellation before completion leaves no partial .nkv or .meta.json files.
    cancel = threading.Event()

    def _cancel_mid(p: float, _stage: str) -> None:
        if p >= 0.25:
            cancel.set()

    with pytest.raises(SessionSaveCancelled):
        store.save_kvtc_slot_file(
            "atomic-cancelled",
            raw_file,
            k_rank_ratio=0.5,
            v_rank_ratio=0.25,
            k_bits=4,
            v_bits=4,
            sink_tokens=8,
            recent_tokens=32,
            progress_cb=_cancel_mid,
            cancel_event=cancel,
        )
    assert not (sessions_dir / "atomic-cancelled.nkv").exists()
    assert not (sessions_dir / "atomic-cancelled.meta.json").exists()
    assert list(sessions_dir.glob("*.tmp.*")) == []
