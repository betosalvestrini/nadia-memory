<p align="center">
  <img src="assets/logo.jpg" alt="nadia-memory Pixel-Art Shiba Inu Logo" width="180" />
</p>

# nadia-memory

**N.A.D.I.A. Layer 4 (Service 4) — Memory & MoE Residency Manager**

Storage-aware model residency policies (`mmap`, `mlock`, GPU expert cache sizing) and deterministic memory reservation accounting. Prevents `--mlock` from fighting oversized or disk-streamed MoE models and only emits `--moe-cache-mib` / `--moe-cache-cpu-share` when GPU layers are actually enabled.

Part of the [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA) ecosystem — embed it inside any multi-model or sidecar orchestrator running on tight RAM.

## Why Use It Standalone?
- Only depends on `pydantic>=2.7` and `nadia-profiler`.
- Safe `mmap`/`mlock`/MoE-cache rules tailored to `NVMe` vs. `SATA SSD` vs. `HDD`.
- Context-managed `MemoryReservationManager.hold(owner, amount_gb)` guarantees transient OCR/STT/TTS workers release their budget even on exceptions.

## Install

```bash
pip install git+https://github.com/betosalvestrini/nadia-memory.git
# Or for local development:
pip install -e ".[dev]"
```

## Quickstart (Embed in Your Own Project)

```python
from nadia_memory import MemoryReservationManager, plan_residency
from nadia_profiler import StorageClass, compute_memory_budget, simulate_profile

profile = simulate_profile(16, StorageClass.NVME, channels=2, os_name="linux")
budget = compute_memory_budget(profile)

# 1. Plan safe residency for a large MoE model
plan = plan_residency(
    profile,
    budget,
    disk_gb=19.0,
    active_ram_gb=8.5,
    is_moe=True,
    gpu_layers=0,  # CPU-only -> mlock disabled, GPU cache flags omitted
)
print(plan.use_mmap, plan.use_mlock, plan.moe_cache_mib, plan.reason)

# 2. Enforce transient worker memory budgets safely
mgr = MemoryReservationManager(budget_gb=budget.total_model_budget_gb)
llm_res = mgr.reserve("llm-main", 2.0)

with mgr.hold("ocr-worker", 0.25):
    print("Remaining during OCR:", mgr.remaining_gb, "GB")

print("Remaining after OCR exit:", mgr.remaining_gb, "GB")
mgr.release(llm_res.reservation_id)
```

## KV-Cache Session Persistence & Compression (Phase 2)

```python
from pathlib import Path
from nadia_memory import KvSessionStore, compress_kv_tensor, decompress_kv_tensor

# 1. Lossless byte-shuffled DEFLATE store for llama-server slot .bin files
store = KvSessionStore(Path("./kv_sessions"))
stats = store.save_slot_file("session-1", Path("./kv_slots/slot0.bin"), remove_raw=True)
print(f"Ratio: {stats.compression_ratio}x | SHA-256: {stats.sha256_raw[:12]}")
restored_path, dec_ms = store.restore_slot_file("session-1", Path("./kv_slots/slot0.bin"))

# 2. Optional numpy KVTC-style PCA + int4/int8 + DEFLATE tensor codec
# blob, t_stats = compress_kv_tensor(kv_matrix, rank_ratio=0.25, bits=4)
# recon = decompress_kv_tensor(blob)
```

## Key Public API

| Symbol | Purpose |
| :--- | :--- |
| `plan_residency(...)` | Emit `ResidencyPlan` (`use_mmap`, `use_mlock`, `moe_cache_mib`, `moe_cache_cpu_share`, `admitted`, `warnings`) |
| `MemoryReservationManager` | Track active reservations (`reserve`, `release`, `hold` context manager, `used_gb`, `remaining_gb`) |
| `MemoryReservation` | Active reservation record (`reservation_id`, `owner`, `reserved_gb`) |
| `ResidencyPlan` | Policy output model |

## Ecosystem

| Layer | Repository | Role |
| :--- | :--- | :--- |
| Layer 1 | [nadia-profiler](https://github.com/betosalvestrini/nadia-profiler) | Hardware probe & memory governor |
| Layer 2 | [nadia-router](https://github.com/betosalvestrini/nadia-router) | CPU/GPU/NPU execution dispatcher |
| Layer 3 | [nadia-compute](https://github.com/betosalvestrini/nadia-compute) | Backend adapters & prebuilt installer |
| Layer 4 | **nadia-memory** (this repo) | `mmap`/`mlock`/MoE residency & reservations |
| Layer 5 | [nadia-vision](https://github.com/betosalvestrini/nadia-vision) | Zero-residency optical OCR recall |
| Layer 6 | [nadia-voice](https://github.com/betosalvestrini/nadia-voice) | On-demand VAD/STT/TTS voice contracts |
| Orchestrator | [NADIA](https://github.com/betosalvestrini/NADIA) | CLI, catalogs, web search, gateway |

## Test

```bash
ruff check src tests
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
