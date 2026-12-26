# AGENTS.md — nadia-memory

**Layer 4 (Service 4)** of [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA): storage-aware model residency policies (`mmap`, `mlock`, MoE expert cache sizing) and memory reservation tracking.

- **Dependencies**: `pydantic>=2.7`, `nadia-profiler`.
- **Key exports**: `plan_residency`, `ResidencyPlan`, `MemoryReservation`, `MemoryReservationManager` (including `.hold(owner, amount_gb)` context manager).

## Commands
```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

## Invariants
- Never enable `use_mlock=True` for MoE models or models exceeding safe RAM headroom.
- Only emit `moe_cache_mib` and `moe_cache_cpu_share` when `gpu_layers > 0`.
- Always release transient worker reservations (`with mgr.hold(...)`) even on exceptions.
