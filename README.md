<p align="center">
  <img src="assets/logo.jpg" alt="nadia-memory Pixel-Art Shiba Inu Logo" width="180" />
</p>

# nadia-memory

**N.A.D.I.A. Layer 4 (Service 4) — Memory & MoE Residency Manager**

Storage-aware model residency policies (`mmap`, `mlock`, GPU expert cache sizing) and memory reservation accounting. Prevents `--mlock` from fighting oversized or disk-streamed MoE models and only emits `--moe-cache-mib` / `--moe-cache-cpu-share` when GPU layers are actually enabled.

Part of the [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA) ecosystem.

## License

MIT — see [LICENSE](LICENSE).
