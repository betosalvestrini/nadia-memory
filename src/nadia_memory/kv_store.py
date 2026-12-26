"""Phase 2 KV-cache session persistence: lossless slot compression & kvtc PCA tensor codec."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
import uuid
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_NKV_MAGIC = b"NKV1"
_NKV2_MAGIC = b"NKV2"
_NKV3_MAGIC = b"NKV3"
_CODEC_ZLIB = 1
_CODEC_ZSTD = 2


class SessionSaveCancelled(RuntimeError):
    """Raised when an in-flight KV session save/compression job is cancelled."""


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes via a sibling temp file and os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a sibling temp file and os.replace()."""
    _atomic_write_bytes(path, text.encode("utf-8"))


def _has_zstd() -> bool:
    try:
        import zstandard  # noqa: F401

        return True
    except ImportError:
        return False


class KvCompressionStats(BaseModel):
    """Metadata and measured compression ratio for a persisted KV session."""

    session_id: str
    method: str
    raw_bytes: int
    compressed_bytes: int
    compression_ratio: float
    compress_ms: float = 0.0
    sha256_raw: str = ""
    shuffle_stride: int = 2


def byte_shuffle(data: bytes, stride: int = 2) -> bytes:
    """Reversible byte transpose grouping exponent/MSB bytes together for better DEFLATE."""
    if stride <= 1 or len(data) < stride:
        return data
    n_full = (len(data) // stride) * stride
    body = data[:n_full]
    tail = data[n_full:]
    try:
        import numpy as np

        arr = np.frombuffer(body, dtype=np.uint8).reshape(-1, stride)
        return np.ascontiguousarray(arr.T).tobytes() + tail
    except ImportError:
        return b"".join(body[offset::stride] for offset in range(stride)) + tail


def byte_unshuffle(data: bytes, stride: int = 2) -> bytes:
    """Exact inverse of byte_shuffle."""
    if stride <= 1 or len(data) < stride:
        return data
    n_full = (len(data) // stride) * stride
    rows = n_full // stride
    try:
        import numpy as np

        arr = np.frombuffer(data[:n_full], dtype=np.uint8).reshape(stride, rows)
        return np.ascontiguousarray(arr.T).tobytes() + data[n_full:]
    except ImportError:
        out = bytearray(len(data))
        for offset in range(stride):
            out[offset:n_full:stride] = data[offset * rows : (offset + 1) * rows]
        if n_full < len(data):
            out[n_full:] = data[n_full:]
        return bytes(out)


def parse_llama_f16_slot(raw: bytes) -> tuple[bytes, int, list[tuple[int, int, int, int]]]:
    """Locate contiguous f16 K/V tensor slabs inside a llama-server `qsgg` slot file.

    Returns (prefix_bytes, n_cells, slabs) where each slab tuple is
    (header_offset, ggml_type, size_row, data_offset). Raises ValueError if the
    file is not a supported f16 llama-server slot dump.
    """
    if len(raw) < 64 or raw[:4] != b"qsgg":
        raise ValueError("Not a llama-server qsgg slot file.")

    # Each KV slab starts with <IQ (uint32 ggml_type=1 [F16], uint64 size_row).
    # We find the first offset whose uniform stride tiles the remainder of the
    # file into an even count (2 * n_layer) of identical (1, size_row) headers.
    total = len(raw)
    needle = struct.pack("<I", 1)
    search_pos = 0
    while search_pos < total - 16:
        idx = raw.find(needle, search_pos)
        if idx < 0:
            break
        if idx + 12 <= total:
            _, size_row = struct.unpack_from("<IQ", raw, idx)
            if 128 <= size_row <= 65536 and size_row % 2 == 0:
                hdr_bytes = struct.pack("<IQ", 1, size_row)
                nxt = raw.find(hdr_bytes, idx + 12)
                while nxt != -1:
                    stride = nxt - idx
                    payload_len = stride - 12
                    if payload_len > 0 and payload_len % size_row == 0:
                        rem = total - idx
                        if rem % stride == 0:
                            n_slabs = rem // stride
                            if n_slabs >= 2 and n_slabs % 2 == 0:
                                ok = True
                                slabs: list[tuple[int, int, int, int]] = []
                                for s_idx in range(n_slabs):
                                    s_off = idx + s_idx * stride
                                    if raw[s_off : s_off + 12] != hdr_bytes:
                                        ok = False
                                        break
                                    slabs.append((s_off, 1, size_row, s_off + 12))
                                if ok:
                                    n_cells = payload_len // size_row
                                    return raw[:idx], n_cells, slabs
                    nxt = raw.find(hdr_bytes, nxt + 12)
        search_pos = idx + 1

    raise ValueError(
        "Slot file does not contain contiguous f16 K/V slabs; "
        "launch llama-server with -ctk f16 -ctv f16 to enable kvtc-slot compression."
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class KvSessionStore:
    """Disk-backed lossless KV-cache slot store using byte-shuffled DEFLATE (.nkv)."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)

    def _nkv_path(self, session_id: str) -> Path:
        return self.base_dir / f"{session_id}.nkv"

    def _meta_path(self, session_id: str) -> Path:
        return self.base_dir / f"{session_id}.meta.json"

    def cleanup_stale_tmp_files(self) -> int:
        """Remove orphaned *.tmp.* files left behind by interrupted atomic writes."""
        if not self.base_dir.exists():
            return 0
        removed = 0
        for candidate in self.base_dir.glob("*.tmp.*"):
            if candidate.is_file():
                try:
                    candidate.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    continue
        return removed

    def save_slot_file(
        self,
        session_id: str,
        raw_slot_path: Path,
        shuffle_stride: int = 1,
        level: int = 1,
        remove_raw: bool = False,
        compression: str = "auto",
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> KvCompressionStats:
        """Compress a llama-server slot .bin file losslessly into <session_id>.nkv.

        Supports `compression="auto"` (prefers optional zstandard NKV3, falls back to
        zlib NKV1), `"zstd"`, or `"zlib"`. Writes atomically via temp file + replace.
        """
        comp_mode = compression.strip().lower()
        if comp_mode not in {"auto", "zstd", "zlib"}:
            raise ValueError(
                f"Unsupported compression '{compression}'. Use 'auto', 'zstd', or 'zlib'."
            )
        if comp_mode == "auto":
            use_zstd = _has_zstd()
        elif comp_mode == "zstd":
            if not _has_zstd():
                raise ImportError(
                    "zstandard is required for compression='zstd'. "
                    "Install via 'pip install nadia-memory[zstd]'."
                )
            use_zstd = True
        else:
            use_zstd = False

        if cancel_event is not None and cancel_event.is_set():
            raise SessionSaveCancelled(f"Session save cancelled before read: {session_id}")
        if progress_cb is not None:
            progress_cb(0.1, "reading")

        raw_path = Path(raw_slot_path)
        raw = raw_path.read_bytes()
        sha_raw = _sha256_bytes(raw)
        stride = max(shuffle_stride, 1)

        if cancel_event is not None and cancel_event.is_set():
            raise SessionSaveCancelled(f"Session save cancelled before compress: {session_id}")

        t0 = time.perf_counter()
        shuffled = byte_shuffle(raw, stride=stride)
        if use_zstd:
            import zstandard

            compressed_payload = zstandard.ZstdCompressor(level=level).compress(shuffled)
            header = struct.pack("<4sBBHQ", _NKV3_MAGIC, _CODEC_ZSTD, stride, 0, len(raw))
            method = f"byte_shuffle({stride})+zstd(L{level})"
        else:
            compressed_payload = zlib.compress(shuffled, level=level)
            header = struct.pack("<4sBQ", _NKV_MAGIC, stride, len(raw))
            method = f"byte_shuffle({stride})+zlib(L{level})"
        blob = header + compressed_payload
        compress_ms = round((time.perf_counter() - t0) * 1000, 2)

        if cancel_event is not None and cancel_event.is_set():
            raise SessionSaveCancelled(f"Session save cancelled before write: {session_id}")
        if progress_cb is not None:
            progress_cb(0.8, "writing")

        self.base_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(self._nkv_path(session_id), blob)

        ratio = round(len(raw) / max(len(blob), 1), 3)
        stats = KvCompressionStats(
            session_id=session_id,
            method=method,
            raw_bytes=len(raw),
            compressed_bytes=len(blob),
            compression_ratio=ratio,
            compress_ms=compress_ms,
            sha256_raw=sha_raw,
            shuffle_stride=stride,
        )
        _atomic_write_text(self._meta_path(session_id), stats.model_dump_json(indent=2))
        if remove_raw:
            raw_path.unlink(missing_ok=True)
        if progress_cb is not None:
            progress_cb(1.0, "done")
        return stats

    def save_kvtc_slot_file(
        self,
        session_id: str,
        raw_slot_path: Path,
        rank_ratio: float = 0.25,
        bits: int = 4,
        level: int = 1,
        remove_raw: bool = False,
        k_rank_ratio: float | None = None,
        v_rank_ratio: float | None = None,
        k_bits: int | None = None,
        v_bits: int | None = None,
        sink_tokens: int = 8,
        recent_tokens: int = 64,
        use_randomized_svd: bool = True,
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> KvCompressionStats:
        """Transform-code a real f16 llama-server slot .bin file into an NKV2 container.

        Supports asymmetric K vs V budgets (first half of slabs = K, second half = V),
        sink/recent token verbatim preservation (KVT2), fast randomized SVD, cooperative
        cancellation, progress callbacks, and atomic writes.
        """
        import numpy as np

        if cancel_event is not None and cancel_event.is_set():
            raise SessionSaveCancelled(f"KVT2 save cancelled before read: {session_id}")
        if progress_cb is not None:
            progress_cb(0.05, "reading")

        raw_path = Path(raw_slot_path)
        raw = raw_path.read_bytes()
        sha_raw = _sha256_bytes(raw)
        kr = rank_ratio if k_rank_ratio is None else k_rank_ratio
        vr = rank_ratio if v_rank_ratio is None else v_rank_ratio
        kb = bits if k_bits is None else k_bits
        vb = bits if v_bits is None else v_bits

        t0 = time.perf_counter()
        prefix, n_cells, slabs = parse_llama_f16_slot(raw)
        n_layers = len(slabs) // 2
        total_slabs = max(len(slabs), 1)
        parts: list[bytes] = [
            struct.pack("<4sIII", _NKV2_MAGIC, len(prefix), n_cells, len(slabs)),
            prefix,
        ]
        for s_idx, (_, ggml_type, size_row, data_off) in enumerate(slabs):
            if cancel_event is not None and cancel_event.is_set():
                raise SessionSaveCancelled(
                    f"KVT2 save cancelled at slab {s_idx}/{total_slabs}: {session_id}"
                )
            dim = size_row // 2
            slab_nbytes = n_cells * size_row
            is_key = s_idx < n_layers
            arr = (
                np.frombuffer(raw[data_off : data_off + slab_nbytes], dtype=np.float16)
                .reshape(n_cells, dim)
                .astype(np.float32)
            )
            chunk, _ = compress_kv_tensor(
                arr,
                rank_ratio=kr if is_key else vr,
                bits=kb if is_key else vb,
                zlib_level=level,
                sink_tokens=sink_tokens,
                recent_tokens=recent_tokens,
                use_randomized_svd=use_randomized_svd,
            )
            parts.append(struct.pack("<IQI", ggml_type, size_row, len(chunk)))
            parts.append(chunk)
            if progress_cb is not None:
                progress_cb(
                    round(0.05 + 0.90 * ((s_idx + 1) / total_slabs), 4),
                    f"compressing_slab_{s_idx + 1}_of_{total_slabs}",
                )
        blob = b"".join(parts)
        compress_ms = round((time.perf_counter() - t0) * 1000, 2)

        if cancel_event is not None and cancel_event.is_set():
            raise SessionSaveCancelled(f"KVT2 save cancelled before write: {session_id}")

        self.base_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(self._nkv_path(session_id), blob)

        ratio = round(len(raw) / max(len(blob), 1), 3)
        if kr == vr and kb == vb:
            method = f"kvtc-slot(r={kr},b={kb},s={sink_tokens}/{recent_tokens})+zlib(L{level})"
        else:
            method = (
                f"kvtc-slot(K={kr}/{kb}b,V={vr}/{vb}b,s={sink_tokens}/{recent_tokens})"
                f"+zlib(L{level})"
            )
        stats = KvCompressionStats(
            session_id=session_id,
            method=method,
            raw_bytes=len(raw),
            compressed_bytes=len(blob),
            compression_ratio=ratio,
            compress_ms=compress_ms,
            sha256_raw=sha_raw,
            shuffle_stride=0,
        )
        _atomic_write_text(self._meta_path(session_id), stats.model_dump_json(indent=2))
        if remove_raw:
            raw_path.unlink(missing_ok=True)
        if progress_cb is not None:
            progress_cb(1.0, "done")
        return stats

    def restore_slot_file(
        self,
        session_id: str,
        target_slot_path: Path,
    ) -> tuple[Path, float]:
        """Decompress <session_id>.nkv (NKV1 lossless or NKV2 kvtc-slot) to target_slot_path."""
        nkv_path = self._nkv_path(session_id)
        if not nkv_path.exists():
            raise FileNotFoundError(f"Saved KV session not found: {session_id}")
        blob = nkv_path.read_bytes()
        if len(blob) >= 16 and blob[:4] == _NKV2_MAGIC:
            import numpy as np

            t0 = time.perf_counter()
            _, prefix_len, n_cells, n_slabs = struct.unpack("<4sIII", blob[:16])
            pos = 16
            prefix = blob[pos : pos + prefix_len]
            pos += prefix_len
            rebuilt: list[bytes] = [prefix]
            for _ in range(n_slabs):
                ggml_type, size_row, chunk_len = struct.unpack_from("<IQI", blob, pos)
                pos += 16
                chunk = blob[pos : pos + chunk_len]
                pos += chunk_len
                recon = decompress_kv_tensor(chunk).astype(np.float16)
                expected_elems = n_cells * (size_row // 2)
                if recon.size != expected_elems:
                    raise ValueError(
                        f"NKV2 slab size mismatch for {session_id}: "
                        f"{recon.size} != {expected_elems}"
                    )
                rebuilt.append(struct.pack("<IQ", ggml_type, size_row))
                rebuilt.append(recon.tobytes())
            raw = b"".join(rebuilt)
            decompress_ms = round((time.perf_counter() - t0) * 1000, 2)

            meta_path = self._meta_path(session_id)
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                expected_len = meta.get("raw_bytes")
                if expected_len and len(raw) != expected_len:
                    raise ValueError(
                        f"NKV2 length mismatch for {session_id}: {len(raw)} != {expected_len}"
                    )
            out_path = Path(target_slot_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw)
            return out_path, decompress_ms

        if len(blob) >= 16 and blob[:4] == _NKV3_MAGIC:
            _, codec_id, stride, _, raw_len = struct.unpack("<4sBBHQ", blob[:16])
            t0 = time.perf_counter()
            if codec_id == _CODEC_ZSTD:
                try:
                    import zstandard
                except ImportError as exc:
                    raise ImportError(
                        "zstandard is required to restore NKV3 zstd session "
                        f"'{session_id}'. Install via 'pip install nadia-memory[zstd]'."
                    ) from exc
                shuffled = zstandard.ZstdDecompressor().decompress(
                    blob[16:], max_output_size=raw_len
                )
            elif codec_id == _CODEC_ZLIB:
                shuffled = zlib.decompress(blob[16:])
            else:
                raise ValueError(f"Unsupported NKV3 codec id {codec_id} for session: {session_id}")
            raw = byte_unshuffle(shuffled, stride=stride)
            decompress_ms = round((time.perf_counter() - t0) * 1000, 2)
        elif len(blob) >= 13 and blob[:4] == _NKV_MAGIC:
            _, stride, raw_len = struct.unpack("<4sBQ", blob[:13])
            t0 = time.perf_counter()
            shuffled = zlib.decompress(blob[13:])
            raw = byte_unshuffle(shuffled, stride=stride)
            decompress_ms = round((time.perf_counter() - t0) * 1000, 2)
        else:
            raise ValueError(f"Invalid NKV container header for session: {session_id}")

        if len(raw) != raw_len:
            raise ValueError(
                f"Decompressed length mismatch for {session_id}: {len(raw)} != {raw_len}"
            )

        meta_path = self._meta_path(session_id)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            expected_sha = meta.get("sha256_raw")
            if expected_sha and _sha256_bytes(raw) != expected_sha:
                raise ValueError(f"SHA-256 integrity check failed for session: {session_id}")

        out_path = Path(target_slot_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
        return out_path, decompress_ms

    def list_sessions(self) -> list[KvCompressionStats]:
        if not self.base_dir.exists():
            return []
        sessions: list[KvCompressionStats] = []
        for meta_file in sorted(self.base_dir.glob("*.meta.json")):
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                sessions.append(KvCompressionStats.model_validate(raw))
            except (json.JSONDecodeError, OSError, ValueError):
                continue
        return sessions

    def delete_session(self, session_id: str) -> bool:
        removed = False
        for path in (self._nkv_path(session_id), self._meta_path(session_id)):
            if path.exists():
                path.unlink()
                removed = True
        return removed


def _compute_pca_basis(centered: Any, rank: int, use_randomized_svd: bool) -> Any:
    import numpy as np

    n_tokens, dim = centered.shape
    if use_randomized_svd and min(n_tokens, dim) > rank + 24:
        oversample = 16
        k = min(dim, rank + oversample)
        rng = np.random.default_rng(0)
        omega = rng.standard_normal((dim, k), dtype=np.float32)
        y = centered @ omega
        q_mat, _ = np.linalg.qr(y, mode="reduced")
        b_mat = q_mat.T @ centered
        _, _, vt = np.linalg.svd(b_mat, full_matrices=False)
    else:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return vt[:rank].astype(np.float16)


def compress_kv_tensor(
    tensor: Any,
    rank_ratio: float = 0.25,
    bits: int = 8,
    zlib_level: int = 6,
    sink_tokens: int = 0,
    recent_tokens: int = 0,
    use_randomized_svd: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """Transform-coded KVTC-style tensor compression: optional sink/recent + PCA + quant + DEFLATE.

    Requires numpy (optional dependency). Accepts a 2D float array of shape (tokens, dim).
    Emits `KVT2` when sink/recent rows are preserved verbatim, else `KVTC`.
    """
    import numpy as np

    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D KV tensor (tokens, dim), got shape {arr.shape}")
    if bits not in {4, 8}:
        raise ValueError("bits must be 4 or 8")

    t0 = time.perf_counter()
    n_tokens, dim = arr.shape
    raw_bytes = int(arr.nbytes)

    use_sink = (sink_tokens > 0 or recent_tokens > 0) and (
        n_tokens > sink_tokens + recent_tokens + 16
    )
    if use_sink:
        s_tok = max(0, sink_tokens)
        r_tok = max(0, recent_tokens)
        sink_arr = arr[:s_tok].astype(np.float16)
        recent_arr = arr[n_tokens - r_tok :].astype(np.float16) if r_tok > 0 else arr[:0].astype(
            np.float16
        )
        mid = arr[s_tok : n_tokens - r_tok] if r_tok > 0 else arr[s_tok:]
    else:
        s_tok = 0
        r_tok = 0
        sink_arr = arr[:0].astype(np.float16)
        recent_arr = arr[:0].astype(np.float16)
        mid = arr

    m_tokens = mid.shape[0]
    rank = max(1, min(dim, m_tokens, int(round(min(dim, m_tokens) * rank_ratio))))

    mean = mid.mean(axis=0, keepdims=True)
    centered = mid - mean
    basis = _compute_pca_basis(centered, rank, use_randomized_svd=use_randomized_svd)
    coords = centered @ basis.astype(np.float32).T  # (m_tokens, rank)

    c_min = float(coords.min())
    c_max = float(coords.max())
    scale = (c_max - c_min) / float((1 << bits) - 1) if c_max > c_min else 1.0
    q = np.clip(np.round((coords - c_min) / scale), 0, (1 << bits) - 1).astype(np.uint8)

    if bits == 4:
        flat = q.reshape(-1)
        if len(flat) % 2 == 1:
            flat = np.concatenate([flat, np.array([0], dtype=np.uint8)])
        packed_q = ((flat[0::2] << 4) | (flat[1::2] & 0x0F)).tobytes()
    else:
        packed_q = q.tobytes()

    if use_sink:
        header = struct.pack(
            "<4sIIIIIBff",
            b"KVT2",
            n_tokens,
            dim,
            rank,
            s_tok,
            r_tok,
            bits,
            c_min,
            scale,
        )
        payload = (
            sink_arr.tobytes()
            + recent_arr.tobytes()
            + mean.astype(np.float16).tobytes()
            + basis.tobytes()
            + packed_q
        )
    else:
        header = struct.pack(
            "<4sIIIBff",
            b"KVTC",
            n_tokens,
            dim,
            rank,
            bits,
            c_min,
            scale,
        )
        payload = mean.astype(np.float16).tobytes() + basis.tobytes() + packed_q
    blob = header + zlib.compress(payload, level=zlib_level)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    # Measure reconstruction fidelity honestly
    recon = decompress_kv_tensor(blob)
    mse = float(np.mean((arr - recon) ** 2))
    denom = float(np.linalg.norm(arr) * np.linalg.norm(recon))
    cos_sim = float(np.sum(arr * recon) / denom) if denom > 0 else 0.0

    return blob, {
        "raw_bytes": raw_bytes,
        "compressed_bytes": len(blob),
        "compression_ratio": round(raw_bytes / max(len(blob), 1), 2),
        "rank": rank,
        "bits": bits,
        "sink_tokens": s_tok,
        "recent_tokens": r_tok,
        "compress_ms": elapsed_ms,
        "mse": round(mse, 6),
        "cosine_similarity": round(cos_sim, 5),
    }


def decompress_kv_tensor(blob: bytes) -> Any:
    """Reconstruct a float32 2D KV tensor from a KVTC or KVT2 byte blob."""
    import numpy as np

    if len(blob) >= 33 and blob[:4] == b"KVT2":
        _, n_tokens, dim, rank, s_tok, r_tok, bits, c_min, scale = struct.unpack(
            "<4sIIIIIBff", blob[:33]
        )
        payload = zlib.decompress(blob[33:])
        sink_nbytes = s_tok * dim * 2
        recent_nbytes = r_tok * dim * 2
        pos = 0
        sink_arr = (
            np.frombuffer(payload[pos : pos + sink_nbytes], dtype=np.float16)
            .reshape(s_tok, dim)
            .astype(np.float32)
        )
        pos += sink_nbytes
        recent_arr = (
            np.frombuffer(payload[pos : pos + recent_nbytes], dtype=np.float16)
            .reshape(r_tok, dim)
            .astype(np.float32)
        )
        pos += recent_nbytes
        mid_payload = payload[pos:]
        m_tokens = n_tokens - s_tok - r_tok
    elif len(blob) >= 25 and blob[:4] == b"KVTC":
        _, n_tokens, dim, rank, bits, c_min, scale = struct.unpack("<4sIIIBff", blob[:25])
        mid_payload = zlib.decompress(blob[25:])
        s_tok = 0
        r_tok = 0
        sink_arr = None
        recent_arr = None
        m_tokens = n_tokens
    else:
        raise ValueError("Invalid KVTC/KVT2 header")

    mean_nbytes = dim * 2
    basis_nbytes = rank * dim * 2
    mean = (
        np.frombuffer(mid_payload[:mean_nbytes], dtype=np.float16)
        .reshape(1, dim)
        .astype(np.float32)
    )
    basis = (
        np.frombuffer(mid_payload[mean_nbytes : mean_nbytes + basis_nbytes], dtype=np.float16)
        .reshape(rank, dim)
        .astype(np.float32)
    )
    q_bytes = mid_payload[mean_nbytes + basis_nbytes :]
    total_vals = m_tokens * rank
    if bits == 4:
        packed = np.frombuffer(q_bytes, dtype=np.uint8)
        hi = (packed >> 4) & 0x0F
        lo = packed & 0x0F
        q = np.empty(packed.size * 2, dtype=np.uint8)
        q[0::2] = hi
        q[1::2] = lo
        q = q[:total_vals]
    else:
        q = np.frombuffer(q_bytes, dtype=np.uint8)[:total_vals]

    coords = q.reshape(m_tokens, rank).astype(np.float32) * scale + c_min
    mid_recon = coords @ basis + mean
    if sink_arr is None or recent_arr is None:
        return mid_recon
    parts = [p for p in (sink_arr, mid_recon, recent_arr) if p.shape[0] > 0]
    return np.concatenate(parts, axis=0)
