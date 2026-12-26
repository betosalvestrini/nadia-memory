"""Phase 2 KV-cache session persistence: lossless slot compression & kvtc PCA tensor codec."""

from __future__ import annotations

import hashlib
import json
import struct
import time
import zlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_NKV_MAGIC = b"NKV1"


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
    # Slice-stride transpose is C-fast in Python.
    return b"".join(body[offset::stride] for offset in range(stride)) + tail


def byte_unshuffle(data: bytes, stride: int = 2) -> bytes:
    """Exact inverse of byte_shuffle."""
    if stride <= 1 or len(data) < stride:
        return data
    n_full = (len(data) // stride) * stride
    rows = n_full // stride
    out = bytearray(len(data))
    for offset in range(stride):
        out[offset:n_full:stride] = data[offset * rows : (offset + 1) * rows]
    if n_full < len(data):
        out[n_full:] = data[n_full:]
    return bytes(out)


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

    def save_slot_file(
        self,
        session_id: str,
        raw_slot_path: Path,
        shuffle_stride: int = 2,
        level: int = 1,
        remove_raw: bool = False,
    ) -> KvCompressionStats:
        """Compress a llama-server slot .bin file losslessly into <session_id>.nkv."""
        raw_path = Path(raw_slot_path)
        raw = raw_path.read_bytes()
        sha_raw = _sha256_bytes(raw)

        t0 = time.perf_counter()
        shuffled = byte_shuffle(raw, stride=shuffle_stride)
        compressed_payload = zlib.compress(shuffled, level=level)
        header = struct.pack("<4sBQ", _NKV_MAGIC, max(shuffle_stride, 1), len(raw))
        blob = header + compressed_payload
        compress_ms = round((time.perf_counter() - t0) * 1000, 2)

        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._nkv_path(session_id).write_bytes(blob)

        ratio = round(len(raw) / max(len(blob), 1), 3)
        method = f"byte_shuffle({max(shuffle_stride, 1)})+zlib(L{level})"
        stats = KvCompressionStats(
            session_id=session_id,
            method=method,
            raw_bytes=len(raw),
            compressed_bytes=len(blob),
            compression_ratio=ratio,
            compress_ms=compress_ms,
            sha256_raw=sha_raw,
            shuffle_stride=max(shuffle_stride, 1),
        )
        self._meta_path(session_id).write_text(
            stats.model_dump_json(indent=2), encoding="utf-8"
        )
        if remove_raw:
            raw_path.unlink(missing_ok=True)
        return stats

    def restore_slot_file(
        self,
        session_id: str,
        target_slot_path: Path,
    ) -> tuple[Path, float]:
        """Decompress <session_id>.nkv back to target_slot_path with SHA-256 verification."""
        nkv_path = self._nkv_path(session_id)
        if not nkv_path.exists():
            raise FileNotFoundError(f"Saved KV session not found: {session_id}")
        blob = nkv_path.read_bytes()
        if len(blob) < 13 or blob[:4] != _NKV_MAGIC:
            raise ValueError(f"Invalid NKV container header for session: {session_id}")

        _, stride, raw_len = struct.unpack("<4sBQ", blob[:13])
        t0 = time.perf_counter()
        shuffled = zlib.decompress(blob[13:])
        raw = byte_unshuffle(shuffled, stride=stride)
        decompress_ms = round((time.perf_counter() - t0) * 1000, 2)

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


def compress_kv_tensor(
    tensor: Any,
    rank_ratio: float = 0.25,
    bits: int = 8,
    zlib_level: int = 6,
) -> tuple[bytes, dict[str, Any]]:
    """Transform-coded KVTC-style tensor compression: mean-center -> PCA -> quant -> DEFLATE.

    Requires numpy (optional dependency). Accepts a 2D float array of shape (tokens, dim).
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
    rank = max(1, min(dim, n_tokens, int(round(min(dim, n_tokens) * rank_ratio))))

    mean = arr.mean(axis=0, keepdims=True)
    centered = arr - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:rank].astype(np.float16)  # (rank, dim)
    coords = centered @ basis.astype(np.float32).T  # (n_tokens, rank)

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
        "compress_ms": elapsed_ms,
        "mse": round(mse, 6),
        "cosine_similarity": round(cos_sim, 5),
    }


def decompress_kv_tensor(blob: bytes) -> Any:
    """Reconstruct a float32 2D KV tensor from a KVTC-compressed byte blob."""
    import numpy as np

    if len(blob) < 25 or blob[:4] != b"KVTC":
        raise ValueError("Invalid KVTC header")
    _, n_tokens, dim, rank, bits, c_min, scale = struct.unpack("<4sIIIBff", blob[:25])
    payload = zlib.decompress(blob[25:])

    mean_nbytes = dim * 2
    basis_nbytes = rank * dim * 2
    mean = np.frombuffer(payload[:mean_nbytes], dtype=np.float16).reshape(1, dim).astype(np.float32)
    basis = (
        np.frombuffer(payload[mean_nbytes : mean_nbytes + basis_nbytes], dtype=np.float16)
        .reshape(rank, dim)
        .astype(np.float32)
    )
    q_bytes = payload[mean_nbytes + basis_nbytes :]
    total_vals = n_tokens * rank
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

    coords = q.reshape(n_tokens, rank).astype(np.float32) * scale + c_min
    return coords @ basis + mean
