"""GPU-resident KV cache, prefix snapshot/restore, and read-only F16 causal mask table.

Designed so that:
- ``CausalMaskTable`` lives once in read-only GPU ``Memory`` (shareable across Streams)
  and produces F16 decode / prefill masks completely on GPU (zero CPU mask allocation
  or per-step H2D upload).
- ``KvCache`` supports single-stream (``batch_size=1``) and batched-slot (``batch_size>1``)
  decoders, plus pure GPU-to-GPU ``snapshot_prefix`` / ``restore_prefix`` via
  ``copy_tensor_bytes`` (for TTS reference-audio prompt caching or shared system prompts).
"""

from __future__ import annotations

import numpy as np
import vulkantorch._vulkantorch as _C

__all__ = ["CausalMaskTable", "KvSnapshot", "KvCache"]


class CausalMaskTable:
    """Read-only GPU F16 lower-triangular causal mask table ``[max_len, max_len]``.

    Entry ``(r, c)`` is ``0.0`` for ``c <= r`` and ``-inf`` for ``c > r``.
    Read-only once allocated, so a single instance can be safely shared across
    multiple ``Stream`` instances on the same GPU.
    """

    def __init__(self, device: _C.Device, max_len: int):
        if max_len <= 0:
            raise ValueError(f"CausalMaskTable: max_len must be > 0, got {max_len}")
        self.max_len = int(max_len)
        rows = np.arange(self.max_len, dtype=np.int32)[:, None]
        cols = np.arange(self.max_len, dtype=np.int32)[None, :]
        mask_f16 = np.where(cols <= rows, 0.0, -np.inf).astype(np.float16)
        raw = mask_f16.tobytes()
        self.mem = _C.Memory(device, len(raw))
        self.table = self.mem.tensor([self.max_len, self.max_len], _C.F16, raw)

    def row(self, pos: _C.Tensor, lk: int) -> _C.Tensor:
        """Return F16 causal mask rows PT ``[B, lk]`` for I32 position indices ``pos`` (shape ``[B]``).

        Works for both single-token decode (``pos`` shape ``[1]``) and batched decode
        (``pos`` shape ``[B]``). Runs 100% on GPU with zero CPU upload.
        """
        if lk <= 0 or lk > self.max_len:
            raise ValueError(f"CausalMaskTable.row: lk={lk} out of [1, {self.max_len}]")
        # ggml_get_rows on F16 outputs F32; cast back to F16 for flash_attn.
        sliced = _C.view_2d(self.table, lk, self.max_len, self.max_len * 2, 0)
        return _C.cast(_C.get_rows(sliced, pos), _C.F16)

    def prefill(self, t: int, offset: int = 0) -> _C.Tensor:
        """Return contiguous F16 causal mask PT ``[t, offset + t]`` for prefill of ``t`` tokens
        starting at position ``offset`` (defaults to ``offset=0`` -> ``[t, t]``)."""
        if t <= 0 or offset < 0 or offset + t > self.max_len:
            raise ValueError(
                f"CausalMaskTable.prefill: offset={offset}, t={t} exceeds max_len={self.max_len}"
            )
        lk = offset + t
        byte_off = offset * self.max_len * 2
        return _C.contiguous(_C.view_2d(self.table, lk, t, self.max_len * 2, byte_off))


class KvSnapshot:
    """Compact GPU F16 copy of a KV cache prefix ``[layers, heads, tokens, head_dim]``."""

    def __init__(
        self,
        device: _C.Device,
        layers: int,
        heads: int,
        head_dim: int,
        tokens: int,
    ):
        self.layers = int(layers)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.tokens = int(tokens)
        nbytes_half = self.layers * self.heads * self.tokens * self.head_dim * 2
        self.mem = _C.Memory(device, nbytes_half * 2)
        z = b"\x00" * nbytes_half
        shape = [self.layers, self.heads, self.tokens, self.head_dim]
        self.k = self.mem.tensor(shape, _C.F16, z)
        self.v = self.mem.tensor(shape, _C.F16, z)

    @property
    def nb1(self) -> int:
        return self.head_dim * 2

    @property
    def nb2(self) -> int:
        return self.head_dim * 2 * self.tokens

    @property
    def nb3(self) -> int:
        return self.head_dim * 2 * self.tokens * self.heads


class KvCache:
    """F16 key/value cache laid out PT ``[layers * batch_size, heads, max_ctx, head_dim]``.

    When ``batch_size == 1`` (the default), the layout is identical to
    ``[layers, heads, max_ctx, head_dim]``. For batched/slot decoding, pass
    ``batch_size > 1`` and index each sequence by ``slot`` (``0 <= slot < batch_size``).
    """

    def __init__(
        self,
        device: _C.Device,
        layers: int,
        heads: int,
        head_dim: int,
        max_ctx: int,
        batch_size: int = 1,
    ):
        if layers <= 0 or heads <= 0 or head_dim <= 0 or max_ctx <= 0 or batch_size <= 0:
            raise ValueError("KvCache: all dimensions must be > 0")
        self.device = device
        self.layers = int(layers)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.max_ctx = int(max_ctx)
        self.batch_size = int(batch_size)

        total_layers = self.layers * self.batch_size
        nbytes_half = total_layers * self.heads * self.max_ctx * self.head_dim * 2
        self.mem = _C.Memory(device, nbytes_half * 2)
        z = b"\x00" * nbytes_half
        shape = [total_layers, self.heads, self.max_ctx, self.head_dim]
        self.k = self.mem.tensor(shape, _C.F16, z)
        self.v = self.mem.tensor(shape, _C.F16, z)

    @property
    def nb1(self) -> int:
        return self.head_dim * 2

    @property
    def nb2(self) -> int:
        return self.head_dim * 2 * self.max_ctx

    @property
    def nb3(self) -> int:
        return self.head_dim * 2 * self.max_ctx * self.heads

    def layer_offset(self, layer: int, slot: int = 0) -> int:
        if layer < 0 or layer >= self.layers:
            raise IndexError(f"KvCache: layer {layer} out of [0, {self.layers})")
        if slot < 0 or slot >= self.batch_size:
            raise IndexError(f"KvCache: slot {slot} out of [0, {self.batch_size})")
        return (slot * self.layers + layer) * self.nb3

    def write_view(self, layer: int, slot: int = 0) -> tuple[_C.Tensor, _C.Tensor]:
        """Wide view PT ``[heads, max_ctx, head_dim]`` suitable for ``vt.set_rows``."""
        off = self.layer_offset(layer, slot)
        return (
            _C.view_3d(self.k, self.head_dim, self.max_ctx, self.heads, self.nb1, self.nb2, off),
            _C.view_3d(self.v, self.head_dim, self.max_ctx, self.heads, self.nb1, self.nb2, off),
        )

    def read_view(self, layer: int, lk: int, slot: int = 0) -> tuple[_C.Tensor, _C.Tensor]:
        """Contiguous window PT ``[heads, lk, head_dim]`` covering slots ``[0, lk)``."""
        if lk <= 0 or lk > self.max_ctx:
            raise ValueError(f"KvCache.read_view: lk={lk} out of [1, {self.max_ctx}]")
        off = self.layer_offset(layer, slot)
        return (
            _C.contiguous(_C.view_3d(self.k, self.head_dim, lk, self.heads, self.nb1, self.nb2, off)),
            _C.contiguous(_C.view_3d(self.v, self.head_dim, lk, self.heads, self.nb1, self.nb2, off)),
        )

    def snapshot_prefix(self, exec_ctx, n_tokens: int, slot: int = 0) -> KvSnapshot:
        """Async GPU-to-GPU copy of tokens ``[0, n_tokens)`` from ``slot`` into a new ``KvSnapshot``.

        Recorded on ``exec_ctx`` (a ``Runtime`` or ``Stream``). Safe to chain immediately
        on the same stream; call ``exec_ctx.record_event(...)`` or ``exec_ctx.synchronize()``
        before passing the snapshot to another stream.
        """
        if n_tokens <= 0 or n_tokens > self.max_ctx:
            raise ValueError(f"KvCache.snapshot_prefix: n_tokens={n_tokens} out of [1, {self.max_ctx}]")
        snap = KvSnapshot(self.device, self.layers, self.heads, self.head_dim, n_tokens)
        chunk_bytes = n_tokens * self.nb1
        for layer in range(self.layers):
            src_layer_off = self.layer_offset(layer, slot)
            dst_layer_off = layer * snap.nb3
            for h in range(self.heads):
                src_off = src_layer_off + h * self.nb2
                dst_off = dst_layer_off + h * snap.nb2
                exec_ctx.copy_tensor_bytes(self.k, src_off, snap.k, dst_off, chunk_bytes)
                exec_ctx.copy_tensor_bytes(self.v, src_off, snap.v, dst_off, chunk_bytes)
        return snap

    def restore_prefix(self, exec_ctx, snapshot: KvSnapshot, slot: int = 0) -> None:
        """Async GPU-to-GPU restore of ``snapshot`` into tokens ``[0, snapshot.tokens)`` of ``slot``."""
        if (
            snapshot.layers != self.layers
            or snapshot.heads != self.heads
            or snapshot.head_dim != self.head_dim
        ):
            raise ValueError("KvCache.restore_prefix: snapshot shape does not match cache")
        if snapshot.tokens > self.max_ctx:
            raise ValueError(
                f"KvCache.restore_prefix: snapshot tokens={snapshot.tokens} > max_ctx={self.max_ctx}"
            )
        chunk_bytes = snapshot.tokens * self.nb1
        for layer in range(self.layers):
            dst_layer_off = self.layer_offset(layer, slot)
            src_layer_off = layer * snapshot.nb3
            for h in range(self.heads):
                src_off = src_layer_off + h * snapshot.nb2
                dst_off = dst_layer_off + h * self.nb2
                exec_ctx.copy_tensor_bytes(snapshot.k, src_off, self.k, dst_off, chunk_bytes)
                exec_ctx.copy_tensor_bytes(snapshot.v, src_off, self.v, dst_off, chunk_bytes)
