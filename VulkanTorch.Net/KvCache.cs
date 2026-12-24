using System;

namespace VulkanTorch;

/// <summary>
/// Read-only GPU F16 lower-triangular causal mask table <c>[maxLen, maxLen]</c>.
/// Entry (r, c) is 0.0 for c &lt;= r and -inf for c &gt; r. Safe to share across
/// multiple <see cref="ComputeStream"/> instances on the same GPU.
/// </summary>
public sealed class CausalMaskTable : IDisposable
{
    public Memory Mem { get; }
    public Tensor Table { get; }
    public int MaxLen { get; }

    public CausalMaskTable(Device dev, int maxLen)
    {
        if (maxLen <= 0) throw new ArgumentOutOfRangeException(nameof(maxLen));
        MaxLen = maxLen;

        // IEEE-754 F16: 0.0 = 0x0000, -inf = 0xFC00.
        var bits = new ushort[(long)maxLen * maxLen];
        for (int r = 0; r < maxLen; r++)
        {
            long rowOff = (long)r * maxLen;
            for (int c = r + 1; c < maxLen; c++)
                bits[rowOff + c] = 0xFC00;
        }
        var raw = new byte[bits.Length * sizeof(ushort)];
        Buffer.BlockCopy(bits, 0, raw, 0, raw.Length);

        Mem = new Memory(dev, (ulong)raw.Length);
        Table = Mem.Tensor(new long[] { maxLen, maxLen }, Ops.F16, raw);
    }

    /// <summary>
    /// Return F16 causal mask rows PT <c>[B, lk]</c> for I32 positions <paramref name="pos"/> (shape <c>[B]</c>).
    /// Runs 100% on GPU with zero CPU allocation or H2D upload.
    /// </summary>
    public Tensor Row(Tensor pos, int lk)
    {
        if (lk <= 0 || lk > MaxLen) throw new ArgumentOutOfRangeException(nameof(lk));
        var sliced = Ops.View2d(Table, lk, MaxLen, (ulong)(MaxLen * 2), 0);
        return Ops.Cast(Ops.GetRows(sliced, pos), Ops.F16);
    }

    /// <summary>
    /// Return contiguous F16 causal mask PT <c>[t, offset + t]</c> for prefilling <paramref name="t"/>
    /// tokens starting at <paramref name="offset"/>.
    /// </summary>
    public Tensor Prefill(int t, int offset = 0)
    {
        if (t <= 0 || offset < 0 || offset + t > MaxLen)
            throw new ArgumentOutOfRangeException(nameof(t));
        int lk = offset + t;
        ulong byteOff = (ulong)((long)offset * MaxLen * 2);
        return Ops.Contiguous(Ops.View2d(Table, lk, t, (ulong)(MaxLen * 2), byteOff));
    }

    public void Dispose() => Mem.Dispose();
}

/// <summary>
/// Compact GPU F16 copy of a KV cache prefix <c>[layers, heads, tokens, headDim]</c>.
/// </summary>
public sealed class KvSnapshot : IDisposable
{
    public Memory Mem { get; }
    public Tensor K { get; }
    public Tensor V { get; }
    public int Layers { get; }
    public int Heads { get; }
    public int HeadDim { get; }
    public int Tokens { get; }

    public KvSnapshot(Device dev, int layers, int heads, int headDim, int tokens)
    {
        Layers = layers; Heads = heads; HeadDim = headDim; Tokens = tokens;
        long halfBytes = (long)layers * heads * tokens * headDim * 2;
        Mem = new Memory(dev, (ulong)(2L * halfBytes));
        var z = new byte[halfBytes];
        K = Mem.Tensor(new long[] { layers, heads, tokens, headDim }, Ops.F16, z);
        V = Mem.Tensor(new long[] { layers, heads, tokens, headDim }, Ops.F16, z);
    }

    public ulong Nb1 => (ulong)(HeadDim * 2);
    public ulong Nb2 => (ulong)(HeadDim * 2L * Tokens);
    public ulong Nb3 => (ulong)(HeadDim * 2L * Tokens * Heads);

    public void Dispose() => Mem.Dispose();
}

/// <summary>
/// An F16 key/value cache laid out PT <c>[layers * batchSize, heads, maxCtx, headDim]</c>,
/// with strided views for writing (<see cref="WriteView(int, int)"/>), reading
/// (<see cref="ReadView(int, int, int)"/>), and GPU-to-GPU prefix snapshot/restore.
/// </summary>
public sealed class KvCache : IDisposable
{
    private readonly Device _dev;
    public Memory Mem { get; }
    public Tensor K { get; }
    public Tensor V { get; }
    public int Layers { get; }
    public int Heads { get; }
    public int HeadDim { get; }
    public int MaxCtx { get; }
    public int BatchSize { get; }

    public KvCache(Device dev, int layers, int heads, int headDim, int maxCtx, int batchSize = 1)
    {
        if (layers <= 0 || heads <= 0 || headDim <= 0 || maxCtx <= 0 || batchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize), "All KvCache dimensions must be > 0");
        _dev = dev;
        Layers = layers; Heads = heads; HeadDim = headDim; MaxCtx = maxCtx; BatchSize = batchSize;
        int totalLayers = layers * batchSize;
        long halfBytes = (long)totalLayers * heads * maxCtx * headDim * 2;
        Mem = new Memory(dev, (ulong)(2L * halfBytes));
        // Unwritten slots are masked to -inf, but zero them anyway: uninitialised device
        // memory can hold NaN, which survives a -inf mask add and poisons the softmax.
        var z = new byte[halfBytes];
        K = Mem.Tensor(new long[] { totalLayers, heads, maxCtx, headDim }, Ops.F16, z);
        V = Mem.Tensor(new long[] { totalLayers, heads, maxCtx, headDim }, Ops.F16, z);
    }

    /// <summary>Byte strides of the [heads, maxCtx, headDim] layout, for callers that
    /// need to build their own views (e.g. a Cpy at a baked-in position).</summary>
    public ulong Nb1 => (ulong)(HeadDim * 2);
    public ulong Nb2 => (ulong)(HeadDim * 2L * MaxCtx);
    public ulong Nb3 => (ulong)(HeadDim * 2L * MaxCtx * Heads);

    public ulong LayerOffset(int layer, int slot = 0)
    {
        if ((uint)layer >= (uint)Layers) throw new ArgumentOutOfRangeException(nameof(layer));
        if ((uint)slot >= (uint)BatchSize) throw new ArgumentOutOfRangeException(nameof(slot));
        return (ulong)(slot * Layers + layer) * Nb3;
    }

    /// <summary>Wide view PT [heads, maxCtx, headDim] to pass to <c>Ops.SetRows</c>.</summary>
    public (Tensor k, Tensor v) WriteView(int layer, int slot = 0)
    {
        ulong off = LayerOffset(layer, slot);
        return (Ops.View3d(K, HeadDim, MaxCtx, Heads, Nb1, Nb2, off),
                Ops.View3d(V, HeadDim, MaxCtx, Heads, Nb1, Nb2, off));
    }

    /// <summary>Contiguous window PT [heads, lk, headDim] holding the first <paramref name="lk"/> slots.</summary>
    public (Tensor k, Tensor v) ReadView(int layer, int lk, int slot = 0)
    {
        ulong off = LayerOffset(layer, slot);
        return (Ops.Contiguous(Ops.View3d(K, HeadDim, lk, Heads, Nb1, Nb2, off)),
                Ops.Contiguous(Ops.View3d(V, HeadDim, lk, Heads, Nb1, Nb2, off)));
    }

    /// <summary>Async GPU-to-GPU copy of tokens [0, nTokens) from <paramref name="slot"/> into a new <see cref="KvSnapshot"/>.</summary>
    public KvSnapshot SnapshotPrefix(IExecutionContext exec, int nTokens, int slot = 0)
    {
        if (nTokens <= 0 || nTokens > MaxCtx) throw new ArgumentOutOfRangeException(nameof(nTokens));
        var snap = new KvSnapshot(_dev, Layers, Heads, HeadDim, nTokens);
        ulong chunkBytes = (ulong)nTokens * Nb1;
        for (int layer = 0; layer < Layers; layer++)
        {
            ulong srcLayerOff = LayerOffset(layer, slot);
            ulong dstLayerOff = (ulong)layer * snap.Nb3;
            for (int h = 0; h < Heads; h++)
            {
                ulong srcOff = srcLayerOff + (ulong)h * Nb2;
                ulong dstOff = dstLayerOff + (ulong)h * snap.Nb2;
                exec.CopyTensorBytes(K, srcOff, snap.K, dstOff, chunkBytes);
                exec.CopyTensorBytes(V, srcOff, snap.V, dstOff, chunkBytes);
            }
        }
        return snap;
    }

    /// <summary>Async GPU-to-GPU restore of <paramref name="snapshot"/> into tokens [0, snapshot.Tokens) of <paramref name="slot"/>.</summary>
    public void RestorePrefix(IExecutionContext exec, KvSnapshot snapshot, int slot = 0)
    {
        if (snapshot.Layers != Layers || snapshot.Heads != Heads || snapshot.HeadDim != HeadDim)
            throw new ArgumentException("KvCache.RestorePrefix: snapshot dimensions do not match cache.");
        if (snapshot.Tokens > MaxCtx)
            throw new ArgumentOutOfRangeException(nameof(snapshot), "Snapshot exceeds cache MaxCtx.");
        ulong chunkBytes = (ulong)snapshot.Tokens * Nb1;
        for (int layer = 0; layer < Layers; layer++)
        {
            ulong dstLayerOff = LayerOffset(layer, slot);
            ulong srcLayerOff = (ulong)layer * snapshot.Nb3;
            for (int h = 0; h < Heads; h++)
            {
                ulong srcOff = srcLayerOff + (ulong)h * snapshot.Nb2;
                ulong dstOff = dstLayerOff + (ulong)h * Nb2;
                exec.CopyTensorBytes(snapshot.K, srcOff, K, dstOff, chunkBytes);
                exec.CopyTensorBytes(snapshot.V, srcOff, V, dstOff, chunkBytes);
            }
        }
    }

    public void Dispose() => Mem.Dispose();
}
