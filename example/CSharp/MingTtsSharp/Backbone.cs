using System;
using System.Collections.Generic;
using VulkanTorch;

namespace MingTts;

/// <summary>Mutable per-stream recurrent KDA, short-conv, and MLA KV state for one BailingMoeV3 stream.</summary>
public sealed class BackboneState : IDisposable
{
    public int NumLayers { get; }
    public int GroupSize { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int QkHeadDim { get; }
    public int VHeadDim { get; }
    public int ConvHist { get; }
    public int ProjDim { get; }
    public int MaxCtx { get; }

    private readonly int[] _kdaSlot;
    private readonly int[] _mlaSlot;

    private readonly Memory _mem;
    private readonly Memory _zeroMem;

    public Tensor KdaState { get; }
    public Tensor ConvQ { get; }
    public Tensor ConvK { get; }
    public Tensor ConvV { get; }
    public Tensor MlaK { get; }
    public Tensor MlaV { get; }

    private readonly Tensor _zeroKdaGpu;
    private readonly Tensor _zeroConvGpu;

    public BackboneState(Device gpu, LlmConfig cfg, int maxCtx = 1024)
    {
        NumLayers = cfg.NumHiddenLayers;
        GroupSize = cfg.LayerGroupSize;
        NumHeads = cfg.NumAttentionHeads;
        HeadDim = cfg.HeadDim;
        QkHeadDim = cfg.QkHeadDim;
        VHeadDim = cfg.VHeadDim;
        ConvHist = cfg.ShortConvKernelSize - 1;
        ProjDim = cfg.ProjDim;
        MaxCtx = maxCtx;

        _kdaSlot = new int[NumLayers];
        _mlaSlot = new int[NumLayers];
        int nKda = 0, nMla = 0;
        for (int l = 0; l < NumLayers; l++)
        {
            if ((l + 1) % GroupSize == 0) { _mlaSlot[l] = nMla++; _kdaSlot[l] = -1; }
            else { _kdaSlot[l] = nKda++; _mlaSlot[l] = -1; }
        }

        long kdaBytes = (long)nKda * NumHeads * HeadDim * HeadDim * 4;
        long convBytes = (long)nKda * ConvHist * ProjDim * 4;
        long mlaKBytes = (long)nMla * NumHeads * MaxCtx * QkHeadDim * 2;
        long mlaVBytes = (long)nMla * NumHeads * MaxCtx * VHeadDim * 2;

        _mem = new Memory(gpu, (ulong)(kdaBytes + 3 * convBytes + mlaKBytes + mlaVBytes + 4096));
        var zKda = new byte[kdaBytes];
        var zConv = new byte[convBytes];
        var zMk = new byte[mlaKBytes];
        var zMv = new byte[mlaVBytes];

        KdaState = _mem.Tensor(new long[] { nKda, NumHeads, HeadDim, HeadDim }, Ops.F32, zKda);
        ConvQ = _mem.Tensor(new long[] { nKda, ConvHist, ProjDim }, Ops.F32, zConv);
        ConvK = _mem.Tensor(new long[] { nKda, ConvHist, ProjDim }, Ops.F32, zConv);
        ConvV = _mem.Tensor(new long[] { nKda, ConvHist, ProjDim }, Ops.F32, zConv);
        MlaK = _mem.Tensor(new long[] { nMla, NumHeads, MaxCtx, QkHeadDim }, Ops.F16, zMk);
        MlaV = _mem.Tensor(new long[] { nMla, NumHeads, MaxCtx, VHeadDim }, Ops.F16, zMv);

        _zeroMem = new Memory(gpu, (ulong)(kdaBytes + convBytes + 256));
        _zeroKdaGpu = _zeroMem.Tensor(new long[] { nKda, NumHeads, HeadDim, HeadDim }, Ops.F32, zKda);
        _zeroConvGpu = _zeroMem.Tensor(new long[] { nKda, ConvHist, ProjDim }, Ops.F32, zConv);
    }

    public void Reset(IExecutionContext exec)
    {
        exec.CopyTensor(_zeroKdaGpu, KdaState);
        exec.CopyTensor(_zeroConvGpu, ConvQ);
        exec.CopyTensor(_zeroConvGpu, ConvK);
        exec.CopyTensor(_zeroConvGpu, ConvV);
    }

    public Tensor KdaStateView(int layerIdx)
    {
        int s = _kdaSlot[layerIdx];
        ulong strideLayer = (ulong)((long)NumHeads * HeadDim * HeadDim * 4);
        return Ops.View3d(KdaState, HeadDim, HeadDim, NumHeads,
                          (ulong)(HeadDim * 4), (ulong)(HeadDim * HeadDim * 4),
                          (ulong)s * strideLayer);
    }

    public (Tensor cq, Tensor ck, Tensor cv) ConvViews(int layerIdx)
    {
        int s = _kdaSlot[layerIdx];
        ulong nb1 = (ulong)(ProjDim * 4);
        ulong off = (ulong)s * (ulong)ConvHist * nb1;
        return (
            Ops.View2d(ConvQ, ProjDim, ConvHist, nb1, off),
            Ops.View2d(ConvK, ProjDim, ConvHist, nb1, off),
            Ops.View2d(ConvV, ProjDim, ConvHist, nb1, off));
    }

    public (Tensor kw, Tensor vw) MlaKvViews(int layerIdx)
    {
        int s = _mlaSlot[layerIdx];
        ulong nb1K = (ulong)(QkHeadDim * 2);
        ulong nb2K = (ulong)MaxCtx * nb1K;
        ulong nb3K = (ulong)NumHeads * nb2K;
        ulong nb1V = (ulong)(VHeadDim * 2);
        ulong nb2V = (ulong)MaxCtx * nb1V;
        ulong nb3V = (ulong)NumHeads * nb2V;
        return (
            Ops.View3d(MlaK, QkHeadDim, MaxCtx, NumHeads, nb1K, nb2K, (ulong)s * nb3K),
            Ops.View3d(MlaV, VHeadDim, MaxCtx, NumHeads, nb1V, nb2V, (ulong)s * nb3V));
    }

    public void Dispose()
    {
        _mem.Dispose();
        _zeroMem.Dispose();
    }
}

/// <summary>
/// 24-layer BailingMoeV3 backbone (18x KDA + 6x MLA + 23x MoE) + stop_head + spk_head + word_embeddings.
/// Single-token AR decode runs in ONE statically allocated Vulkan Graph Replay with zero CPU round-trips.
/// </summary>
public sealed class BailingMoeV3Runner : IDisposable
{
    private readonly IExecutionContext _exec;
    private readonly Device _gpu;
    private readonly IReadOnlyDictionary<string, Tensor> _w;
    private readonly LlmConfig _cfg;
    private readonly float _mlaScale;

    private readonly CausalMaskTable _maskTable;
    private readonly bool _ownsMaskTable;
    private readonly Memory? _expAMem;
    private readonly Dictionary<int, Tensor> _expA;
    private readonly BackboneState _state;

    private readonly Graph _gDec;
    private readonly Tensor _decXIn;
    private readonly Tensor _decPosIn;
    private readonly Tensor _decHOut;
    private readonly Tensor _decStopOut;
    private readonly float[] _decHBuf;
    private readonly float[] _decStopBuf;
    private readonly int[] _pos1Buf = new int[1];

    public int HiddenSize => _cfg.HiddenSize;
    public int MaxCtx { get; }
    internal CausalMaskTable MaskTable => _maskTable;
    internal Dictionary<int, Tensor> ExpA => _expA;

    public BailingMoeV3Runner(
        IExecutionContext exec,
        IReadOnlyDictionary<string, Tensor> weights,
        LlmConfig cfg,
        int maxCtx = 1024,
        CausalMaskTable? sharedMaskTable = null,
        Dictionary<int, Tensor>? sharedExpA = null)
    {
        _exec = exec;
        _gpu = exec.Gpu();
        _w = weights;
        _cfg = cfg;
        MaxCtx = maxCtx;
        _mlaScale = 1f / MathF.Sqrt(cfg.QkHeadDim);

        if (sharedMaskTable != null)
        {
            _maskTable = sharedMaskTable;
            _ownsMaskTable = false;
        }
        else
        {
            _maskTable = new CausalMaskTable(_gpu, maxCtx);
            _ownsMaskTable = true;
        }

        if (sharedExpA != null)
        {
            _expA = sharedExpA;
            _expAMem = null;
        }
        else
        {
            int nKda = 0;
            for (int l = 0; l < cfg.NumHiddenLayers; l++)
                if ((l + 1) % cfg.LayerGroupSize != 0) nKda++;
            _expAMem = new Memory(_gpu, (ulong)(nKda * cfg.NumAttentionHeads * 4 + 256));
            _expA = new Dictionary<int, Tensor>(nKda);
            var tmpBytes = new byte[cfg.NumAttentionHeads * 4];
            for (int l = 0; l < cfg.NumHiddenLayers; l++)
            {
                if ((l + 1) % cfg.LayerGroupSize == 0) continue;
                var aLog = _w[$"model.model.layers.{l}.attention.A_log"].ReadFloats();
                var expA = new float[aLog.Length];
                for (int i = 0; i < aLog.Length; i++) expA[i] = MathF.Exp(aLog[i]);
                Buffer.BlockCopy(expA, 0, tmpBytes, 0, tmpBytes.Length);
                _expA[l] = _expAMem.Tensor(new long[] { 1, 1, cfg.NumAttentionHeads, 1 }, Ops.F32, tmpBytes);
            }
        }

        _state = new BackboneState(_gpu, cfg, maxCtx);

        (_gDec, _decXIn, _decPosIn, _decHOut, _decStopOut) = BuildGraph(seqLen: 1, isDecode: true);
        _gDec.AllocStatic();
        _decHBuf = new float[cfg.HiddenSize];
        _decStopBuf = new float[2];
    }

    public BailingMoeV3Runner Fork(ComputeStream stream)
        => new(stream, _w, _cfg, MaxCtx, sharedMaskTable: _maskTable, sharedExpA: _expA);

    private Tensor ShortConvSilu(Tensor x, Tensor convState, Tensor convW, int tLen)
    {
        var padded = Ops.Concat(convState, x, 0);
        var y = Ops.Silu(Ops.Conv1dDw(padded, convW, stride: 1, pad: 0, dilation: 1));
        ulong nb1 = (ulong)(_cfg.ProjDim * 4);
        var newSt = Ops.Contiguous(Ops.View2d(padded, _cfg.ProjDim, _state.ConvHist, nb1, (ulong)tLen * nb1));
        Ops.Cpy(newSt, convState);
        return y;
    }

    private Tensor KdaLayer(Tensor h, int layerIdx, int tLen)
    {
        string ap = $"model.model.layers.{layerIdx}.attention";
        var (cqSt, ckSt, cvSt) = _state.ConvViews(layerIdx);

        var q = ShortConvSilu(Ops.Linear(h, _w[$"{ap}.q_proj.weight"]), cqSt, _w[$"{ap}.q_conv1d.weight"], tLen);
        var k = ShortConvSilu(Ops.Linear(h, _w[$"{ap}.k_proj.weight"]), ckSt, _w[$"{ap}.k_conv1d.weight"], tLen);
        var v = ShortConvSilu(Ops.Linear(h, _w[$"{ap}.v_proj.weight"]), cvSt, _w[$"{ap}.v_conv1d.weight"], tLen);

        int nH = _cfg.NumAttentionHeads;
        int hd = _cfg.HeadDim;
        var q4 = Ops.L2Norm(Ops.Reshape(q, new long[] { 1, tLen, nH, hd }), 1e-6f);
        var k4 = Ops.L2Norm(Ops.Reshape(k, new long[] { 1, tLen, nH, hd }), 1e-6f);
        var v4 = Ops.Reshape(v, new long[] { 1, tLen, nH, hd });

        var fRaw = Ops.Add(Ops.Linear(h, _w[$"{ap}.f_proj.weight"]), _w[$"{ap}.dt_bias"]);
        var f4 = Ops.Reshape(fRaw, new long[] { 1, tLen, nH, hd });
        var g4 = Ops.Scale(Ops.Sigmoid(Ops.Mul(f4, _expA[layerIdx])), _cfg.KdaLowerBound);

        var beta4 = Ops.Reshape(Ops.Sigmoid(Ops.Linear(h, _w[$"{ap}.b_proj.weight"])), new long[] { 1, tLen, nH, 1 });

        var stView = _state.KdaStateView(layerIdx);
        var gdn = Ops.GatedDeltaNet(q4, k4, v4, g4, beta4, stView);

        ulong nb1 = (ulong)(_cfg.ProjDim * 4);
        var oFlat = Ops.Contiguous(Ops.View2d(gdn, _cfg.ProjDim, tLen, nb1, 0));
        var newSt = Ops.View3d(gdn, hd, hd, nH, (ulong)(hd * 4), (ulong)(hd * hd * 4), (ulong)tLen * nb1);
        Ops.Cpy(newSt, stView);

        var o3 = Ops.Reshape(oFlat, new long[] { tLen, nH, hd });
        var gOut = Ops.Reshape(Ops.Linear(h, _w[$"{ap}.g_proj.weight"]), new long[] { tLen, nH, hd });
        var oNormed = Ops.Mul(Ops.Mul(Ops.RmsNorm(o3, _cfg.RmsNormEps), _w[$"{ap}.o_norm.weight"]), Ops.Sigmoid(gOut));
        return Ops.Linear(Ops.Reshape(oNormed, new long[] { tLen, _cfg.ProjDim }), _w[$"{ap}.o_proj.weight"]);
    }

    private Tensor MlaLayer(Tensor h, Tensor pos, Tensor maskF16, int layerIdx, int tLen, bool isDecode)
    {
        string ap = $"model.model.layers.{layerIdx}.attention";
        int nH = _cfg.NumAttentionHeads;
        int qkNope = _cfg.QkNopeHeadDim;
        int qkRope = _cfg.QkRopeHeadDim;
        int qkDim = _cfg.QkHeadDim;
        int vDim = _cfg.VHeadDim;
        float eps = _cfg.RmsNormEps;

        // Q path
        var qa = Ops.Mul(Ops.RmsNorm(Ops.Linear(h, _w[$"{ap}.q_a_proj.weight"]), eps), _w[$"{ap}.q_a_layernorm.weight"]);
        var qAll = Ops.Reshape(Ops.Linear(qa, _w[$"{ap}.q_b_proj.weight"]), new long[] { tLen, nH, qkDim });
        ulong nb1Q = (ulong)(qkDim * 4);
        ulong nb2Q = (ulong)nH * nb1Q;
        var qNope = Ops.Contiguous(Ops.View3d(qAll, qkNope, nH, tLen, nb1Q, nb2Q, 0));
        var qRopeRaw = Ops.Contiguous(Ops.View3d(qAll, qkRope, nH, tLen, nb1Q, nb2Q, (ulong)(qkNope * 4)));
        var qRope = Ops.Rope(qRopeRaw, pos, qkRope, mode: 0, nCtxOrig: 0, freqBase: _cfg.RopeTheta);
        var qFull = Ops.Reshape(
            Ops.Concat(
                Ops.Reshape(qNope, new long[] { tLen * nH, qkNope }),
                Ops.Reshape(qRope, new long[] { tLen * nH, qkRope }), 1),
            new long[] { tLen, nH, qkDim });

        // KV path
        var ckv = Ops.Linear(h, _w[$"{ap}.kv_a_proj_with_mqa.weight"]);
        ulong nb1C = (ulong)((_cfg.KvLoraRank + qkRope) * 4);
        var kComp = Ops.Contiguous(Ops.View2d(ckv, _cfg.KvLoraRank, tLen, nb1C, 0));
        var kRopeRaw = Ops.Contiguous(Ops.View2d(ckv, qkRope, tLen, nb1C, (ulong)(_cfg.KvLoraRank * 4)));

        var kvNormed = Ops.Mul(Ops.RmsNorm(kComp, eps), _w[$"{ap}.kv_a_layernorm.weight"]);
        var kvExp = Ops.Reshape(Ops.Linear(kvNormed, _w[$"{ap}.kv_b_proj.weight"]), new long[] { tLen, nH, qkNope + vDim });
        ulong nb1Kv = (ulong)((qkNope + vDim) * 4);
        ulong nb2Kv = (ulong)nH * nb1Kv;
        var kNope = Ops.Contiguous(Ops.View3d(kvExp, qkNope, nH, tLen, nb1Kv, nb2Kv, 0));
        var vCur = Ops.Contiguous(Ops.View3d(kvExp, vDim, nH, tLen, nb1Kv, nb2Kv, (ulong)(qkNope * 4)));

        var kRope1 = Ops.Rope(Ops.Reshape(kRopeRaw, new long[] { tLen, 1, qkRope }), pos, qkRope, mode: 0, nCtxOrig: 0, freqBase: _cfg.RopeTheta);
        var kRope = Ops.Repeat(kRope1, new long[] { tLen, nH, qkRope });
        var kFull = Ops.Reshape(
            Ops.Concat(
                Ops.Reshape(kNope, new long[] { tLen * nH, qkNope }),
                Ops.Reshape(kRope, new long[] { tLen * nH, qkRope }), 1),
            new long[] { tLen, nH, qkDim });

        var qFa = Ops.Contiguous(Ops.PermutePt(Ops.Reshape(qFull, new long[] { 1, tLen, nH, qkDim }), 0, 2, 1, 3));
        var kFa = Ops.Contiguous(Ops.PermutePt(Ops.Reshape(kFull, new long[] { 1, tLen, nH, qkDim }), 0, 2, 1, 3));
        var vFa = Ops.Contiguous(Ops.PermutePt(Ops.Reshape(vCur, new long[] { 1, tLen, nH, vDim }), 0, 2, 1, 3));

        var (kw, vw) = _state.MlaKvViews(layerIdx);
        var kWritten = Ops.SetRows(kw, kFa, pos);
        var vWritten = Ops.SetRows(vw, vFa, pos);

        Tensor kRead, vRead;
        if (isDecode)
        {
            kRead = kWritten;
            vRead = vWritten;
        }
        else
        {
            ulong nb1K = (ulong)(qkDim * 2);
            ulong nb2K = (ulong)MaxCtx * nb1K;
            ulong nb1V = (ulong)(vDim * 2);
            ulong nb2V = (ulong)MaxCtx * nb1V;
            kRead = Ops.Contiguous(Ops.View3d(kWritten, qkDim, tLen, nH, nb1K, nb2K, 0));
            vRead = Ops.Contiguous(Ops.View3d(vWritten, vDim, tLen, nH, nb1V, nb2V, 0));
        }

        var attn = Ops.FlashAttn(qFa, kRead, vRead, maskF16, _mlaScale);
        var gate = Ops.Reshape(Ops.Sigmoid(Ops.Linear(h, _w[$"{ap}.g_proj.weight"])), new long[] { tLen, nH, 1 });
        attn = Ops.Mul(attn, gate);
        return Ops.Linear(Ops.Reshape(Ops.Contiguous(attn), new long[] { tLen, _cfg.ProjDim }), _w[$"{ap}.dense.weight"]);
    }

    private Tensor MlpLayer(Tensor h, int layerIdx, int tLen)
    {
        string mp = $"model.model.layers.{layerIdx}.mlp";
        if (layerIdx < _cfg.FirstKDenseReplace)
        {
            var gate = Ops.Silu(Ops.Linear(h, _w[$"{mp}.gate_proj.weight"]));
            var up = Ops.Linear(h, _w[$"{mp}.up_proj.weight"]);
            return Ops.Linear(Ops.Mul(gate, up), _w[$"{mp}.down_proj.weight"]);
        }

        int nExp = _cfg.NumExperts;
        int topK = _cfg.NumExpertsPerTok;
        int hidden = _cfg.HiddenSize;

        var scores = Ops.Sigmoid(Ops.Linear(h, _w[$"{mp}.gate.weight"]));
        var sRoute = Ops.Add(scores, _w[$"{mp}.gate.expert_bias"]);
        var ids = Ops.MoeGroupTopK(sRoute, topK, _cfg.NGroup, _cfg.TopkGroup, 2);

        var wRaw = Ops.Reshape(Ops.GetRows(Ops.Reshape(scores, new long[] { tLen, nExp, 1 }), ids), new long[] { tLen, topK });
        var wSum = Ops.ScaleBias(Ops.SumRows(wRaw), 1f, 1e-20f);
        var wNorm = Ops.Reshape(Ops.Scale(Ops.Div(wRaw, wSum), _cfg.RoutedScalingFactor), new long[] { tLen, topK, 1 });

        var hExp = Ops.Reshape(h, new long[] { tLen, 1, hidden });
        var eGate = Ops.MulMatId(_w[$"{mp}.experts.gate_proj.weight"], hExp, ids);
        var eUp = Ops.MulMatId(_w[$"{mp}.experts.up_proj.weight"], hExp, ids);
        var eAct = Ops.Mul(Ops.Silu(eGate), eUp);
        var eDown = Ops.MulMatId(_w[$"{mp}.experts.down_proj.weight"], eAct, ids);
        var eWeighted = Ops.Mul(eDown, wNorm);

        var ePerm = Ops.Contiguous(Ops.PermutePt(Ops.Reshape(eWeighted, new long[] { 1, tLen, topK, hidden }), 0, 1, 3, 2));
        var routedOut = Ops.Reshape(Ops.SumRows(ePerm), new long[] { tLen, hidden });

        var shGate = Ops.Silu(Ops.Linear(h, _w[$"{mp}.shared_experts.gate_proj.weight"]));
        var shUp = Ops.Linear(h, _w[$"{mp}.shared_experts.up_proj.weight"]);
        var sharedOut = Ops.Linear(Ops.Mul(shGate, shUp), _w[$"{mp}.shared_experts.down_proj.weight"]);
        return Ops.Add(routedOut, sharedOut);
    }

    private (Graph g, Tensor xIn, Tensor pos, Tensor lastH, Tensor stopLogits) BuildGraph(int seqLen, bool isDecode)
    {
        var g = new Graph(_exec, _gpu, 16384);
        g.Enter();
        var xIn = g.Input(new long[] { seqLen, _cfg.HiddenSize }, new float[seqLen * _cfg.HiddenSize]);
        Tensor pos, maskF16;
        if (isDecode)
        {
            pos = g.InputI32(new long[] { 1 }, new[] { 0 });
            maskF16 = _maskTable.Row(pos, MaxCtx);
        }
        else
        {
            pos = g.InputI32(new long[] { seqLen }, AudioVaeCommon.Arange(seqLen));
            maskF16 = _maskTable.Prefill(seqLen);
        }

        var x = xIn;
        for (int l = 0; l < _cfg.NumHiddenLayers; l++)
        {
            string lp = $"model.model.layers.{l}";
            var h = Ops.Mul(Ops.RmsNorm(x, _cfg.RmsNormEps), _w[$"{lp}.input_layernorm.weight"]);
            var attnOut = ((l + 1) % _cfg.LayerGroupSize == 0)
                ? MlaLayer(h, pos, maskF16, l, seqLen, isDecode)
                : KdaLayer(h, l, seqLen);
            x = Ops.Add(x, attnOut);

            var h2 = Ops.Mul(Ops.RmsNorm(x, _cfg.RmsNormEps), _w[$"{lp}.post_attention_layernorm.weight"]);
            var mlpOut = MlpLayer(h2, l, seqLen);
            x = Ops.Add(x, mlpOut);
        }

        x = Ops.Mul(Ops.RmsNorm(x, _cfg.RmsNormEps), _w["model.model.norm.weight"]);
        Tensor lastH = seqLen == 1
            ? x
            : Ops.Contiguous(Ops.View2d(x, _cfg.HiddenSize, 1, (ulong)(_cfg.HiddenSize * 4), (ulong)((long)(seqLen - 1) * _cfg.HiddenSize * 4)));

        var stopLogits = Ops.Add(Ops.Linear(lastH, _w["stop_head.weight"]), _w["stop_head.bias"]);
        lastH.MarkOutput();
        stopLogits.MarkOutput();
        g.Exit();
        g.SetMatmulF32Acc(true);
        return (g, xIn, pos, lastH, stopLogits);
    }

    public float[] EmbedTokens(int[] tokenIds)
    {
        using var g = new Graph(_exec, _gpu);
        g.Enter();
        var idsT = g.InputI32(new long[] { tokenIds.Length }, tokenIds);
        var emb = Ops.GetRows(_w["model.model.word_embeddings.weight"], idsT);
        emb.MarkOutput();
        g.Exit();
        g.AllocStatic();
        g.ComputeStatic();
        return emb.ToFloats(g);
    }

    public float[] ProjectSpeaker(float[] spkEmbsFlat, int numSpeakers)
    {
        using var g = new Graph(_exec, _gpu);
        g.Enter();
        var sIn = g.Input(new long[] { numSpeakers, 192 }, spkEmbsFlat);
        var outT = Ops.Add(Ops.Linear(sIn, _w["spk_head.weight"]), _w["spk_head.bias"]);
        outT.MarkOutput();
        g.Exit();
        g.SetMatmulF32Acc(true);
        g.AllocStatic();
        g.ComputeStatic();
        return outT.ToFloats(g);
    }

    public (float[] Hidden, float[] StopLogits) Prefill(float[] inputsEmbedsFlat, int tLen)
    {
        if (tLen > MaxCtx) throw new ArgumentOutOfRangeException(nameof(tLen), $"Prompt length {tLen} exceeds MaxCtx={MaxCtx}");
        _state.Reset(_exec);
        var (g, xIn, _, hOut, stopOut) = BuildGraph(seqLen: tLen, isDecode: false);
        using (g)
        {
            g.AllocStatic();
            g.UploadInput(xIn, inputsEmbedsFlat);
            g.ComputeStatic();
            return (hOut.ToFloats(g), stopOut.ToFloats(g));
        }
    }

    public (float[] Hidden, float[] StopLogits) DecodeStep(ReadOnlySpan<float> embed1536, int position)
    {
        _pos1Buf[0] = position;
        _gDec.UploadInput(_decXIn, embed1536);
        _gDec.SetInput(_decPosIn, _pos1Buf);
        _gDec.ComputeStatic();
        _decHOut.ReadInto(_gDec, _decHBuf);
        _decStopOut.ReadInto(_gDec, _decStopBuf);
        var hCopy = new float[_cfg.HiddenSize];
        var sCopy = new float[2];
        Array.Copy(_decHBuf, hCopy, hCopy.Length);
        Array.Copy(_decStopBuf, sCopy, 2);
        return (hCopy, sCopy);
    }

    public void Dispose()
    {
        _gDec.Dispose();
        _state.Dispose();
        _expAMem?.Dispose();
        if (_ownsMaskTable) _maskTable.Dispose();
    }
}

/// <summary>
/// Multi-slot GPU recurrent KDA, short-conv, and MLA KV state for continuous batching
/// (slots <c>0 .. MaxBatch - 1</c> laid out contiguously per layer so bucket <c>B</c> views
/// <c>0 .. B - 1</c> are contiguous with zero gather/scatter overhead).
/// </summary>
public sealed class BatchedBackboneState : IDisposable
{
    public int NumLayers { get; }
    public int GroupSize { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int QkHeadDim { get; }
    public int VHeadDim { get; }
    public int ConvHist { get; }
    public int ProjDim { get; }
    public int MaxCtx { get; }
    public int MaxBatch { get; }

    private readonly int[] _kdaSlot;
    private readonly int[] _mlaSlot;
    private readonly int _nKda;
    private readonly int _nMla;

    private readonly Memory _mem;
    private readonly Memory _zeroMem;

    public Tensor KdaState { get; }
    public Tensor ConvQ { get; }
    public Tensor ConvK { get; }
    public Tensor ConvV { get; }
    public Tensor MlaK { get; }
    public Tensor MlaV { get; }

    private readonly Tensor _zeroKdaSlotGpu;
    private readonly Tensor _zeroConvSlotGpu;

    private readonly ulong _kdaSlotBytes;
    private readonly ulong _convSlotBytes;
    private readonly ulong _mlaKSlotBytes;
    private readonly ulong _mlaVSlotBytes;

    public BatchedBackboneState(Device gpu, LlmConfig cfg, int maxBatch, int maxCtx = 1024)
    {
        if (maxBatch <= 0) throw new ArgumentOutOfRangeException(nameof(maxBatch));
        NumLayers = cfg.NumHiddenLayers;
        GroupSize = cfg.LayerGroupSize;
        NumHeads = cfg.NumAttentionHeads;
        HeadDim = cfg.HeadDim;
        QkHeadDim = cfg.QkHeadDim;
        VHeadDim = cfg.VHeadDim;
        ConvHist = cfg.ShortConvKernelSize - 1;
        ProjDim = cfg.ProjDim;
        MaxCtx = maxCtx;
        MaxBatch = maxBatch;

        _kdaSlot = new int[NumLayers];
        _mlaSlot = new int[NumLayers];
        int nKda = 0, nMla = 0;
        for (int l = 0; l < NumLayers; l++)
        {
            if ((l + 1) % GroupSize == 0) { _mlaSlot[l] = nMla++; _kdaSlot[l] = -1; }
            else { _kdaSlot[l] = nKda++; _mlaSlot[l] = -1; }
        }
        _nKda = nKda;
        _nMla = nMla;

        _kdaSlotBytes = (ulong)((long)NumHeads * HeadDim * HeadDim * 4);
        _convSlotBytes = (ulong)((long)ConvHist * ProjDim * 4);
        _mlaKSlotBytes = (ulong)((long)NumHeads * MaxCtx * QkHeadDim * 2);
        _mlaVSlotBytes = (ulong)((long)NumHeads * MaxCtx * VHeadDim * 2);

        ulong kdaBytes = (ulong)nKda * (ulong)maxBatch * _kdaSlotBytes;
        ulong convBytes = (ulong)nKda * (ulong)maxBatch * _convSlotBytes;
        ulong mlaKBytes = (ulong)nMla * (ulong)maxBatch * _mlaKSlotBytes;
        ulong mlaVBytes = (ulong)nMla * (ulong)maxBatch * _mlaVSlotBytes;

        _mem = new Memory(gpu, kdaBytes + 3 * convBytes + mlaKBytes + mlaVBytes + 8192);
        var zKda = new byte[kdaBytes];
        var zConv = new byte[convBytes];
        var zMk = new byte[mlaKBytes];
        var zMv = new byte[mlaVBytes];

        // Per-layer contiguous slots: [nKda * MaxBatch, H, hd, hd]
        KdaState = _mem.Tensor(new long[] { (long)nKda * maxBatch, NumHeads, HeadDim, HeadDim }, Ops.F32, zKda);
        ConvQ = _mem.Tensor(new long[] { nKda, maxBatch, ConvHist, ProjDim }, Ops.F32, zConv);
        ConvK = _mem.Tensor(new long[] { nKda, maxBatch, ConvHist, ProjDim }, Ops.F32, zConv);
        ConvV = _mem.Tensor(new long[] { nKda, maxBatch, ConvHist, ProjDim }, Ops.F32, zConv);
        MlaK = _mem.Tensor(new long[] { (long)nMla * maxBatch, NumHeads, MaxCtx, QkHeadDim }, Ops.F16, zMk);
        MlaV = _mem.Tensor(new long[] { (long)nMla * maxBatch, NumHeads, MaxCtx, VHeadDim }, Ops.F16, zMv);

        _zeroMem = new Memory(gpu, _kdaSlotBytes + _convSlotBytes + 512);
        _zeroKdaSlotGpu = _zeroMem.Tensor(new long[] { NumHeads, HeadDim, HeadDim }, Ops.F32, new byte[_kdaSlotBytes]);
        _zeroConvSlotGpu = _zeroMem.Tensor(new long[] { ConvHist, ProjDim }, Ops.F32, new byte[_convSlotBytes]);
    }

    public void ResetSlot(IExecutionContext exec, int slot)
    {
        if ((uint)slot >= (uint)MaxBatch) throw new ArgumentOutOfRangeException(nameof(slot));
        for (int s = 0; s < _nKda; s++)
        {
            ulong kdaOff = (ulong)(s * MaxBatch + slot) * _kdaSlotBytes;
            ulong convOff = (ulong)(s * MaxBatch + slot) * _convSlotBytes;
            exec.CopyTensorBytes(_zeroKdaSlotGpu, 0, KdaState, kdaOff, _kdaSlotBytes);
            exec.CopyTensorBytes(_zeroConvSlotGpu, 0, ConvQ, convOff, _convSlotBytes);
            exec.CopyTensorBytes(_zeroConvSlotGpu, 0, ConvK, convOff, _convSlotBytes);
            exec.CopyTensorBytes(_zeroConvSlotGpu, 0, ConvV, convOff, _convSlotBytes);
        }
    }

    public void CopySlot(IExecutionContext exec, int srcSlot, int dstSlot)
    {
        if (srcSlot == dstSlot) return;
        if ((uint)srcSlot >= (uint)MaxBatch) throw new ArgumentOutOfRangeException(nameof(srcSlot));
        if ((uint)dstSlot >= (uint)MaxBatch) throw new ArgumentOutOfRangeException(nameof(dstSlot));
        for (int s = 0; s < _nKda; s++)
        {
            ulong kdaSrc = (ulong)(s * MaxBatch + srcSlot) * _kdaSlotBytes;
            ulong kdaDst = (ulong)(s * MaxBatch + dstSlot) * _kdaSlotBytes;
            exec.CopyTensorBytes(KdaState, kdaSrc, KdaState, kdaDst, _kdaSlotBytes);

            ulong convSrc = (ulong)(s * MaxBatch + srcSlot) * _convSlotBytes;
            ulong convDst = (ulong)(s * MaxBatch + dstSlot) * _convSlotBytes;
            exec.CopyTensorBytes(ConvQ, convSrc, ConvQ, convDst, _convSlotBytes);
            exec.CopyTensorBytes(ConvK, convSrc, ConvK, convDst, _convSlotBytes);
            exec.CopyTensorBytes(ConvV, convSrc, ConvV, convDst, _convSlotBytes);
        }
        for (int s = 0; s < _nMla; s++)
        {
            ulong mkSrc = (ulong)(s * MaxBatch + srcSlot) * _mlaKSlotBytes;
            ulong mkDst = (ulong)(s * MaxBatch + dstSlot) * _mlaKSlotBytes;
            exec.CopyTensorBytes(MlaK, mkSrc, MlaK, mkDst, _mlaKSlotBytes);

            ulong mvSrc = (ulong)(s * MaxBatch + srcSlot) * _mlaVSlotBytes;
            ulong mvDst = (ulong)(s * MaxBatch + dstSlot) * _mlaVSlotBytes;
            exec.CopyTensorBytes(MlaV, mvSrc, MlaV, mvDst, _mlaVSlotBytes);
        }
    }

    public Tensor KdaStateSlotView(int layerIdx, int slot)
    {
        int s = _kdaSlot[layerIdx];
        ulong off = (ulong)(s * MaxBatch + slot) * _kdaSlotBytes;
        return Ops.View3d(KdaState, HeadDim, HeadDim, NumHeads,
                          (ulong)(HeadDim * 4), (ulong)(HeadDim * HeadDim * 4), off);
    }

    public Tensor KdaStateBatchView(int layerIdx, int bsz)
    {
        int s = _kdaSlot[layerIdx];
        ulong off = (ulong)(s * MaxBatch) * _kdaSlotBytes;
        return Ops.View4d(KdaState, HeadDim, HeadDim, NumHeads, bsz,
                          (ulong)(HeadDim * 4), (ulong)(HeadDim * HeadDim * 4), _kdaSlotBytes, off);
    }

    public (Tensor cq, Tensor ck, Tensor cv) ConvSlotViews(int layerIdx, int slot)
    {
        int s = _kdaSlot[layerIdx];
        ulong nb1 = (ulong)(ProjDim * 4);
        ulong off = (ulong)(s * MaxBatch + slot) * _convSlotBytes;
        return (
            Ops.View2d(ConvQ, ProjDim, ConvHist, nb1, off),
            Ops.View2d(ConvK, ProjDim, ConvHist, nb1, off),
            Ops.View2d(ConvV, ProjDim, ConvHist, nb1, off));
    }

    public (Tensor cq, Tensor ck, Tensor cv) ConvBatchViews(int layerIdx, int bsz)
    {
        int s = _kdaSlot[layerIdx];
        ulong nb1 = (ulong)(ProjDim * 4);
        ulong off = (ulong)(s * MaxBatch) * _convSlotBytes;
        return (
            Ops.View3d(ConvQ, ProjDim, ConvHist, bsz, nb1, _convSlotBytes, off),
            Ops.View3d(ConvK, ProjDim, ConvHist, bsz, nb1, _convSlotBytes, off),
            Ops.View3d(ConvV, ProjDim, ConvHist, bsz, nb1, _convSlotBytes, off));
    }

    public (Tensor kw, Tensor vw) MlaKvSlotViews(int layerIdx, int slot)
    {
        int s = _mlaSlot[layerIdx];
        ulong nb1K = (ulong)(QkHeadDim * 2);
        ulong nb2K = (ulong)MaxCtx * nb1K;
        ulong nb1V = (ulong)(VHeadDim * 2);
        ulong nb2V = (ulong)MaxCtx * nb1V;
        return (
            Ops.View3d(MlaK, QkHeadDim, MaxCtx, NumHeads, nb1K, nb2K, (ulong)(s * MaxBatch + slot) * _mlaKSlotBytes),
            Ops.View3d(MlaV, VHeadDim, MaxCtx, NumHeads, nb1V, nb2V, (ulong)(s * MaxBatch + slot) * _mlaVSlotBytes));
    }

    public (Tensor kw, Tensor vw) MlaKvBatchViews(int layerIdx, int bsz)
    {
        int s = _mlaSlot[layerIdx];
        ulong nb1K = (ulong)(QkHeadDim * 2);
        ulong nb2K = (ulong)MaxCtx * nb1K;
        ulong nb1V = (ulong)(VHeadDim * 2);
        ulong nb2V = (ulong)MaxCtx * nb1V;
        return (
            Ops.View4d(MlaK, QkHeadDim, MaxCtx, NumHeads, bsz, nb1K, nb2K, _mlaKSlotBytes, (ulong)(s * MaxBatch) * _mlaKSlotBytes),
            Ops.View4d(MlaV, VHeadDim, MaxCtx, NumHeads, bsz, nb1V, nb2V, _mlaVSlotBytes, (ulong)(s * MaxBatch) * _mlaVSlotBytes));
    }

    public void Dispose()
    {
        _mem.Dispose();
        _zeroMem.Dispose();
    }
}

/// <summary>
/// Continuous-batching BailingMoeV3 backbone runner supporting <c>MaxBatch</c> independent
/// sequence slots with lazily built static decode graphs per batch bucket (<c>B = 1, 2, 4, 8</c>).
/// All 18 KDA layers, 6 MLA layers, and 23 MoE layers run fully vectorized across <c>B</c> slots
/// in a single Vulkan Graph Replay with per-slot causal positions.
/// </summary>
public sealed class BailingMoeV3BatchRunner : IDisposable
{
    private sealed class DecodePlan : IDisposable
    {
        public required Graph G;
        public required Tensor XIn;
        public required Tensor PosIn;
        public required Tensor HOut;
        public required Tensor StopOut;
        public void Dispose() => G.Dispose();
    }

    private readonly IExecutionContext _exec;
    private readonly Device _gpu;
    private readonly IReadOnlyDictionary<string, Tensor> _w;
    private readonly LlmConfig _cfg;
    private readonly float _mlaScale;
    private readonly CausalMaskTable _maskTable;
    private readonly Dictionary<int, Tensor> _expA;
    private readonly BatchedBackboneState _state;
    private readonly Dictionary<int, DecodePlan> _decPlans = new();

    public int HiddenSize => _cfg.HiddenSize;
    public int MaxCtx { get; }
    public int MaxBatch { get; }

    public BailingMoeV3BatchRunner(
        IExecutionContext exec,
        IReadOnlyDictionary<string, Tensor> weights,
        LlmConfig cfg,
        CausalMaskTable sharedMaskTable,
        Dictionary<int, Tensor> sharedExpA,
        int maxBatch = 8,
        int maxCtx = 1024,
        bool prebuildBuckets = false)
    {
        _exec = exec;
        _gpu = exec.Gpu();
        _w = weights;
        _cfg = cfg;
        MaxCtx = maxCtx;
        MaxBatch = maxBatch;
        _mlaScale = 1f / MathF.Sqrt(cfg.QkHeadDim);
        _maskTable = sharedMaskTable;
        _expA = sharedExpA;
        _state = new BatchedBackboneState(_gpu, cfg, maxBatch, maxCtx);

        // Always pre-build B=1 so single-request latency has zero cold graph build
        GetOrBuildDecodePlan(1);
        if (prebuildBuckets)
        {
            for (int b = 2; b <= maxBatch; b *= 2)
                GetOrBuildDecodePlan(b);
            if ((maxBatch & (maxBatch - 1)) != 0)
                GetOrBuildDecodePlan(maxBatch);
        }
    }

    public void ResetSlot(int slot) => _state.ResetSlot(_exec, slot);
    public void CopySlot(int srcSlot, int dstSlot) => _state.CopySlot(_exec, srcSlot, dstSlot);

    private Tensor ShortConvSiluSlot(Tensor x, Tensor convState, Tensor convW, int tLen)
    {
        var padded = Ops.Concat(convState, x, 0);
        var y = Ops.Silu(Ops.Conv1dDw(padded, convW, stride: 1, pad: 0, dilation: 1));
        ulong nb1 = (ulong)(_cfg.ProjDim * 4);
        var newSt = Ops.Contiguous(Ops.View2d(padded, _cfg.ProjDim, _state.ConvHist, nb1, (ulong)tLen * nb1));
        Ops.Cpy(newSt, convState);
        return y;
    }

    /// <summary>Vectorized K=4 depthwise short-conv + SiLU for B independent decode slots (tLen=1).</summary>
    private Tensor ShortConvSiluBatch(Tensor x, Tensor convState, Tensor convW, int bsz)
    {
        if (bsz == 1)
            return ShortConvSiluSlot(x, Ops.Reshape(convState, new long[] { _state.ConvHist, _cfg.ProjDim }), convW, 1);
        int c = _cfg.ProjDim;
        int hist = _state.ConvHist; // 3
        int k = hist + 1;           // 4
        // For bsz==1, ggml collapses the leading 1 so convState has rank 2 [3, C] -> concat along pt_dim=0.
        Tensor padded = bsz == 1
            ? Ops.Reshape(Ops.Concat(Ops.Reshape(convState, new long[] { hist, c }), Ops.Reshape(x, new long[] { 1, c }), 0),
                          new long[] { 1, k, c })
            : Ops.Concat(convState, Ops.Reshape(x, new long[] { bsz, 1, c }), 1); // [B, 4, C]
        var paddedPerm = Ops.Contiguous(Ops.PermutePt(Ops.Reshape(padded, new long[] { 1, bsz, k, c }), 0, 1, 3, 2)); // [1, B, C, 4]
        var w4 = Ops.Reshape(convW, new long[] { 1, 1, c, k });
        var y = Ops.Silu(Ops.Reshape(Ops.SumRows(Ops.Mul(paddedPerm, w4)), new long[] { bsz, c }));

        ulong nb1 = (ulong)(c * 4);
        ulong nb2 = (ulong)(k * c * 4);
        var newSt = Ops.Contiguous(Ops.View3d(padded, c, hist, bsz, nb1, nb2, nb1));
        Ops.Cpy(newSt, convState);
        return y;
    }

    private Tensor KdaLayerSlot(Tensor h, int layerIdx, int slot, int tLen)
    {
        string ap = $"model.model.layers.{layerIdx}.attention";
        var (cqSt, ckSt, cvSt) = _state.ConvSlotViews(layerIdx, slot);

        var q = ShortConvSiluSlot(Ops.Linear(h, _w[$"{ap}.q_proj.weight"]), cqSt, _w[$"{ap}.q_conv1d.weight"], tLen);
        var k = ShortConvSiluSlot(Ops.Linear(h, _w[$"{ap}.k_proj.weight"]), ckSt, _w[$"{ap}.k_conv1d.weight"], tLen);
        var v = ShortConvSiluSlot(Ops.Linear(h, _w[$"{ap}.v_proj.weight"]), cvSt, _w[$"{ap}.v_conv1d.weight"], tLen);

        int nH = _cfg.NumAttentionHeads;
        int hd = _cfg.HeadDim;
        var q4 = Ops.L2Norm(Ops.Reshape(q, new long[] { 1, tLen, nH, hd }), 1e-6f);
        var k4 = Ops.L2Norm(Ops.Reshape(k, new long[] { 1, tLen, nH, hd }), 1e-6f);
        var v4 = Ops.Reshape(v, new long[] { 1, tLen, nH, hd });

        var fRaw = Ops.Add(Ops.Linear(h, _w[$"{ap}.f_proj.weight"]), _w[$"{ap}.dt_bias"]);
        var f4 = Ops.Reshape(fRaw, new long[] { 1, tLen, nH, hd });
        var g4 = Ops.Scale(Ops.Sigmoid(Ops.Mul(f4, _expA[layerIdx])), _cfg.KdaLowerBound);
        var beta4 = Ops.Reshape(Ops.Sigmoid(Ops.Linear(h, _w[$"{ap}.b_proj.weight"])), new long[] { 1, tLen, nH, 1 });

        var stView = _state.KdaStateSlotView(layerIdx, slot);
        var gdn = Ops.GatedDeltaNet(q4, k4, v4, g4, beta4, stView);

        ulong nb1 = (ulong)(_cfg.ProjDim * 4);
        var oFlat = Ops.Contiguous(Ops.View2d(gdn, _cfg.ProjDim, tLen, nb1, 0));
        var newSt = Ops.View3d(gdn, hd, hd, nH, (ulong)(hd * 4), (ulong)(hd * hd * 4), (ulong)tLen * nb1);
        Ops.Cpy(newSt, stView);

        var o3 = Ops.Reshape(oFlat, new long[] { tLen, nH, hd });
        var gOut = Ops.Reshape(Ops.Linear(h, _w[$"{ap}.g_proj.weight"]), new long[] { tLen, nH, hd });
        var oNormed = Ops.Mul(Ops.Mul(Ops.RmsNorm(o3, _cfg.RmsNormEps), _w[$"{ap}.o_norm.weight"]), Ops.Sigmoid(gOut));
        return Ops.Linear(Ops.Reshape(oNormed, new long[] { tLen, _cfg.ProjDim }), _w[$"{ap}.o_proj.weight"]);
    }

    private Tensor KdaLayerBatch(Tensor h, int layerIdx, int bsz)
    {
        string ap = $"model.model.layers.{layerIdx}.attention";
        var (cqSt, ckSt, cvSt) = _state.ConvBatchViews(layerIdx, bsz);

        var q = ShortConvSiluBatch(Ops.Linear(h, _w[$"{ap}.q_proj.weight"]), cqSt, _w[$"{ap}.q_conv1d.weight"], bsz);
        var k = ShortConvSiluBatch(Ops.Linear(h, _w[$"{ap}.k_proj.weight"]), ckSt, _w[$"{ap}.k_conv1d.weight"], bsz);
        var v = ShortConvSiluBatch(Ops.Linear(h, _w[$"{ap}.v_proj.weight"]), cvSt, _w[$"{ap}.v_conv1d.weight"], bsz);

        int nH = _cfg.NumAttentionHeads;
        int hd = _cfg.HeadDim;
        var q4 = Ops.L2Norm(Ops.Reshape(q, new long[] { bsz, 1, nH, hd }), 1e-6f);
        var k4 = Ops.L2Norm(Ops.Reshape(k, new long[] { bsz, 1, nH, hd }), 1e-6f);
        var v4 = Ops.Reshape(v, new long[] { bsz, 1, nH, hd });

        var fRaw = Ops.Add(Ops.Linear(h, _w[$"{ap}.f_proj.weight"]), _w[$"{ap}.dt_bias"]);
        var f4 = Ops.Reshape(fRaw, new long[] { bsz, 1, nH, hd });
        var g4 = Ops.Scale(Ops.Sigmoid(Ops.Mul(f4, _expA[layerIdx])), _cfg.KdaLowerBound);
        var beta4 = Ops.Reshape(Ops.Sigmoid(Ops.Linear(h, _w[$"{ap}.b_proj.weight"])), new long[] { bsz, 1, nH, 1 });

        var stView = _state.KdaStateBatchView(layerIdx, bsz);
        var gdn = Ops.GatedDeltaNet(q4, k4, v4, g4, beta4, stView);

        ulong nb1 = (ulong)(_cfg.ProjDim * 4);
        var oFlat = Ops.Contiguous(Ops.View2d(gdn, _cfg.ProjDim, bsz, nb1, 0));
        var newSt = Ops.View4d(gdn, hd, hd, nH, bsz,
                               (ulong)(hd * 4), (ulong)(hd * hd * 4), (ulong)((long)nH * hd * hd * 4),
                               (ulong)bsz * nb1);
        Ops.Cpy(newSt, stView);

        var o3 = Ops.Reshape(oFlat, new long[] { bsz, nH, hd });
        var gOut = Ops.Reshape(Ops.Linear(h, _w[$"{ap}.g_proj.weight"]), new long[] { bsz, nH, hd });
        var oNormed = Ops.Mul(Ops.Mul(Ops.RmsNorm(o3, _cfg.RmsNormEps), _w[$"{ap}.o_norm.weight"]), Ops.Sigmoid(gOut));
        return Ops.Linear(Ops.Reshape(oNormed, new long[] { bsz, _cfg.ProjDim }), _w[$"{ap}.o_proj.weight"]);
    }

    private Tensor MlaLayerSlotPrefill(Tensor h, Tensor pos, Tensor maskF16, int layerIdx, int slot, int tLen)
    {
        string ap = $"model.model.layers.{layerIdx}.attention";
        int nH = _cfg.NumAttentionHeads;
        int qkNope = _cfg.QkNopeHeadDim;
        int qkRope = _cfg.QkRopeHeadDim;
        int qkDim = _cfg.QkHeadDim;
        int vDim = _cfg.VHeadDim;
        float eps = _cfg.RmsNormEps;

        var qa = Ops.Mul(Ops.RmsNorm(Ops.Linear(h, _w[$"{ap}.q_a_proj.weight"]), eps), _w[$"{ap}.q_a_layernorm.weight"]);
        var qAll = Ops.Reshape(Ops.Linear(qa, _w[$"{ap}.q_b_proj.weight"]), new long[] { tLen, nH, qkDim });
        ulong nb1Q = (ulong)(qkDim * 4);
        ulong nb2Q = (ulong)nH * nb1Q;
        var qNope = Ops.Contiguous(Ops.View3d(qAll, qkNope, nH, tLen, nb1Q, nb2Q, 0));
        var qRopeRaw = Ops.Contiguous(Ops.View3d(qAll, qkRope, nH, tLen, nb1Q, nb2Q, (ulong)(qkNope * 4)));
        var qRope = Ops.Rope(qRopeRaw, pos, qkRope, mode: 0, nCtxOrig: 0, freqBase: _cfg.RopeTheta);
        var qFull = Ops.Reshape(
            Ops.Concat(
                Ops.Reshape(qNope, new long[] { tLen * nH, qkNope }),
                Ops.Reshape(qRope, new long[] { tLen * nH, qkRope }), 1),
            new long[] { tLen, nH, qkDim });

        var ckv = Ops.Linear(h, _w[$"{ap}.kv_a_proj_with_mqa.weight"]);
        ulong nb1C = (ulong)((_cfg.KvLoraRank + qkRope) * 4);
        var kComp = Ops.Contiguous(Ops.View2d(ckv, _cfg.KvLoraRank, tLen, nb1C, 0));
        var kRopeRaw = Ops.Contiguous(Ops.View2d(ckv, qkRope, tLen, nb1C, (ulong)(_cfg.KvLoraRank * 4)));

        var kvNormed = Ops.Mul(Ops.RmsNorm(kComp, eps), _w[$"{ap}.kv_a_layernorm.weight"]);
        var kvExp = Ops.Reshape(Ops.Linear(kvNormed, _w[$"{ap}.kv_b_proj.weight"]), new long[] { tLen, nH, qkNope + vDim });
        ulong nb1Kv = (ulong)((qkNope + vDim) * 4);
        ulong nb2Kv = (ulong)nH * nb1Kv;
        var kNope = Ops.Contiguous(Ops.View3d(kvExp, qkNope, nH, tLen, nb1Kv, nb2Kv, 0));
        var vCur = Ops.Contiguous(Ops.View3d(kvExp, vDim, nH, tLen, nb1Kv, nb2Kv, (ulong)(qkNope * 4)));

        var kRope1 = Ops.Rope(Ops.Reshape(kRopeRaw, new long[] { tLen, 1, qkRope }), pos, qkRope, mode: 0, nCtxOrig: 0, freqBase: _cfg.RopeTheta);
        var kRope = Ops.Repeat(kRope1, new long[] { tLen, nH, qkRope });
        var kFull = Ops.Reshape(
            Ops.Concat(
                Ops.Reshape(kNope, new long[] { tLen * nH, qkNope }),
                Ops.Reshape(kRope, new long[] { tLen * nH, qkRope }), 1),
            new long[] { tLen, nH, qkDim });

        var qFa = Ops.Contiguous(Ops.PermutePt(Ops.Reshape(qFull, new long[] { 1, tLen, nH, qkDim }), 0, 2, 1, 3));
        var kFa = Ops.Contiguous(Ops.PermutePt(Ops.Reshape(kFull, new long[] { 1, tLen, nH, qkDim }), 0, 2, 1, 3));
        var vFa = Ops.Contiguous(Ops.PermutePt(Ops.Reshape(vCur, new long[] { 1, tLen, nH, vDim }), 0, 2, 1, 3));

        var (kw, vw) = _state.MlaKvSlotViews(layerIdx, slot);
        var kWritten = Ops.SetRows(kw, kFa, pos);
        var vWritten = Ops.SetRows(vw, vFa, pos);

        ulong nb1K = (ulong)(qkDim * 2);
        ulong nb2K = (ulong)MaxCtx * nb1K;
        ulong nb1V = (ulong)(vDim * 2);
        ulong nb2V = (ulong)MaxCtx * nb1V;
        var kRead = Ops.Contiguous(Ops.View3d(kWritten, qkDim, tLen, nH, nb1K, nb2K, 0));
        var vRead = Ops.Contiguous(Ops.View3d(vWritten, vDim, tLen, nH, nb1V, nb2V, 0));

        var attn = Ops.FlashAttn(qFa, kRead, vRead, maskF16, _mlaScale);
        var gate = Ops.Reshape(Ops.Sigmoid(Ops.Linear(h, _w[$"{ap}.g_proj.weight"])), new long[] { tLen, nH, 1 });
        attn = Ops.Mul(attn, gate);
        return Ops.Linear(Ops.Reshape(Ops.Contiguous(attn), new long[] { tLen, _cfg.ProjDim }), _w[$"{ap}.dense.weight"]);
    }

    private Tensor MlaLayerBatchDecode(Tensor h, Tensor pos, Tensor posSetRows, Tensor maskF16, int layerIdx, int bsz)
    {
        string ap = $"model.model.layers.{layerIdx}.attention";
        int nH = _cfg.NumAttentionHeads;
        int qkNope = _cfg.QkNopeHeadDim;
        int qkRope = _cfg.QkRopeHeadDim;
        int qkDim = _cfg.QkHeadDim;
        int vDim = _cfg.VHeadDim;
        float eps = _cfg.RmsNormEps;

        // Q path: [B, 1536] -> [B, nH, qkDim]
        var qa = Ops.Mul(Ops.RmsNorm(Ops.Linear(h, _w[$"{ap}.q_a_proj.weight"]), eps), _w[$"{ap}.q_a_layernorm.weight"]);
        var qAll = Ops.Reshape(Ops.Linear(qa, _w[$"{ap}.q_b_proj.weight"]), new long[] { bsz, nH, qkDim });
        ulong nb1Q = (ulong)(qkDim * 4);
        ulong nb2Q = (ulong)nH * nb1Q;
        var qNope = Ops.Contiguous(Ops.View3d(qAll, qkNope, nH, bsz, nb1Q, nb2Q, 0));
        var qRopeRaw = Ops.Contiguous(Ops.View3d(qAll, qkRope, nH, bsz, nb1Q, nb2Q, (ulong)(qkNope * 4)));
        var qRope = Ops.Rope(qRopeRaw, pos, qkRope, mode: 0, nCtxOrig: 0, freqBase: _cfg.RopeTheta);
        var qFull = Ops.Reshape(
            Ops.Concat(
                Ops.Reshape(qNope, new long[] { bsz * nH, qkNope }),
                Ops.Reshape(qRope, new long[] { bsz * nH, qkRope }), 1),
            new long[] { bsz, nH, qkDim });

        // KV path: [B, 1536] -> kFull [B, nH, qkDim], vCur [B, nH, vDim]
        var ckv = Ops.Linear(h, _w[$"{ap}.kv_a_proj_with_mqa.weight"]);
        ulong nb1C = (ulong)((_cfg.KvLoraRank + qkRope) * 4);
        var kComp = Ops.Contiguous(Ops.View2d(ckv, _cfg.KvLoraRank, bsz, nb1C, 0));
        var kRopeRaw = Ops.Contiguous(Ops.View2d(ckv, qkRope, bsz, nb1C, (ulong)(_cfg.KvLoraRank * 4)));

        var kvNormed = Ops.Mul(Ops.RmsNorm(kComp, eps), _w[$"{ap}.kv_a_layernorm.weight"]);
        var kvExp = Ops.Reshape(Ops.Linear(kvNormed, _w[$"{ap}.kv_b_proj.weight"]), new long[] { bsz, nH, qkNope + vDim });
        ulong nb1Kv = (ulong)((qkNope + vDim) * 4);
        ulong nb2Kv = (ulong)nH * nb1Kv;
        var kNope = Ops.Contiguous(Ops.View3d(kvExp, qkNope, nH, bsz, nb1Kv, nb2Kv, 0));
        var vCur = Ops.Contiguous(Ops.View3d(kvExp, vDim, nH, bsz, nb1Kv, nb2Kv, (ulong)(qkNope * 4)));

        var kRope1 = Ops.Rope(Ops.Reshape(kRopeRaw, new long[] { bsz, 1, qkRope }), pos, qkRope, mode: 0, nCtxOrig: 0, freqBase: _cfg.RopeTheta);
        var kRope = Ops.Repeat(kRope1, new long[] { bsz, nH, qkRope });
        var kFull = Ops.Reshape(
            Ops.Concat(
                Ops.Reshape(kNope, new long[] { bsz * nH, qkNope }),
                Ops.Reshape(kRope, new long[] { bsz * nH, qkRope }), 1),
            new long[] { bsz, nH, qkDim });

        // Reshape to [B, nH, 1, D] (already contiguous in memory since seq=1!)
        var qFa = Ops.Reshape(qFull, new long[] { bsz, nH, 1, qkDim });
        var kFa = Ops.Reshape(kFull, new long[] { bsz, nH, 1, qkDim });
        var vFa = Ops.Reshape(vCur, new long[] { bsz, nH, 1, vDim });

        var (kw, vw) = _state.MlaKvBatchViews(layerIdx, bsz);
        var kWritten = Ops.SetRows(kw, kFa, posSetRows);
        var vWritten = Ops.SetRows(vw, vFa, posSetRows);

        var attn = Ops.FlashAttn(qFa, kWritten, vWritten, maskF16, _mlaScale); // PT [B, 1, nH, vDim]
        attn = Ops.Reshape(Ops.Contiguous(attn), new long[] { bsz, nH, vDim });
        var gate = Ops.Reshape(Ops.Sigmoid(Ops.Linear(h, _w[$"{ap}.g_proj.weight"])), new long[] { bsz, nH, 1 });
        attn = Ops.Mul(attn, gate);
        return Ops.Linear(Ops.Reshape(attn, new long[] { bsz, _cfg.ProjDim }), _w[$"{ap}.dense.weight"]);
    }

    private Tensor MlpLayer(Tensor h, int layerIdx, int nTok)
    {
        string mp = $"model.model.layers.{layerIdx}.mlp";
        if (layerIdx < _cfg.FirstKDenseReplace)
        {
            var gate = Ops.Silu(Ops.Linear(h, _w[$"{mp}.gate_proj.weight"]));
            var up = Ops.Linear(h, _w[$"{mp}.up_proj.weight"]);
            return Ops.Linear(Ops.Mul(gate, up), _w[$"{mp}.down_proj.weight"]);
        }

        int nExp = _cfg.NumExperts;
        int topK = _cfg.NumExpertsPerTok;
        int hidden = _cfg.HiddenSize;

        var scores = Ops.Sigmoid(Ops.Linear(h, _w[$"{mp}.gate.weight"]));
        var sRoute = Ops.Add(scores, _w[$"{mp}.gate.expert_bias"]);
        var ids = Ops.MoeGroupTopK(sRoute, topK, _cfg.NGroup, _cfg.TopkGroup, 2);

        var wRaw = Ops.Reshape(Ops.GetRows(Ops.Reshape(scores, new long[] { nTok, nExp, 1 }), ids), new long[] { nTok, topK });
        var wSum = Ops.ScaleBias(Ops.SumRows(wRaw), 1f, 1e-20f);
        var wNorm = Ops.Reshape(Ops.Scale(Ops.Div(wRaw, wSum), _cfg.RoutedScalingFactor), new long[] { nTok, topK, 1 });

        var hExp = Ops.Reshape(h, new long[] { nTok, 1, hidden });
        var eGate = Ops.MulMatId(_w[$"{mp}.experts.gate_proj.weight"], hExp, ids);
        var eUp = Ops.MulMatId(_w[$"{mp}.experts.up_proj.weight"], hExp, ids);
        var eAct = Ops.Mul(Ops.Silu(eGate), eUp);
        var eDown = Ops.MulMatId(_w[$"{mp}.experts.down_proj.weight"], eAct, ids);
        var eWeighted = Ops.Mul(eDown, wNorm);

        var ePerm = Ops.Contiguous(Ops.PermutePt(Ops.Reshape(eWeighted, new long[] { 1, nTok, topK, hidden }), 0, 1, 3, 2));
        var routedOut = Ops.Reshape(Ops.SumRows(ePerm), new long[] { nTok, hidden });

        var shGate = Ops.Silu(Ops.Linear(h, _w[$"{mp}.shared_experts.gate_proj.weight"]));
        var shUp = Ops.Linear(h, _w[$"{mp}.shared_experts.up_proj.weight"]);
        var sharedOut = Ops.Linear(Ops.Mul(shGate, shUp), _w[$"{mp}.shared_experts.down_proj.weight"]);
        return Ops.Add(routedOut, sharedOut);
    }

    private DecodePlan GetOrBuildDecodePlan(int bsz)
    {
        if (_decPlans.TryGetValue(bsz, out var hit)) return hit;
        if (bsz <= 0 || bsz > MaxBatch) throw new ArgumentOutOfRangeException(nameof(bsz));

        var g = new Graph(_exec, _gpu, 16384);
        g.Enter();
        var xIn = g.Input(new long[] { bsz, _cfg.HiddenSize }, new float[bsz * _cfg.HiddenSize]);
        var pos = g.InputI32(new long[] { bsz }, new int[bsz]);
        var posSetRows = Ops.Reshape(pos, new long[] { bsz, 1, 1 });
        var maskF16 = Ops.Reshape(_maskTable.Row(pos, MaxCtx), new long[] { bsz, 1, 1, MaxCtx });

        var x = xIn;
        for (int l = 0; l < _cfg.NumHiddenLayers; l++)
        {
            string lp = $"model.model.layers.{l}";
            var h = Ops.Mul(Ops.RmsNorm(x, _cfg.RmsNormEps), _w[$"{lp}.input_layernorm.weight"]);
            var attnOut = ((l + 1) % _cfg.LayerGroupSize == 0)
                ? MlaLayerBatchDecode(h, pos, posSetRows, maskF16, l, bsz)
                : KdaLayerBatch(h, l, bsz);
            x = Ops.Add(x, attnOut);

            var h2 = Ops.Mul(Ops.RmsNorm(x, _cfg.RmsNormEps), _w[$"{lp}.post_attention_layernorm.weight"]);
            var mlpOut = MlpLayer(h2, l, bsz);
            x = Ops.Add(x, mlpOut);
        }

        var hOut = Ops.Mul(Ops.RmsNorm(x, _cfg.RmsNormEps), _w["model.model.norm.weight"]);
        var stopLogits = Ops.Add(Ops.Linear(hOut, _w["stop_head.weight"]), _w["stop_head.bias"]);
        hOut.MarkOutput();
        stopLogits.MarkOutput();
        g.Exit();
        g.SetMatmulF32Acc(true);
        g.AllocStatic();

        var plan = new DecodePlan { G = g, XIn = xIn, PosIn = pos, HOut = hOut, StopOut = stopLogits };
        _decPlans[bsz] = plan;
        return plan;
    }

    public (float[] Hidden, float[] StopLogits) PrefillSlot(int slot, float[] inputsEmbedsFlat, int tLen)
    {
        if ((uint)slot >= (uint)MaxBatch) throw new ArgumentOutOfRangeException(nameof(slot));
        if (tLen > MaxCtx) throw new ArgumentOutOfRangeException(nameof(tLen), $"Prompt length {tLen} exceeds MaxCtx={MaxCtx}");
        _state.ResetSlot(_exec, slot);

        using var g = new Graph(_exec, _gpu, 16384);
        g.Enter();
        var xIn = g.Input(new long[] { tLen, _cfg.HiddenSize }, new float[tLen * _cfg.HiddenSize]);
        var pos = g.InputI32(new long[] { tLen }, AudioVaeCommon.Arange(tLen));
        var maskF16 = _maskTable.Prefill(tLen);

        var x = xIn;
        for (int l = 0; l < _cfg.NumHiddenLayers; l++)
        {
            string lp = $"model.model.layers.{l}";
            var h = Ops.Mul(Ops.RmsNorm(x, _cfg.RmsNormEps), _w[$"{lp}.input_layernorm.weight"]);
            var attnOut = ((l + 1) % _cfg.LayerGroupSize == 0)
                ? MlaLayerSlotPrefill(h, pos, maskF16, l, slot, tLen)
                : KdaLayerSlot(h, l, slot, tLen);
            x = Ops.Add(x, attnOut);

            var h2 = Ops.Mul(Ops.RmsNorm(x, _cfg.RmsNormEps), _w[$"{lp}.post_attention_layernorm.weight"]);
            var mlpOut = MlpLayer(h2, l, tLen);
            x = Ops.Add(x, mlpOut);
        }

        x = Ops.Mul(Ops.RmsNorm(x, _cfg.RmsNormEps), _w["model.model.norm.weight"]);
        var lastH = tLen == 1
            ? x
            : Ops.Contiguous(Ops.View2d(x, _cfg.HiddenSize, 1, (ulong)(_cfg.HiddenSize * 4), (ulong)((long)(tLen - 1) * _cfg.HiddenSize * 4)));
        var stopLogits = Ops.Add(Ops.Linear(lastH, _w["stop_head.weight"]), _w["stop_head.bias"]);
        lastH.MarkOutput();
        stopLogits.MarkOutput();
        g.Exit();
        g.SetMatmulF32Acc(true);
        g.AllocStatic();
        g.UploadInput(xIn, inputsEmbedsFlat);
        g.ComputeStatic();
        return (lastH.ToFloats(g), stopLogits.ToFloats(g));
    }

    public void DecodeBatch(int bsz, ReadOnlySpan<float> embedsFlat, ReadOnlySpan<int> positions,
                            Span<float> hiddenOut, Span<float> stopLogitsOut)
    {
        var plan = GetOrBuildDecodePlan(bsz);
        plan.G.UploadInput(plan.XIn, embedsFlat);
        plan.G.SetInput(plan.PosIn, positions);
        plan.G.ComputeStatic();
        plan.HOut.ReadInto(plan.G, hiddenOut);
        plan.StopOut.ReadInto(plan.G, stopLogitsOut);
    }

    public void Dispose()
    {
        foreach (var p in _decPlans.Values) p.Dispose();
        _decPlans.Clear();
        _state.Dispose();
    }
}
