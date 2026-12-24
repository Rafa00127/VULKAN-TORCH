using System;
using VulkanTorch;

internal static class Program
{
    private static byte[] Bytes(float[] a)
    {
        var b = new byte[a.Length * 4];
        Buffer.BlockCopy(a, 0, b, 0, b.Length);
        return b;
    }

    private static float[] NaiveMatmul(float[] a, float[] b, int M, int K, int N)
    {
        var c = new float[M * N];
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++)
            {
                double s = 0;
                for (int k = 0; k < K; k++) s += a[m * K + k] * b[k * N + n];
                c[m * N + n] = (float)s;
            }
        return c;
    }

    private static float[] NaiveConv1d(float[] x, float[] w, int T, int Cin, int Cout, int K, int pad)
    {
        int Tout = T + 2 * pad - (K - 1);
        var y = new float[Tout * Cout];
        for (int t = 0; t < Tout; t++)
            for (int oc = 0; oc < Cout; oc++)
            {
                double s = 0;
                for (int k = 0; k < K; k++)
                {
                    int ti = t + k - pad;
                    if (ti < 0 || ti >= T) continue;
                    for (int ic = 0; ic < Cin; ic++)
                        s += x[ti * Cin + ic] * w[(oc * Cin + ic) * K + k];
                }
                y[t * Cout + oc] = (float)s;
            }
        return y;
    }

    private static float MaxErr(float[] refv, float[] got)
    {
        float e = 0;
        for (int i = 0; i < refv.Length; i++) e = Math.Max(e, Math.Abs(refv[i] - got[i]));
        return e;
    }

    private static int Main()
    {
        using var rt = new Runtime();
        var dev = rt.Gpu();
        Console.WriteLine($"backend: {rt.Name}");

        var rng = new Random(1);
        int fails = 0;

        // ---- matmul ----
        {
            int M = 8, K = 6, N = 5;
            var A = new float[M * K];
            var B = new float[K * N];
            for (int i = 0; i < A.Length; i++) A[i] = (float)rng.NextDouble();
            for (int i = 0; i < B.Length; i++) B[i] = (float)rng.NextDouble();

            using var wm = new Memory(dev, 1UL << 20);
            var b = wm.Tensor(new long[] { K, N }, Ops.F32, Bytes(B));
            using var g = new Graph(rt, dev);
            g.Enter();
            var a = g.Input(new long[] { M, K }, A);
            var c = Ops.Contiguous(Ops.Matmul(a, b)).MarkOutput();
            var got = c.ToFloats(g);
            g.Exit();

            float e = MaxErr(NaiveMatmul(A, B, M, K, N), got);
            Console.WriteLine($"[{(e < 1e-4 ? " OK " : "FAIL")}] matmul  max_err={e:E2}  buf={c.BackendName}");
            if (e >= 2e-3) fails++;
        }

        // ---- conv1d ----
        {
            int T = 32, Cin = 4, Cout = 6, K = 5, pad = 2;
            var X = new float[T * Cin];
            var W = new float[Cout * Cin * K];
            for (int i = 0; i < X.Length; i++) X[i] = (float)rng.NextDouble();
            for (int i = 0; i < W.Length; i++) W[i] = (float)rng.NextDouble();

            using var wm = new Memory(dev, 1UL << 20);
            var w = wm.Tensor(new long[] { Cout, Cin, K }, Ops.F32, Bytes(W));
            using var g = new Graph(rt, dev);
            g.Enter();
            var x = g.Input(new long[] { T, Cin }, X);
            var y = Ops.Contiguous(Ops.Conv1d(x, w, 1, pad, 1)).MarkOutput();
            var got = y.ToFloats(g);
            g.Exit();

            float e = MaxErr(NaiveConv1d(X, W, T, Cin, Cout, K, pad), got);
            Console.WriteLine($"[{(e < 2e-3 ? " OK " : "FAIL")}] conv1d  max_err={e:E2}");
            if (e >= 2e-3) fails++;
        }

        // ---- native errors must surface as managed exceptions ----
        // Before the C ABI boundary was guarded, each of these killed the process
        // outright: no exception, no stack, no output (exit 127). The intended flow is
        // still "report, then die" -- nothing catches these in real code -- but the
        // message now travels through .NET's error channel with a stack trace naming
        // the C# call site. Reaching the catch at all is the test; the message check
        // just confirms it is the right one.
        {
            using var wm = new Memory(dev, 1UL << 20);
            var a = wm.Tensor(new long[] { 2, 2 }, Ops.F32, Bytes(new float[] { 1, 2, 3, 4 }));
            var b = wm.Tensor(new long[] { 2, 2 }, Ops.F32, Bytes(new float[] { 1, 2, 3, 4 }));

            // Deliberately no Graph.Enter() here.
            ExpectFailure("op outside a Graph scope", "outside a Graph::Scope",
                () => Ops.Add(a, b), ref fails);
        }

        {
            using var g = new Graph(rt, dev);
            g.Enter();

            // 3-D operands trip the ggml_is_matrix guard (ne[2] == ne[3] == 1).
            var v1 = g.Input(new long[] { 2, 2, 2 }, new float[] { 1, 2, 3, 4, 5, 6, 7, 8 });
            var v2 = g.Input(new long[] { 2, 2, 2 }, new float[] { 1, 2, 3, 4, 5, 6, 7, 8 });
            ExpectFailure("matmul on 3-D tensors", "expected 2D tensors",
                () => Ops.Matmul(v1, v2), ref fails);

            // A rank-1 operand slips past that guard -- a PT [K] vector and a PT [1,K]
            // row are the same ggml shape -- and used to reach
            // GGML_ASSERT(ggml_can_mul_mat), aborting the whole process.
            var r1 = g.Input(new long[] { 4 }, new float[] { 1, 2, 3, 4 });
            var r2 = g.Input(new long[] { 4 }, new float[] { 1, 2, 3, 4 });
            ExpectFailure("matmul on rank-1 tensors", "inner dimension mismatch",
                () => Ops.Matmul(r1, r2), ref fails);

            g.Exit();
        }

        // ---- bmm (4D), pad_ext (causal & circular), pad_reflect_1d, SetMatmulF32Acc ----
        {
            using var g = new Graph(rt, dev);
            g.Enter();
            var a = g.Input(new long[] { 2, 2, 3, 4 }, new float[2 * 2 * 3 * 4] {
                1,2,3,4, 5,6,7,8, 9,10,11,12,  1,0,0,0, 0,1,0,0, 0,0,1,0,
                2,0,0,0, 0,2,0,0, 0,0,2,0,    -1,1,-1,1, 2,-2,2,-2, 0,1,0,1 });
            var b = g.Input(new long[] { 2, 2, 4, 2 }, new float[2 * 2 * 4 * 2] {
                1,0, 0,1, 1,1, 0,0,   1,2, 3,4, 5,6, 7,8,
                1,1, 2,2, 3,3, 4,4,   1,0, 0,1, 1,0, 0,1 });
            var c = Ops.Bmm(a, b).MarkOutput();
            var x1 = g.Input(new long[] { 2, 4 }, new float[] { 1, 2, 3, 4, 5, 6, 7, 8 });
            var pCausal = Ops.PadExt(x1, 2, 0, 0, 0).MarkOutput();
            var pCirc = Ops.PadExt(x1, 1, 2, 0, 0, circular: true).MarkOutput();
            g.Exit();
            g.SetMatmulF32Acc(true);
            g.AllocStatic();
            g.ComputeStatic();

            var cGot = c.ToFloats(g);
            var pCausalGot = pCausal.ToFloats(g);
            var pCircGot = pCirc.ToFloats(g);
            // Row 0 of batch 0, head 0: [1,2,3,4] @ [[1,0],[0,1],[1,1],[0,0]] = [4, 5]
            bool bmmOk = Math.Abs(cGot[0] - 4f) < 1e-4f && Math.Abs(cGot[1] - 5f) < 1e-4f;
            bool padOk = pCausalGot.Length == 12 && pCausalGot[0] == 0f && pCausalGot[1] == 0f && pCausalGot[2] == 1f
                      && pCircGot.Length == 14 && pCircGot[0] == 4f && pCircGot[1] == 1f && pCircGot[5] == 1f && pCircGot[6] == 2f;
            Console.WriteLine($"[{(bmmOk && padOk ? " OK " : "FAIL")}] bmm(4D) + pad_ext(causal/circular) + SetMatmulF32Acc");
            if (!bmmOk || !padOk) fails++;
        }

        {
            using var g = new Graph(rt, dev);
            g.Enter();
            var x1 = g.Input(new long[] { 1, 4 }, new float[] { 10, 20, 30, 40 });
            var pRefl = Ops.PadReflect1d(x1, 2, 1).MarkOutput();
            g.Exit();
            g.Compute();
            var r = pRefl.ToFloats(g);
            bool reflOk = r.Length == 7 && r[0] == 30f && r[1] == 20f && r[2] == 10f && r[6] == 30f;
            Console.WriteLine($"[{(reflOk ? " OK " : "FAIL")}] pad_reflect_1d");
            if (!reflOk) fails++;
        }

        // ---- CausalMaskTable + KvCache (batchSize=2) + SnapshotPrefix/RestorePrefix ----
        {
            using var maskTbl = new CausalMaskTable(dev, 16);
            using var kv = new KvCache(dev, layers: 2, heads: 2, headDim: 4, maxCtx: 8, batchSize: 2);
            using var gw = new Graph(rt, dev);
            gw.Enter();
            var pos = gw.InputI32(new long[] { 2 }, new int[] { 1, 3 });
            var maskRows = maskTbl.Row(pos, 6).MarkOutput();
            var idx = gw.InputI32(new long[] { 3 }, new int[] { 0, 1, 2 });
            var kData = new float[2 * 3 * 4];
            var vData = new float[2 * 3 * 4];
            for (int i = 0; i < kData.Length; i++) { kData[i] = i + 1; vData[i] = -(i + 1); }
            for (int l = 0; l < 2; l++)
            {
                var (kw, vw) = kv.WriteView(l, slot: 0);
                Ops.SetRows(kw, gw.Input(new long[] { 2, 3, 4 }, kData), idx);
                Ops.SetRows(vw, gw.Input(new long[] { 2, 3, 4 }, vData), idx);
            }
            gw.Exit();
            gw.AllocStatic();
            gw.ComputeStatic();

            var maskBytes = maskRows.ToBytes(gw);
            ushort m00 = BitConverter.ToUInt16(maskBytes, 0);
            ushort m02 = BitConverter.ToUInt16(maskBytes, 4);
            bool maskOk = m00 == 0x0000 && m02 == 0xFC00;

            using var snap = kv.SnapshotPrefix(rt, nTokens: 3, slot: 0);
            using var ev = rt.CreateEvent();
            rt.RecordEvent(ev);
            using var s1 = rt.CreateStream();
            s1.WaitEvent(ev);
            kv.RestorePrefix(s1, snap, slot: 1);
            s1.Synchronize();

            using var gr = new Graph(s1, s1.Gpu());
            gr.Enter();
            var (kr0, _) = kv.ReadView(0, 3, slot: 0);
            var (kr1, _) = kv.ReadView(0, 3, slot: 1);
            kr0.MarkOutput();
            kr1.MarkOutput();
            gr.Exit();
            gr.AllocStatic();
            gr.ComputeStatic();

            var b0 = kr0.ToBytes(gr);
            var b1 = kr1.ToBytes(gr);
            bool kvOk = b0.AsSpan().SequenceEqual(b1);
            Console.WriteLine($"[{(maskOk && kvOk ? " OK " : "FAIL")}] CausalMaskTable + KvCache(batch=2) cross-stream snapshot/restore");
            if (!maskOk || !kvOk) fails++;
        }

        ExpectFailure("GgufFile on a missing path", "failed to open",
            () => { using var f = new GgufFile("no-such-model.gguf", dev); }, ref fails);

        Console.WriteLine(fails == 0 ? "\nall passed" : "\nsome FAILED");
        return fails == 0 ? 0 : 1;
    }

    private static void ExpectFailure(string what, string wantSubstring, Action act, ref int fails)
    {
        try
        {
            act();
            Console.WriteLine($"[FAIL] {what}  expected an exception, none thrown");
            fails++;
        }
        catch (InvalidOperationException e) when (e.Message.Contains(wantSubstring))
        {
            Console.WriteLine($"[ OK ] {what}  \"{e.Message}\"");
        }
        catch (Exception e)
        {
            Console.WriteLine($"[FAIL] {what}  {e.GetType().Name}: \"{e.Message}\"");
            Console.WriteLine($"       expected an InvalidOperationException containing \"{wantSubstring}\"");
            fails++;
        }
    }
}
