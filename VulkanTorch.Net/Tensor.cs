using System;
using System.Runtime.InteropServices;

namespace VulkanTorch;

/// <summary>A handle to a ggml tensor node (owned by a Graph or Memory/GgufFile).</summary>
public sealed class Tensor
{
    public IntPtr Handle { get; }

    /// <summary>
    /// Rejects a null handle, which is how every op in <see cref="Ops"/> reports a
    /// failure (they all end in <c>new(Native.vt_xxx(...))</c>). This one check is
    /// what turns a native failure into a catchable exception instead of a process
    /// that dies with no output.
    /// </summary>
    public Tensor(IntPtr handle) => Handle = VtError.Ptr(handle, "op");

    /// <summary>PyTorch-order shape.</summary>
    public long[] Shape
    {
        get
        {
            int nd = Native.vt_tensor_dim(Handle);
            var s = new long[nd];
            Native.vt_tensor_shape(Handle, s);
            return s;
        }
    }

    public long Numel => Native.vt_tensor_numel(Handle);

    /// <summary>Mark as a graph output so its buffer is not reused (call before reading).</summary>
    public Tensor MarkOutput()
    {
        Native.vt_tensor_mark_output(Handle);
        return this;
    }

    public string BackendName => Marshal.PtrToStringAnsi(Native.vt_tensor_backend_name(Handle)) ?? "";

    /// <summary>ggml_type (0 = F32, 1 = F16, ...).</summary>
    public int Type => Native.vt_tensor_type(Handle);

    public long NBytes => (long)Native.vt_tensor_nbytes(Handle);

    /// <summary>Device address of this tensor's buffer (0 if unallocated). For introspection.</summary>
    public IntPtr DataPtr => Native.vt_tensor_data_ptr(Handle);

    /// <summary>
    /// Raw device readback into a byte[]. Works for weights too (no graph needed),
    /// for any dtype. Use this to compute derived weights (e.g. the PCE conv fusion).
    /// </summary>
    public byte[] ReadBytes(int bytes = 0)
    {
        long n = bytes > 0 ? bytes : NBytes;
        var buf = new byte[n];
        var pin = GCHandle.Alloc(buf, GCHandleType.Pinned);
        try { VtError.Ok(Native.vt_tensor_to_bytes(Handle, pin.AddrOfPinnedObject(), (UIntPtr)n), "Tensor.ReadBytes"); }
        finally { pin.Free(); }
        return buf;
    }

    public float[] ReadFloats(int bytes = 0)
    {
        var b = ReadBytes(bytes);
        var f = new float[b.Length / 4];
        Buffer.BlockCopy(b, 0, f, 0, b.Length);
        return f;
    }

    public override string ToString() => $"Tensor(shape=[{string.Join(", ", Shape)}])";
}

public static unsafe class TensorExtensions
{
    /// <summary>Materialize an F32 tensor directly into a float[] (zero intermediate byte[] copy).</summary>
    public static float[] ToFloats(this Tensor t, Graph g)
    {
        var f = new float[t.Numel];
        ReadInto(t, g, f.AsSpan());
        return f;
    }

    public static int[] ToInts(this Tensor t, Graph g)
    {
        var v = new int[t.Numel];
        ReadInto(t, g, v.AsSpan());
        return v;
    }

    public static byte[] ToBytes(this Tensor t, Graph g)
    {
        var buf = new byte[t.NBytes];
        ReadInto(t, g, buf.AsSpan());
        return buf;
    }

    public static void ReadInto(this Tensor t, Graph g, Span<byte> dst)
    {
        fixed (byte* p = dst)
            VtError.Ok(Native.vt_graph_to_bytes(g.Handle, t.Handle, (IntPtr)p, (UIntPtr)dst.Length), "Tensor.ReadInto");
    }

    public static void ReadInto(this Tensor t, Graph g, Span<float> dst)
    {
        fixed (float* p = dst)
            VtError.Ok(Native.vt_graph_to_bytes(g.Handle, t.Handle, (IntPtr)p, (UIntPtr)(dst.Length * sizeof(float))), "Tensor.ReadInto");
    }

    public static void ReadInto(this Tensor t, Graph g, Span<int> dst)
    {
        fixed (int* p = dst)
            VtError.Ok(Native.vt_graph_to_bytes(g.Handle, t.Handle, (IntPtr)p, (UIntPtr)(dst.Length * sizeof(int))), "Tensor.ReadInto");
    }

    public static void ReadAsync(this Tensor t, Graph g, Span<byte> dst)
    {
        fixed (byte* p = dst)
            VtError.Ok(Native.vt_graph_read_async(g.Handle, t.Handle, (IntPtr)p, (UIntPtr)dst.Length), "Tensor.ReadAsync");
    }

    public static void ReadAsync(this Tensor t, Graph g, Span<float> dst)
    {
        fixed (float* p = dst)
            VtError.Ok(Native.vt_graph_read_async(g.Handle, t.Handle, (IntPtr)p, (UIntPtr)(dst.Length * sizeof(float))), "Tensor.ReadAsync");
    }

    public static void ReadAsync(this Tensor t, Graph g, Span<int> dst)
    {
        fixed (int* p = dst)
            VtError.Ok(Native.vt_graph_read_async(g.Handle, t.Handle, (IntPtr)p, (UIntPtr)(dst.Length * sizeof(int))), "Tensor.ReadAsync");
    }
}
