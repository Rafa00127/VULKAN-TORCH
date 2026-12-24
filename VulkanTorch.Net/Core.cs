using System;
using System.Runtime.InteropServices;

namespace VulkanTorch;

/// <summary>
/// Turns a failed native call into an ordinary managed exception. The C++ side
/// catches its own exceptions at the ABI boundary (letting one cross into the CLR
/// kills the process with no output at all) and reports them as a failure sentinel
/// -- a null handle or a non-zero int -- plus a message in a thread-local slot.
/// Read the message immediately after the failing call.
/// </summary>
internal static class VtError
{
    // The native messages are already self-describing ("Graph: ...", "GgufFile: ...",
    // "matmul: ..."), and the managed stack trace names the call site, so `what` is
    // only a fallback for a failure that reported no message.
    internal static Exception New(string what)
    {
        var msg = Marshal.PtrToStringUTF8(Native.vt_last_error());
        return new InvalidOperationException(string.IsNullOrEmpty(msg) ? $"{what}: failed" : msg);
    }

    internal static IntPtr Ptr(IntPtr h, string what)
    {
        if (h == IntPtr.Zero) throw New(what);
        return h;
    }

    internal static void Ok(int rc, string what)
    {
        if (rc != 0) throw New(what);
    }
}

public sealed class Device
{
    internal IntPtr Handle { get; }
    public Device(IntPtr handle) => Handle = handle;
}

/// <summary>
/// A GPU synchronization event (timeline semaphore across streams on Vulkan,
/// lightweight VkEvent within the same queue). Reusable across iterations.
/// </summary>
public sealed class GpuEvent : IDisposable
{
    internal IntPtr H { get; private set; }
    internal GpuEvent(IntPtr handle) => H = handle;

    public void Synchronize() => VtError.Ok(Native.vt_event_synchronize(H), "GpuEvent.Synchronize");

    public void Dispose()
    {
        if (H != IntPtr.Zero) { Native.vt_event_free(H); H = IntPtr.Zero; }
    }
}

/// <summary>
/// Host-visible pinned buffer registered with the GPU backend for zero-copy async DMA.
/// </summary>
public sealed unsafe class PinnedBuffer : IDisposable
{
    private IntPtr _h;
    internal PinnedBuffer(IntPtr handle) => _h = handle;

    public IntPtr Data => Native.vt_pinned_data(_h);
    public long Size => (long)Native.vt_pinned_size(_h);
    public bool IsPinned => Native.vt_pinned_is_pinned(_h) != 0;

    public Span<byte> AsBytes() => new Span<byte>((void*)Data, checked((int)Size));
    public Span<float> AsFloats() => new Span<float>((void*)Data, checked((int)(Size / sizeof(float))));
    public Span<int> AsInts() => new Span<int>((void*)Data, checked((int)(Size / sizeof(int))));

    public void Dispose()
    {
        if (_h != IntPtr.Zero) { Native.vt_pinned_free(_h); _h = IntPtr.Zero; }
    }
}

/// <summary>
/// Common execution context implemented by both <see cref="Runtime"/> and <see cref="ComputeStream"/>.
/// Model runners take this interface so the same code can run on the root runtime or on any forked
/// stream sharing read-only GPU weights.
/// </summary>
public interface IExecutionContext
{
    string Name { get; }
    Device Gpu();
    Device Cpu();
    int QueueIndex { get; }
    int QueueCount { get; }
    void Synchronize();
    GpuEvent CreateEvent();
    PinnedBuffer AllocPinned(ulong bytes);
    void RecordEvent(GpuEvent ev);
    void WaitEvent(GpuEvent ev);
    void CopyTensor(Tensor src, Tensor dst);
    void CopyTensorBytes(Tensor src, ulong srcOffset, Tensor dst, ulong dstOffset, ulong nbytes);
}

/// <summary>
/// An independent GPU execution stream spawned from a <see cref="Runtime"/>. Owns its own
/// backend context (bound to a hardware compute queue) and scheduler while sharing read-only
/// device weights with zero VRAM duplication. Do not share one stream concurrently across threads.
/// </summary>
public sealed class ComputeStream : IExecutionContext, IDisposable
{
    internal IntPtr H { get; private set; }
    public string Name { get; }

    internal ComputeStream(IntPtr handle, string name)
    {
        H = handle;
        Name = name;
    }

    public Device Gpu() => new Device(VtError.Ptr(Native.vt_stream_gpu(H), "ComputeStream.Gpu"));
    public Device Cpu() => new Device(VtError.Ptr(Native.vt_stream_cpu(H), "ComputeStream.Cpu"));
    public int QueueIndex => Native.vt_stream_queue_index(H);
    public int QueueCount => Native.vt_stream_queue_count(H);
    public void Synchronize() => Native.vt_stream_synchronize(H);
    public GpuEvent CreateEvent() => new GpuEvent(VtError.Ptr(Native.vt_stream_create_event(H), "ComputeStream.CreateEvent"));
    public PinnedBuffer AllocPinned(ulong bytes) => new PinnedBuffer(VtError.Ptr(Native.vt_stream_alloc_pinned(H, (UIntPtr)bytes), "ComputeStream.AllocPinned"));
    public void RecordEvent(GpuEvent ev) => VtError.Ok(Native.vt_stream_record_event(H, ev.H), "ComputeStream.RecordEvent");
    public void WaitEvent(GpuEvent ev) => VtError.Ok(Native.vt_stream_wait_event(H, ev.H), "ComputeStream.WaitEvent");
    public void CopyTensor(Tensor src, Tensor dst) => VtError.Ok(Native.vt_stream_copy_tensor(H, src.Handle, dst.Handle), "ComputeStream.CopyTensor");
    public void CopyTensorBytes(Tensor src, ulong srcOffset, Tensor dst, ulong dstOffset, ulong nbytes)
        => VtError.Ok(Native.vt_stream_copy_tensor_bytes(H, src.Handle, (UIntPtr)srcOffset, dst.Handle, (UIntPtr)dstOffset, (UIntPtr)nbytes), "ComputeStream.CopyTensorBytes");

    public void Dispose()
    {
        if (H != IntPtr.Zero) { Native.vt_stream_free(H); H = IntPtr.Zero; }
    }
}

public sealed class Runtime : IExecutionContext, IDisposable
{
    internal IntPtr H { get; private set; }

    public Runtime() => H = VtError.Ptr(Native.vt_runtime_new(), "Runtime");
    public string Name => Marshal.PtrToStringAnsi(Native.vt_runtime_name(H)) ?? "";
    public Device Gpu() => new Device(VtError.Ptr(Native.vt_runtime_gpu(H), "Runtime.Gpu"));
    public Device Cpu() => new Device(VtError.Ptr(Native.vt_runtime_cpu(H), "Runtime.Cpu"));
    public int QueueIndex => Native.vt_runtime_queue_index(H);
    public int QueueCount => Native.vt_runtime_queue_count(H);
    public void Synchronize() => Native.vt_runtime_synchronize(H);
    public GpuEvent CreateEvent() => new GpuEvent(VtError.Ptr(Native.vt_runtime_create_event(H), "Runtime.CreateEvent"));
    public PinnedBuffer AllocPinned(ulong bytes) => new PinnedBuffer(VtError.Ptr(Native.vt_runtime_alloc_pinned(H, (UIntPtr)bytes), "Runtime.AllocPinned"));
    public void RecordEvent(GpuEvent ev) => VtError.Ok(Native.vt_runtime_record_event(H, ev.H), "Runtime.RecordEvent");
    public void WaitEvent(GpuEvent ev) => VtError.Ok(Native.vt_runtime_wait_event(H, ev.H), "Runtime.WaitEvent");
    public void CopyTensor(Tensor src, Tensor dst) => VtError.Ok(Native.vt_runtime_copy_tensor(H, src.Handle, dst.Handle), "Runtime.CopyTensor");
    public void CopyTensorBytes(Tensor src, ulong srcOffset, Tensor dst, ulong dstOffset, ulong nbytes)
        => VtError.Ok(Native.vt_runtime_copy_tensor_bytes(H, src.Handle, (UIntPtr)srcOffset, dst.Handle, (UIntPtr)dstOffset, (UIntPtr)nbytes), "Runtime.CopyTensorBytes");

    /// <summary>Spawn an independent execution stream on the same physical GPU.
    /// <paramref name="queueIndex"/> &lt; 0 round-robins across hardware compute queues.</summary>
    public ComputeStream CreateStream(int queueIndex = -1)
        => new ComputeStream(VtError.Ptr(Native.vt_runtime_create_stream(H, queueIndex), "Runtime.CreateStream"), Name);

    public void Dispose()
    {
        if (H != IntPtr.Zero) { Native.vt_runtime_free(H); H = IntPtr.Zero; }
    }
}

public sealed class GgufFile : IDisposable
{
    private IntPtr _h;
    internal IntPtr H => _h;

    public GgufFile(string path, Device device, ulong arenaBytes = 512UL << 20)
        => _h = VtError.Ptr(Native.vt_gguf_new(path, device.Handle, (UIntPtr)arenaBytes), "GgufFile");

    public bool Has(string name) => Native.vt_gguf_has(_h, name) != 0;

    public string[] Names()
    {
        int n = Native.vt_gguf_count(_h);
        var a = new string[n];
        for (int i = 0; i < n; i++)
            a[i] = Marshal.PtrToStringUTF8(Native.vt_gguf_name(_h, i)) ?? "";
        return a;
    }

    public Tensor Tensor(string name)
    {
        if (Native.vt_gguf_tensor(_h, name, out var t) != 0)
            throw new InvalidOperationException($"GgufFile: no tensor '{name}'");
        return new Tensor(t);
    }

    public long[] Shape(string name)
    {
        var s = new long[4];
        int nd = Native.vt_gguf_shape(_h, name, s, out _);
        if (nd < 0) throw new InvalidOperationException($"GgufFile: no tensor '{name}'");
        return s[..nd];
    }

    public void Dispose()
    {
        if (_h != IntPtr.Zero) { Native.vt_gguf_free(_h); _h = IntPtr.Zero; }
    }
}

public sealed class Memory : IDisposable
{
    private IntPtr _h;
    public Memory(Device device, ulong bytes)
        => _h = VtError.Ptr(Native.vt_memory_new(device.Handle, (UIntPtr)bytes), "Memory");

    public Tensor Tensor(long[] shape, int dtype = 0, byte[]? data = null)
    {
        IntPtr dataPtr = IntPtr.Zero;
        GCHandle pin = default;
        try
        {
            if (data != null) { pin = GCHandle.Alloc(data, GCHandleType.Pinned); dataPtr = pin.AddrOfPinnedObject(); }
            if (Native.vt_memory_tensor(_h, shape, shape.Length, dtype, dataPtr, (UIntPtr)(data?.Length ?? 0), out var t) != 0)
                throw new InvalidOperationException("Memory.Tensor failed");
            return new Tensor(t);
        }
        finally { if (data != null) pin.Free(); }
    }

    public void Dispose()
    {
        if (_h != IntPtr.Zero) { Native.vt_memory_free(_h); _h = IntPtr.Zero; }
    }
}

public sealed class Graph : IDisposable
{
    internal IntPtr Handle { get; private set; }

    /// <summary>Graph with an explicit node capacity. The default (16384) is enough for small
    /// models but NOT for wide vocoders — exceeding it silently corrupts memory.</summary>
    public Graph(Runtime rt, Device device, ulong maxNodes)
        => Handle = VtError.Ptr(Native.vt_graph_new_n(rt.H, device.Handle, (UIntPtr)maxNodes), "Graph");

    public Graph(Runtime rt, Device device)
        => Handle = VtError.Ptr(Native.vt_graph_new(rt.H, device.Handle), "Graph");

    public Graph(ComputeStream stream, Device device, ulong maxNodes)
        => Handle = VtError.Ptr(Native.vt_graph_new_stream_n(stream.H, device.Handle, (UIntPtr)maxNodes), "Graph");

    public Graph(ComputeStream stream, Device device)
        => Handle = VtError.Ptr(Native.vt_graph_new_stream(stream.H, device.Handle), "Graph");

    public Graph(IExecutionContext exec, Device device, ulong maxNodes)
        => Handle = exec switch
        {
            ComputeStream s => VtError.Ptr(Native.vt_graph_new_stream_n(s.H, device.Handle, (UIntPtr)maxNodes), "Graph"),
            Runtime r => VtError.Ptr(Native.vt_graph_new_n(r.H, device.Handle, (UIntPtr)maxNodes), "Graph"),
            _ => throw new ArgumentException($"Unsupported execution context: {exec?.GetType().Name}", nameof(exec)),
        };

    public Graph(IExecutionContext exec, Device device)
        => Handle = exec switch
        {
            ComputeStream s => VtError.Ptr(Native.vt_graph_new_stream(s.H, device.Handle), "Graph"),
            Runtime r => VtError.Ptr(Native.vt_graph_new(r.H, device.Handle), "Graph"),
            _ => throw new ArgumentException($"Unsupported execution context: {exec?.GetType().Name}", nameof(exec)),
        };

    /// <summary>Number of nodes in the captured graph (introspection).</summary>
    public int NodeCount => Native.vt_graph_n_nodes(Handle);

    /// <summary>Force F32 accumulation on MUL_MAT / FLASH_ATTN_EXT nodes (coopmat f32acc). Call before Compute()/AllocStatic().</summary>
    public void SetMatmulF32Acc(bool on) => Native.vt_graph_set_matmul_f32acc(Handle, on ? 1 : 0);

    public void Enter() => Native.vt_graph_enter(Handle);
    public void Exit() => Native.vt_graph_exit(Handle);

    public unsafe Tensor Input(long[] shape, ReadOnlySpan<byte> data)
    {
        fixed (byte* p = data)
        {
            VtError.Ok(Native.vt_graph_input(Handle, shape, shape.Length, (IntPtr)p,
                    (UIntPtr)data.Length, out var t), "Graph.Input");
            return new Tensor(t);
        }
    }

    public Tensor Input(long[] shape, byte[] data) => Input(shape, data.AsSpan());

    public unsafe Tensor Input(long[] shape, ReadOnlySpan<float> data)
    {
        fixed (float* p = data)
        {
            VtError.Ok(Native.vt_graph_input(Handle, shape, shape.Length, (IntPtr)p,
                    (UIntPtr)(data.Length * sizeof(float)), out var t), "Graph.Input");
            return new Tensor(t);
        }
    }

    public Tensor Input(long[] shape, float[] data) => Input(shape, data.AsSpan());

    public unsafe Tensor InputI32(long[] shape, ReadOnlySpan<int> data)
    {
        fixed (int* p = data)
        {
            VtError.Ok(Native.vt_graph_input_i32(Handle, shape, shape.Length, (IntPtr)p,
                    (UIntPtr)(data.Length * sizeof(int)), out var t), "Graph.InputI32");
            return new Tensor(t);
        }
    }

    public Tensor InputI32(long[] shape, int[] data) => InputI32(shape, data.AsSpan());

    /// <summary>
    /// One-shot compute of the captured graph. NOT for replay: re-running the
    /// scheduler's reset+alloc changes the result on many graphs (the output then
    /// depends on the allocation pass, not on the inputs). For replay use
    /// <see cref="AllocStatic"/> + <see cref="ComputeStatic"/>.
    /// <para>
    /// If this throws, abandon the graph: a failure part-way through leaves the
    /// scheduler's allocation state inconsistent, so do not catch and replay.
    /// (Catching a failed <i>op</i> is fine -- ops bail before touching the graph.)
    /// </para>
    /// </summary>
    public void Compute() => VtError.Ok(Native.vt_graph_compute(Handle), "Graph.Compute");

    /// <summary>
    /// Static replay path: allocate the graph ONCE with a graph allocator, then only
    /// re-upload inputs + compute. Cheaper than <see cref="Compute"/> (no reset/alloc
    /// per replay) and required for correctness: re-allocating on every replay makes
    /// the result depend on the allocation pass rather than on the inputs.
    /// Call after the graph is fully captured; then use <see cref="ComputeStatic"/>.
    /// </summary>
    public void AllocStatic() => VtError.Ok(Native.vt_graph_alloc_static(Handle), "Graph.AllocStatic");

    /// <summary>Replay a statically-allocated graph (see <see cref="AllocStatic"/>).</summary>
    public void ComputeStatic() => VtError.Ok(Native.vt_graph_compute_static(Handle), "Graph.ComputeStatic");

    /// <summary>Asynchronously enqueue a statically-allocated graph without blocking for GPU completion.</summary>
    public void SubmitStatic() => VtError.Ok(Native.vt_graph_submit_static(Handle), "Graph.SubmitStatic");

    /// <summary>Update the host data of an already-created input tensor (zero intermediate byte[] copy).</summary>
    public unsafe void SetInput(Tensor tensor, ReadOnlySpan<byte> data)
    {
        fixed (byte* p = data)
            VtError.Ok(Native.vt_graph_set_input(Handle, tensor.Handle, (IntPtr)p, (UIntPtr)data.Length), "Graph.SetInput");
    }

    public void SetInput(Tensor tensor, byte[] data) => SetInput(tensor, data.AsSpan());

    public unsafe void SetInput(Tensor tensor, ReadOnlySpan<float> data)
    {
        fixed (float* p = data)
            VtError.Ok(Native.vt_graph_set_input(Handle, tensor.Handle, (IntPtr)p, (UIntPtr)(data.Length * sizeof(float))), "Graph.SetInput");
    }

    public void SetInput(Tensor tensor, float[] data) => SetInput(tensor, data.AsSpan());

    /// <summary>Update the host data of an already-created I32 input tensor (for replay).</summary>
    public unsafe void SetInput(Tensor tensor, ReadOnlySpan<int> data)
    {
        fixed (int* p = data)
            VtError.Ok(Native.vt_graph_set_input(Handle, tensor.Handle, (IntPtr)p, (UIntPtr)(data.Length * sizeof(int))), "Graph.SetInput");
    }

    public void SetInput(Tensor tensor, int[] data) => SetInput(tensor, data.AsSpan());

    /// <summary>Directly upload data into an allocated input tensor (zero-copy DMA when backed by <see cref="PinnedBuffer"/>).</summary>
    public unsafe void UploadInput(Tensor tensor, ReadOnlySpan<byte> data)
    {
        fixed (byte* p = data)
            VtError.Ok(Native.vt_graph_upload_input(Handle, tensor.Handle, (IntPtr)p, (UIntPtr)data.Length), "Graph.UploadInput");
    }

    public unsafe void UploadInput(Tensor tensor, ReadOnlySpan<float> data)
    {
        fixed (float* p = data)
            VtError.Ok(Native.vt_graph_upload_input(Handle, tensor.Handle, (IntPtr)p, (UIntPtr)(data.Length * sizeof(float))), "Graph.UploadInput");
    }

    public unsafe void UploadInput(Tensor tensor, ReadOnlySpan<int> data)
    {
        fixed (int* p = data)
            VtError.Ok(Native.vt_graph_upload_input(Handle, tensor.Handle, (IntPtr)p, (UIntPtr)(data.Length * sizeof(int))), "Graph.UploadInput");
    }

    public void Dispose()
    {
        if (Handle != IntPtr.Zero) { Native.vt_graph_free(Handle); Handle = IntPtr.Zero; }
    }
}
