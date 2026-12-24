using System;
using System.Runtime.InteropServices;

namespace VulkanTorch;

// Raw P/Invoke surface over vulkantorch.dll (the C++ core's C ABI).
internal static class Native
{
    // Extensionless on purpose: .NET then probes vulkantorch.dll / libvulkantorch.so /
    // libvulkantorch.dylib for the platform. CMake only clears the "lib" prefix on
    // Windows, so the Unix builds come out as libvulkantorch.so.
    private const string Dll = "vulkantorch";

    /// <summary>Message from the most recent failed call on this thread; "" if none.
    /// Read it immediately after a call returns a failure sentinel.</summary>
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_last_error();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_runtime_new();
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_runtime_free(IntPtr rt);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_runtime_name(IntPtr rt);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_runtime_gpu(IntPtr rt);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_runtime_cpu(IntPtr rt);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_runtime_queue_index(IntPtr rt);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_runtime_queue_count(IntPtr rt);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_runtime_synchronize(IntPtr rt);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_runtime_create_stream(IntPtr rt, int queueIndex);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_stream_free(IntPtr stream);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_stream_gpu(IntPtr stream);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_stream_cpu(IntPtr stream);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_stream_queue_index(IntPtr stream);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_stream_queue_count(IntPtr stream);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_stream_synchronize(IntPtr stream);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_runtime_create_event(IntPtr rt);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_stream_create_event(IntPtr stream);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_event_free(IntPtr ev);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_event_synchronize(IntPtr ev);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_runtime_record_event(IntPtr rt, IntPtr ev);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_runtime_wait_event(IntPtr rt, IntPtr ev);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_stream_record_event(IntPtr stream, IntPtr ev);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_stream_wait_event(IntPtr stream, IntPtr ev);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_runtime_alloc_pinned(IntPtr rt, UIntPtr bytes);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_stream_alloc_pinned(IntPtr stream, UIntPtr bytes);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_pinned_free(IntPtr pbuf);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_pinned_data(IntPtr pbuf);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern UIntPtr vt_pinned_size(IntPtr pbuf);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_pinned_is_pinned(IntPtr pbuf);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_runtime_copy_tensor(IntPtr rt, IntPtr src, IntPtr dst);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_stream_copy_tensor(IntPtr stream, IntPtr src, IntPtr dst);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_runtime_copy_tensor_bytes(IntPtr rt, IntPtr src, UIntPtr srcOffset, IntPtr dst, UIntPtr dstOffset, UIntPtr nbytes);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_stream_copy_tensor_bytes(IntPtr stream, IntPtr src, UIntPtr srcOffset, IntPtr dst, UIntPtr dstOffset, UIntPtr nbytes);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_gguf_new([MarshalAs(UnmanagedType.LPUTF8Str)] string path, IntPtr device, UIntPtr arena);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_gguf_free(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_gguf_has(IntPtr g, [MarshalAs(UnmanagedType.LPUTF8Str)] string name);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_gguf_count(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_gguf_name(IntPtr g, int i);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_gguf_tensor(IntPtr g, [MarshalAs(UnmanagedType.LPUTF8Str)] string name, out IntPtr tensor);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_gguf_shape(IntPtr g, [MarshalAs(UnmanagedType.LPUTF8Str)] string name, [Out] long[] shape, out int ndim);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_memory_new(IntPtr device, UIntPtr bytes);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_memory_free(IntPtr m);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_memory_tensor(IntPtr m, long[] shape, int ndim, int dtype, IntPtr data, UIntPtr bytes, out IntPtr tensor);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_graph_new(IntPtr rt, IntPtr device);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_graph_new_n(IntPtr rt, IntPtr device, UIntPtr maxNodes);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_graph_new_stream(IntPtr stream, IntPtr device);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_graph_new_stream_n(IntPtr stream, IntPtr device, UIntPtr maxNodes);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_graph_free(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_graph_enter(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_graph_exit(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_input(IntPtr g, long[] shape, int ndim, IntPtr data, UIntPtr bytes, out IntPtr tensor);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_input_i32(IntPtr g, long[] shape, int ndim, IntPtr data, UIntPtr bytes, out IntPtr tensor);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_to_bytes(IntPtr g, IntPtr tensor, IntPtr outBytes, UIntPtr bytes);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_n_nodes(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_graph_set_matmul_f32acc(IntPtr g, int on);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_compute(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_alloc_static(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_compute_static(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_submit_static(IntPtr g);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_set_input(IntPtr g, IntPtr tensor, IntPtr data, UIntPtr bytes);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_upload_input(IntPtr g, IntPtr tensor, IntPtr data, UIntPtr bytes);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_graph_read_async(IntPtr g, IntPtr tensor, IntPtr outBytes, UIntPtr bytes);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_tensor_dim(IntPtr t);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern long vt_tensor_numel(IntPtr t);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_tensor_shape(IntPtr t, [Out] long[] outShape);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern void vt_tensor_mark_output(IntPtr t);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_tensor_backend_name(IntPtr t);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_tensor_type(IntPtr t);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern UIntPtr vt_tensor_nbytes(IntPtr t);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_tensor_data_ptr(IntPtr t);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern int vt_tensor_to_bytes(IntPtr t, IntPtr outBytes, UIntPtr bytes);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_matmul(IntPtr a, IntPtr b);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_bmm(IntPtr a, IntPtr b);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_mul_mat(IntPtr a, IntPtr b);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_add(IntPtr a, IntPtr b);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_sub(IntPtr a, IntPtr b);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_mul(IntPtr a, IntPtr b);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_div(IntPtr a, IntPtr b);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_scale(IntPtr a, float s);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_scale_bias(IntPtr a, float s, float b);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_transpose(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_contiguous(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_reshape(IntPtr a, long[] shape, int ndim);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_repeat(IntPtr a, long[] shape, int ndim);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_gelu(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_gelu_erf(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_conv2d_dw(IntPtr a, IntPtr b, int s0, int s1, int p0, int p1, int d0, int d1);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_conv_transpose_2d(IntPtr a, IntPtr b, int stride);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_pool_2d(IntPtr a, int op, int k0, int k1, int s0, int s1, float p0, float p1);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_upsample(IntPtr a, int scaleFactor, int mode);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_pad(IntPtr a, int p0, int p1, int p2, int p3);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_pad_ext(IntPtr a, int lp0, int rp0, int lp1, int rp1, int lp2, int rp2, int lp3, int rp3, int circular);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_pad_reflect_1d(IntPtr a, int p0, int p1);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_clamp(IntPtr a, float minV, float maxV);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_relu(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_sigmoid(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_exp(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_elu(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_silu(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_tanh(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_soft_max(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_softplus(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_sin(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_cos(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_sqrt(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_sqr(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_group_norm(IntPtr a, int nGroups, float eps);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_diag_mask_inf(IntPtr a, int nPast);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_linear(IntPtr x, IntPtr w);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_rms_norm(IntPtr a, float eps);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_layer_norm(IntPtr a, float eps);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_concat(IntPtr a, IntPtr b, long dim);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_argmax(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_get_rows(IntPtr a, IntPtr ids);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_sum_rows(IntPtr a);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_cast(IntPtr a, int type);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_cpy(IntPtr a, IntPtr dst);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_set_rows(IntPtr dst, IntPtr src, IntPtr idx);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_view_1d(IntPtr a, long ne0, UIntPtr offset);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_view_2d(IntPtr a, long ne0, long ne1, UIntPtr nb1, UIntPtr offset);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_view_3d(IntPtr a, long ne0, long ne1, long ne2, UIntPtr nb1, UIntPtr nb2, UIntPtr offset);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_view_4d(IntPtr a, long ne0, long ne1, long ne2, long ne3, UIntPtr nb1, UIntPtr nb2, UIntPtr nb3, UIntPtr offset);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_permute_pt(IntPtr a, int p0, int p1, int p2, int p3);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_rope(IntPtr a, IntPtr pos, int nDims, int mode, int nCtxOrig, float freqBase, float freqScale, float extFactor, float attnFactor, float betaFast, float betaSlow);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_flash_attn(IntPtr q, IntPtr k, IntPtr v, IntPtr mask, float scale, float maxBias, float logitSoftcap);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_conv1d(IntPtr x, IntPtr w, int stride, int pad, int dilation);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_conv1d_groups(IntPtr x, IntPtr w, int stride, int pad, int dilation, int groups);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_conv1d_dw(IntPtr x, IntPtr w, int stride, int pad, int dilation);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_conv2d(IntPtr a, IntPtr b, int s0, int s1, int p0, int p1, int d0, int d1);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_conv_transpose_1d(IntPtr x, IntPtr wPerm, int stride, int oc);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_snake_1d(IntPtr x, IntPtr alpha);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_im2col_rafa(IntPtr x, int k, int s0, int p0, int d0);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_col2im_1d(IntPtr col, int s0, int oc, int p0);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_gated_delta_net(IntPtr q, IntPtr k, IntPtr v, IntPtr g, IntPtr beta, IntPtr state);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_l2_norm(IntPtr a, float eps);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_swiglu_split(IntPtr a, IntPtr b);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_rms_norm_gated(IntPtr x, IntPtr weight, IntPtr z, float eps);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_mul_mat_id(IntPtr weights, IntPtr b, IntPtr ids);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_add_id(IntPtr a, IntPtr b, IntPtr ids);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_argsort(IntPtr a, int order);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_argsort_top_k(IntPtr a, int k);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_top_k(IntPtr a, int k);
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr vt_moe_group_topk(IntPtr scores, int topK, int nGroup, int topkGroup, int groupTopkN);
}
