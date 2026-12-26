#include "ops.h"

#include "graph.h"

#include <stdexcept>

namespace vt {

static Graph& cur() {
    Graph* g = Graph::current();
    if (g == nullptr) {
        throw std::runtime_error("vulkantorch op called outside a Graph::Scope");
    }
    return *g;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    // ggml_n_dims collapses trailing PT dims of size 1, so a PT [1, K] operand reports
    // rank 1. Check the actual ggml shape instead: a matrix is ne[2] == ne[3] == 1.
    if (!ggml_is_matrix(a.raw()) || !ggml_is_matrix(b.raw()))
        throw std::runtime_error("matmul: expected 2D tensors");
    // The other precondition of ggml_mul_mat(b^T, a) is b^T->ne[0] == a->ne[0], i.e.
    // b->ne[1] == a->ne[0]. ggml_is_matrix cannot catch a violation of it: a PT [K]
    // vector and a PT [1, K] row are the same ggml shape. Unchecked, a bad shape
    // reaches GGML_ASSERT(ggml_can_mul_mat) and aborts the process instead of raising.
    if (b.raw()->ne[1] != a.raw()->ne[0])
        throw std::runtime_error("matmul: inner dimension mismatch (PT [M,K] @ PT [K,N])");
    // The transpose below is what makes this unusable with quantized data: a block-quantized
    // tensor has no row-major layout to transpose. The Vulkan backend refuses the cont, the
    // scheduler hands it to the CPU, and the CPU's strided dup segfaults -- so catch it here,
    // where it can raise a message at the call site instead of killing the process.
    if (ggml_is_quantized(b.raw()->type))
        throw std::runtime_error("matmul: quantized second operand cannot be transposed; "
                                 "store the weight as PT [out,in] and use linear()");
    if (ggml_is_quantized(a.raw()->type))
        throw std::runtime_error("matmul: quantized first operand (ggml_mul_mat takes a "
                                 "quantized weight only as src0)");
    Graph& g = cur();
    ggml_context* ctx = g.ctx();
    // C = A @ B. With the ne-reversed layout: b^T is K-contiguous, and
    // ggml_mul_mat(b^T, a) yields a node laid out as PyTorch [M, N].
    ggml_tensor* bt = ggml_cont(ctx, ggml_transpose(ctx, b.raw()));
    ggml_tensor* c = ggml_mul_mat(ctx, bt, a.raw());
    g.add(c);
    return Tensor(c, &g);
}

Tensor bmm(const Tensor& a, const Tensor& b) {
    if (b.raw()->ne[1] != a.raw()->ne[0]) {
        throw std::runtime_error("bmm: inner dimension mismatch (PT [...,M,K] @ PT [...,K,N])");
    }
    if (ggml_is_quantized(b.raw()->type) || ggml_is_quantized(a.raw()->type)) {
        throw std::runtime_error("bmm: quantized operands are not supported; use linear() for weights");
    }
    Graph& g = cur();
    ggml_context* ctx = g.ctx();
    ggml_tensor* bt = ggml_cont(ctx, ggml_transpose(ctx, b.raw()));
    ggml_tensor* c = ggml_mul_mat(ctx, bt, a.raw());
    g.add(c);
    return Tensor(c, &g);
}

Tensor mul_mat(const Tensor& a, const Tensor& b) {
    Graph& g = cur();
    ggml_tensor* r = ggml_mul_mat(g.ctx(), a.raw(), b.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor add(const Tensor& a, const Tensor& b) {
    Graph& g = cur();
    ggml_tensor* r = ggml_add(g.ctx(), a.raw(), b.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor sub(const Tensor& a, const Tensor& b) {
    Graph& g = cur();
    ggml_tensor* r = ggml_sub(g.ctx(), a.raw(), b.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor mul(const Tensor& a, const Tensor& b) {
    Graph& g = cur();
    ggml_tensor* r = ggml_mul(g.ctx(), a.raw(), b.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor div(const Tensor& a, const Tensor& b) {
    Graph& g = cur();
    ggml_tensor* r = ggml_div(g.ctx(), a.raw(), b.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor scale(const Tensor& a, float s) {
    Graph& g = cur();
    ggml_tensor* r = ggml_scale(g.ctx(), a.raw(), s);
    g.add(r);
    return Tensor(r, &g);
}

Tensor scale_bias(const Tensor& a, float s, float b) {
    Graph& g = cur();
    ggml_tensor* r = ggml_scale_bias(g.ctx(), a.raw(), s, b);
    g.add(r);
    return Tensor(r, &g);
}

Tensor transpose(const Tensor& a) {
    // ggml_transpose swaps ne0/ne1, i.e. PyTorch transpose(-2, -1) for any rank.
    Graph& g = cur();
    ggml_tensor* r = ggml_transpose(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor contiguous(const Tensor& a) {
    if (ggml_is_contiguous(a.raw())) return a;
    Graph& g = cur();
    ggml_tensor* r = ggml_cont(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor reshape(const Tensor& a, const std::vector<int64_t>& shape) {
    Graph& g = cur();
    ggml_context* ctx = g.ctx();
    std::vector<int64_t> ne(shape.rbegin(), shape.rend());
    ggml_tensor* r = nullptr;
    switch (static_cast<int>(ne.size())) {
        case 1: r = ggml_reshape_1d(ctx, a.raw(), ne[0]); break;
        case 2: r = ggml_reshape_2d(ctx, a.raw(), ne[0], ne[1]); break;
        case 3: r = ggml_reshape_3d(ctx, a.raw(), ne[0], ne[1], ne[2]); break;
        case 4: r = ggml_reshape_4d(ctx, a.raw(), ne[0], ne[1], ne[2], ne[3]); break;
        default: throw std::runtime_error("reshape: only 1..4 dims supported");
    }
    g.add(r);
    return Tensor(r, &g);
}

Tensor repeat(const Tensor& a, const std::vector<int64_t>& shape) {
    Graph& g = cur();
    ggml_context* ctx = g.ctx();
    ggml_tensor* shape_t = new_tensor_pt(ctx, a.raw()->type, shape);
    ggml_tensor* r = ggml_repeat(ctx, a.raw(), shape_t);
    g.add(r);
    return Tensor(r, &g);
}

Tensor gelu(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_gelu(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor gelu_erf(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_gelu_erf(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor relu(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_relu(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}
Tensor sigmoid(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_sigmoid(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}
Tensor exp(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_exp(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}
Tensor elu(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_elu(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor silu(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_silu(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor tanh(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_tanh(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor soft_max(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_soft_max(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor softplus(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_softplus(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor sin(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_sin(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor cos(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_cos(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor sqrt(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_sqrt(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor sqr(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_sqr(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor group_norm(const Tensor& a, int n_groups, float eps) {
    Graph& g = cur();
    ggml_tensor* r = ggml_group_norm(g.ctx(), a.raw(), n_groups, eps);
    g.add(r);
    return Tensor(r, &g);
}

Tensor diag_mask_inf(const Tensor& a, int n_past) {
    Graph& g = cur();
    ggml_tensor* r = ggml_diag_mask_inf(g.ctx(), a.raw(), n_past);
    g.add(r);
    return Tensor(r, &g);
}

Tensor linear(const Tensor& x, const Tensor& w) {
    Graph& g = cur();
    ggml_tensor* r = ggml_mul_mat(g.ctx(), w.raw(), x.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor rms_norm(const Tensor& a, float eps) {
    Graph& g = cur();
    ggml_tensor* r = ggml_rms_norm(g.ctx(), a.raw(), eps);
    g.add(r);
    return Tensor(r, &g);
}

Tensor layer_norm(const Tensor& a, float eps) {
    Graph& g = cur();
    ggml_tensor* r = ggml_norm(g.ctx(), a.raw(), eps);
    g.add(r);
    return Tensor(r, &g);
}

Tensor concat(const Tensor& a, const Tensor& b, int64_t pt_dim) {
    Graph& g = cur();
    // Use the larger rank: ggml_n_dims collapses trailing PT dims of size 1, so a
    // [1, D] operand reports rank 1 and would otherwise pick the wrong ggml axis.
    const int rank = a.dim() > b.dim() ? a.dim() : b.dim();
    const int dim_ne = rank - 1 - static_cast<int>(pt_dim);
    ggml_tensor* r = ggml_concat(g.ctx(), a.raw(), b.raw(), dim_ne);
    g.add(r);
    return Tensor(r, &g);
}

Tensor argmax(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_argmax(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor get_rows(const Tensor& a, const Tensor& ids) {
    Graph& g = cur();
    ggml_tensor* r = ggml_get_rows(g.ctx(), a.raw(), ids.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor sum_rows(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_sum_rows(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor cast(const Tensor& a, ggml_type type) {
    Graph& g = cur();
    ggml_tensor* r = ggml_cast(g.ctx(), a.raw(), type);
    g.add(r);
    return Tensor(r, &g);
}

Tensor cpy(const Tensor& a, const Tensor& dst) {
    Graph& g = cur();
    ggml_tensor* r = ggml_cpy(g.ctx(), a.raw(), dst.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor set_rows(const Tensor& dst, const Tensor& src, const Tensor& idx) {
    Graph& g = cur();
    ggml_tensor* r = ggml_set_rows(g.ctx(), dst.raw(), src.raw(), idx.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor view_1d(const Tensor& a, int64_t ne0, size_t offset) {
    Graph& g = cur();
    ggml_tensor* r = ggml_view_1d(g.ctx(), a.raw(), ne0, offset);
    g.add(r);
    return Tensor(r, &g);
}

Tensor view_2d(const Tensor& a, int64_t ne0, int64_t ne1, size_t nb1, size_t offset) {
    Graph& g = cur();
    ggml_tensor* r = ggml_view_2d(g.ctx(), a.raw(), ne0, ne1, nb1, offset);
    g.add(r);
    return Tensor(r, &g);
}

Tensor view_3d(const Tensor& a, int64_t ne0, int64_t ne1, int64_t ne2, size_t nb1, size_t nb2,
               size_t offset) {
    Graph& g = cur();
    ggml_tensor* r = ggml_view_3d(g.ctx(), a.raw(), ne0, ne1, ne2, nb1, nb2, offset);
    g.add(r);
    return Tensor(r, &g);
}

Tensor view_4d(const Tensor& a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, size_t nb1,
               size_t nb2, size_t nb3, size_t offset) {
    Graph& g = cur();
    ggml_tensor* r = ggml_view_4d(g.ctx(), a.raw(), ne0, ne1, ne2, ne3, nb1, nb2, nb3, offset);
    g.add(r);
    return Tensor(r, &g);
}

Tensor permute_pt(const Tensor& a, int p0, int p1, int p2, int p3) {
    Graph& g = cur();
    // PyTorch semantics: result dim j == input dim p[j]. ggml_permute(a, axis0..3)
    // instead scatters (ne[axis_i] = a.ne[i]), so invert p before mapping.
    const int p[4] = {p0, p1, p2, p3};
    int q[4];
    for (int k = 0; k < 4; ++k) q[p[k]] = k;
    const int ax[4] = {3 - q[3], 3 - q[2], 3 - q[1], 3 - q[0]};
    ggml_tensor* r = ggml_permute(g.ctx(), a.raw(), ax[0], ax[1], ax[2], ax[3]);
    g.add(r);
    return Tensor(r, &g);
}

Tensor rope(const Tensor& a, const Tensor& pos, int n_dims, int mode, int n_ctx_orig,
            float freq_base, float freq_scale, float ext_factor, float attn_factor,
            float beta_fast, float beta_slow) {
    Graph& g = cur();
    ggml_tensor* p = pos.defined() ? pos.raw() : nullptr;
    ggml_tensor* r = ggml_rope_ext(g.ctx(), a.raw(), p, nullptr, n_dims, mode, n_ctx_orig,
                                   freq_base, freq_scale, ext_factor, attn_factor, beta_fast,
                                   beta_slow);
    g.add(r);
    return Tensor(r, &g);
}

Tensor rope_multi(const Tensor& a, const Tensor& pos, int n_dims, const int sections[4], int mode,
                  int n_ctx_orig, float freq_base, float freq_scale, float ext_factor,
                  float attn_factor, float beta_fast, float beta_slow) {
    Graph& g = cur();
    ggml_tensor* p = pos.defined() ? pos.raw() : nullptr;
    int sec[GGML_MROPE_SECTIONS];
    for (int i = 0; i < GGML_MROPE_SECTIONS; ++i) sec[i] = sections[i];
    ggml_tensor* r = ggml_rope_multi(g.ctx(), a.raw(), p, nullptr, n_dims, sec, mode, n_ctx_orig,
                                     freq_base, freq_scale, ext_factor, attn_factor, beta_fast,
                                     beta_slow);
    g.add(r);
    return Tensor(r, &g);
}

Tensor flash_attn(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& mask,
                  float scale, float max_bias, float logit_softcap) {
    Graph& g = cur();
    ggml_tensor* m = mask.defined() ? mask.raw() : nullptr;
    ggml_tensor* r = ggml_flash_attn_ext(g.ctx(), q.raw(), k.raw(), v.raw(), m, scale, max_bias,
                                         logit_softcap);
    g.add(r);
    return Tensor(r, &g);
}

Tensor conv1d(const Tensor& x, const Tensor& w, int stride, int pad, int dilation, int groups) {
    Graph& g = cur();
    // DEFAULT: native fused GGML_OP_CONV_1D — one implicit-GEMM node in this API's
    // time-major layout. Vulkan cm1 lowers it with vulkan-shaders/conv1d.comp
    // ([Cout,Cin/groups,K] weights are contiguous per oc, input rows contiguous in ic,
    // fp16 cooperatives with fp32 accumulation); the CPU backend has a direct
    // implementation (ggml_compute_forward_conv_1d). groups > 1 splits output channels
    // into groups blocks (Cout must be divisible by groups, x channels = Cin*Cout/... see
    // ggml_conv_1d_direct_groups): w [Cout, Cin/groups, K], x [T, Cin].
    //
    // x: [T, Cin] (ne=[Cin, T]); w: [Cout, Cin/groups, K] (ne=[K, Cin/groups, Cout]) ->
    // y: [T_out, Cout] (ne=[Cout, T_out]).
    if (groups < 1) throw std::runtime_error("conv1d: groups must be >= 1");
    if (g.device().conv1d_native()) {
        ggml_tensor* r = groups == 1
            ? ggml_conv_1d_direct(g.ctx(), w.raw(), x.raw(), stride, pad, dilation)
            : ggml_conv_1d_direct_groups(g.ctx(), w.raw(), x.raw(), stride, pad, dilation, groups);
        g.add(r);
        return Tensor(r, &g);
    }
    // LEGACY FALLBACK only — old workaround im2col_rafa + mul_mat composition, kept
    // for backends without GGML_OP_CONV_1D (CUDA/HIP, non-cm1 Vulkan) and for
    // VT_VK_NO_CONV1D=1 A/B. Not the default path anymore.
    // Read ne[] directly: Tensor::shape() collapses size-1 dims, so a 1-channel conv
    // (Cout == 1) reports rank 2 and loses K.
    ggml_context* ctx = g.ctx();
    const int64_t K = w.raw()->ne[0];
    const int64_t Cin_g = w.raw()->ne[1];
    const int64_t Cout = w.raw()->ne[2];
    if (groups == 1) {
        ggml_tensor* cols = ggml_im2col_rafa(ctx, x.raw(), static_cast<int>(K), stride, pad, dilation,
                                             GGML_TYPE_F32);
        ggml_tensor* w2d = ggml_reshape_2d(ctx, w.raw(), Cin_g * K, Cout);
        ggml_tensor* y = ggml_mul_mat(ctx, w2d, cols);
        g.add(y);
        return Tensor(y, &g);
    }
    if (Cout % groups != 0 || x.raw()->ne[0] % groups != 0 || Cin_g * groups != x.raw()->ne[0]) {
        throw std::runtime_error("conv1d: groups incompatible with shapes");
    }
    const int64_t Cout_g = Cout / groups;
    const size_t  x_nb1  = x.raw()->nb[1];
    const size_t  w_nb1  = (size_t) (K * Cin_g) * ggml_type_size(w.raw()->type);
    const int64_t T      = x.raw()->ne[1];
    ggml_tensor* acc = nullptr;
    for (int gi = 0; gi < groups; ++gi) {
        ggml_tensor* xg = ggml_view_2d(ctx, x.raw(), Cin_g, T, x_nb1,
                                       (size_t) gi * Cin_g * ggml_type_size(x.raw()->type));
        ggml_tensor* cols = ggml_im2col_rafa(ctx, xg, static_cast<int>(K), stride, pad, dilation,
                                             GGML_TYPE_F32);
        ggml_tensor* wg = ggml_view_2d(ctx, w.raw(), K * Cin_g, Cout_g, w_nb1,
                                       (size_t) gi * Cout_g * w_nb1);
        ggml_tensor* yg = ggml_mul_mat(ctx, wg, cols);
        acc = acc == nullptr ? yg : ggml_concat(ctx, acc, yg, 0);
    }
    g.add(acc);
    return Tensor(acc, &g);
}

Tensor conv2d(const Tensor& a, const Tensor& b, int s0, int s1, int p0, int p1, int d0, int d1) {
    // Routed to the native fused implicit-GEMM node (GGML_OP_CONV_2D, lowered by
    // conv2d_mm.comp / cm1 coopmat on Vulkan). The old ggml_conv_2d im2col composite
    // (and conv2d_tiled's im2col tiling) is LEGACY only and no longer used here.
    // Measured 2026-12-19 on RX 7900 XTX (.crush/tmp/bench_conv_kernels.py, 22 shapes
    // from 3x3 64->64 @16x16 to 9x9 256->128 @96x464): direct wins 22/22 shapes,
    // 1.23-6.81x faster; e.g. 3x3 512->768 @48x800 4.74 ms vs 15.05 ms (57.4 vs 18.1
    // TFLOPS), 9x9 256->128 @96x464 3.79 ms vs 15.05 ms tiled (62.3 vs 15.7 TFLOPS).
    // It also never materialises the KH*KW*IC * OH*OW im2col buffer, so the 2 GiB
    // per-buffer limit that motivated conv2d_tiled no longer applies. Every backend
    // built here supports GGML_OP_CONV_2D (ggml-cpu, ggml-vulkan, ggml-cuda).
    Graph& g = cur();
    ggml_tensor* r = ggml_conv_2d_direct(g.ctx(), a.raw(), b.raw(), s0, s1, p0, p1, d0, d1);
    g.add(r);
    return Tensor(r, &g);
}

Tensor conv2d_direct(const Tensor& a, const Tensor& b, int s0, int s1, int p0, int p1, int d0,
                     int d1) {
    // Kept as an explicit name for callers that already select the fused path; now an
    // alias of conv2d (which routes here for every conv2d).
    return conv2d(a, b, s0, s1, p0, p1, d0, d1);
}

Tensor conv2d_tiled(const Tensor& a, const Tensor& b, int s0, int s1, int p0, int p1, int d0,
                    int d1, int n_tiles) {
    // Obsolete since conv2d routes to the fused single-node kernel: there is no im2col
    // buffer to split, so no per-buffer limit to tile around. Keep the signature (and
    // ignore n_tiles) for API/ABI compatibility; identical result to conv2d.
    (void) n_tiles;
    return conv2d(a, b, s0, s1, p0, p1, d0, d1);
}

Tensor conv1d_dw(const Tensor& x, const Tensor& w, int stride, int pad, int dilation) {
    Graph& g = cur();
    ggml_context* ctx = g.ctx();
    // x: PT [T, C]; w: PT [C, 1, K] -> PT [T_out, C].
    // ggml_conv_1d_dw is unreliable (its own header warns about it); lower to the plain
    // depthwise-2d kernel with a height of 1, exactly as audio.cpp does.
    // ggml_conv_2d_dw_direct takes a: ne=[KW,KH,1,C] (PT [C,1,KH,KW]) and
    // b: ne=[W,H,C,N] (PT [N,C,H,W]) -> ne=[OW,OH,C,N] (PT [N,C,OH,OW]).
    const int64_t T = x.shape()[0];
    const int64_t C = w.shape()[0];
    const int64_t K = w.shape()[2];
    ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, x.raw()));  // PT [C, T]
    ggml_tensor* b = ggml_reshape_4d(ctx, xt, T, 1, C, 1);           // PT [1, C, 1, T]
    ggml_tensor* a = ggml_reshape_4d(ctx, w.raw(), K, 1, 1, C);      // PT [C, 1, 1, K]
    ggml_tensor* y4 = ggml_conv_2d_dw_direct(ctx, a, b, stride, 1, pad, 0, dilation, 1);
    ggml_tensor* y2 = ggml_reshape_2d(ctx, y4, y4->ne[0], C);        // PT [C, T_out]
    ggml_tensor* y = ggml_cont(ctx, ggml_transpose(ctx, y2));        // PT [T_out, C]
    g.add(y);
    return Tensor(y, &g);
}
Tensor conv_transpose_1d(const Tensor& x, const Tensor& w_perm, int stride, int oc) {
    Graph& g = cur();
    ggml_context* ctx = g.ctx();
    // x: PT [T, Cin] (ne [Cin, T]); w_perm: PT [K*OC, IC] (ne [IC, K*OC]).
    // DEFAULT: native fused polyphase cm1 kernel (conv_transpose_1d.comp) on Vulkan.
    if (g.device().conv_transpose_1d_native()) {
        ggml_tensor* y = ggml_conv_transpose_1d_wperm(ctx, w_perm.raw(), x.raw(), stride, oc);
        g.add(y);
        return Tensor(y, &g);
    }
    // LEGACY FALLBACK only: the old two-op mul_mat + col2im_1d workaround (kept for
    // CPU/HIP/non-cm1 Vulkan and VT_VK_NO_CT1D=1; not used by default).
    ggml_tensor* col = ggml_mul_mat(ctx, w_perm.raw(), x.raw());
    ggml_tensor* y = ggml_col2im_1d(ctx, col, stride, oc, 0);
    g.add(y);
    return Tensor(y, &g);
}

Tensor im2col_rafa(const Tensor& x, int K, int s0, int p0, int d0, ggml_type dst_type) {
    // LEGACY utility: the user's original 1D im2col shader. No longer used by the
    // default conv1d route (native GGML_OP_CONV_1D); still exposed because some
    // model code (Higgs DAC tail's single-output conv) and the fallback use it.
    Graph& g = cur();
    ggml_tensor* r = ggml_im2col_rafa(g.ctx(), x.raw(), K, s0, p0, d0, dst_type);
    g.add(r);
    return Tensor(r, &g);
}

Tensor snake_1d(const Tensor& x, const Tensor& alpha) {
    Graph& g = cur();
    ggml_context* ctx = g.ctx();
    // Our API is PT [T, C] (ggml ne0 = C, ne1 = T). ggml_snake_1d_tm takes that
    // layout directly (alpha aligns on ne0), so the old transpose-in + snake +
    // transpose-out (two full contiguous copies per call) collapses to one
    // contiguous() for non-contiguous inputs (e.g. a transposed conv_transpose_1d
    // output) and nothing for the common contiguous case.
    const Tensor xc = contiguous(x);
    ggml_tensor* y = ggml_snake_1d_tm(ctx, xc.raw(), alpha.raw());
    g.add(y);
    return Tensor(y, &g);
}

Tensor col2im_1d(const Tensor& col, int s0, int oc, int p0) {
    // LEGACY utility: used only by the old conv_transpose_1d mul_mat+col2im
    // fallback (non-cm1/CPU/HIP or VT_VK_NO_CT1D=1), not by the default path.
    Graph& g = cur();
    ggml_tensor* r = ggml_col2im_1d(g.ctx(), col.raw(), s0, oc, p0);
    g.add(r);
    return Tensor(r, &g);
}

Tensor conv2d_dw(const Tensor& a, const Tensor& b, int s0, int s1, int p0, int p1, int d0, int d1) {
    Graph& g = cur();
    // Direct kernel: a ne=[KW,KH,1,C] (PT [C,1,KH,KW]), b ne=[W,H,C,N] (PT [N,C,H,W]).
    ggml_tensor* r = ggml_conv_2d_dw_direct(g.ctx(), a.raw(), b.raw(), s0, s1, p0, p1, d0, d1);
    g.add(r);
    return Tensor(r, &g);
}

Tensor conv_transpose_2d(const Tensor& a, const Tensor& b, int stride) {
    // One GGML_OP_CONV_TRANSPOSE_2D node. DEFAULT on Vulkan cm1: the native
    // polyphase kernels (conv_transpose_2d.comp general / conv_transpose_2d_ks.comp
    // when KH==KW==stride). The old output-space conv2d_mm TRANSPOSE path is LEGACY
    // fallback only (non-cm1 Vulkan, CPU/HIP ggml stock op, or VT_VK_NO_CT2D=1).
    Graph& g = cur();
    ggml_tensor* r = ggml_conv_transpose_2d_p0(g.ctx(), a.raw(), b.raw(), stride);
    g.add(r);
    return Tensor(r, &g);
}

Tensor pool_2d(const Tensor& a, int op, int k0, int k1, int s0, int s1, float p0, float p1) {
    Graph& g = cur();
    ggml_tensor* r = ggml_pool_2d(g.ctx(), a.raw(), static_cast<ggml_op_pool>(op), k0, k1, s0, s1,
                                  p0, p1);
    g.add(r);
    return Tensor(r, &g);
}

Tensor upsample(const Tensor& a, int scale_factor, int mode) {
    Graph& g = cur();
    ggml_tensor* r = ggml_upscale(g.ctx(), a.raw(), scale_factor,
                                  static_cast<ggml_scale_mode>(mode));
    g.add(r);
    return Tensor(r, &g);
}

Tensor pad(const Tensor& a, int p0, int p1, int p2, int p3) {
    Graph& g = cur();
    ggml_tensor* r = ggml_pad(g.ctx(), a.raw(), p0, p1, p2, p3);
    g.add(r);
    return Tensor(r, &g);
}

Tensor pad_ext(const Tensor& a, int lp0, int rp0, int lp1, int rp1,
               int lp2, int rp2, int lp3, int rp3, bool circular) {
    Graph& g = cur();
    ggml_tensor* r = circular
        ? ggml_pad_ext_circular(g.ctx(), a.raw(), lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3)
        : ggml_pad_ext(g.ctx(), a.raw(), lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
    g.add(r);
    return Tensor(r, &g);
}

Tensor pad_reflect_1d(const Tensor& a, int p0, int p1) {
    Graph& g = cur();
    ggml_tensor* r = ggml_pad_reflect_1d(g.ctx(), a.raw(), p0, p1);
    g.add(r);
    return Tensor(r, &g);
}

Tensor pad_reflect_2d(const Tensor& a, int lp0, int rp0, int lp1, int rp1) {
    Graph& g = cur();
    ggml_tensor* r = ggml_pad_ext_reflect(g.ctx(), a.raw(), lp0, rp0, lp1, rp1, 0, 0, 0, 0);
    g.add(r);
    return Tensor(r, &g);
}

Tensor clamp(const Tensor& a, float min_v, float max_v) {
    Graph& g = cur();
    ggml_tensor* r = ggml_clamp(g.ctx(), a.raw(), min_v, max_v);
    g.add(r);
    return Tensor(r, &g);
}

Tensor gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v,
                       const Tensor& g_in, const Tensor& beta, const Tensor& state) {
    Graph& g = cur();
    ggml_tensor* r = ggml_gated_delta_net(g.ctx(), q.raw(), k.raw(), v.raw(),
                                          g_in.raw(), beta.raw(), state.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor l2_norm(const Tensor& a, float eps) {
    Graph& g = cur();
    ggml_tensor* r = ggml_l2_norm(g.ctx(), a.raw(), eps);
    g.add(r);
    return Tensor(r, &g);
}

Tensor swiglu(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_swiglu(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor swiglu_split(const Tensor& a, const Tensor& b) {
    Graph& g = cur();
    ggml_tensor* r = ggml_swiglu_split(g.ctx(), a.raw(), b.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor snake_beta(const Tensor& x, const Tensor& alpha, const Tensor& inv_beta) {
    Graph& g = cur();
    ggml_tensor* r = ggml_snake_beta(g.ctx(), x.raw(), alpha.raw(), inv_beta.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor d2s_crop_add(const Tensor& h, const Tensor& shortcut, const Tensor& bias,
                    int st, int sf, int t0, int f0) {
    Graph& g = cur();
    ggml_tensor* r = ggml_d2s_crop_add(g.ctx(), h.raw(), shortcut.raw(), bias.raw(),
                                       st, sf, t0, f0);
    g.add(r);
    return Tensor(r, &g);
}

Tensor rms_norm_gated(const Tensor& x, const Tensor& weight, const Tensor& z, float eps) {
    Graph& g = cur();
    ggml_tensor* r = ggml_rms_norm_gated(g.ctx(), x.raw(), weight.raw(), z.raw(), eps);
    g.add(r);
    return Tensor(r, &g);
}

Tensor rms_norm_rope_pe(const Tensor& x, const Tensor& weight, const Tensor& pe,
                        float eps, bool transpose_nh, bool out_f16) {
    Graph& g = cur();
    ggml_tensor* r = ggml_rms_norm_rope_pe(g.ctx(), x.raw(), weight.raw(), pe.raw(),
                                           eps, transpose_nh, out_f16);
    g.add(r);
    return Tensor(r, &g);
}

Tensor adaln_mod(const Tensor& x, const Tensor& scale_prefix, const Tensor& scale_target,
                 int prefix_len, float eps) {
    Graph& g = cur();
    ggml_tensor* r = ggml_adaln_mod(g.ctx(), x.raw(), scale_prefix.raw(), scale_target.raw(),
                                    prefix_len, eps);
    g.add(r);
    return Tensor(r, &g);
}

Tensor gated_residual(const Tensor& x, const Tensor& y, const Tensor& gate_prefix,
                      const Tensor& gate_target, int prefix_len) {
    Graph& g = cur();
    ggml_tensor* r = ggml_gated_residual(g.ctx(), x.raw(), y.raw(), gate_prefix.raw(),
                                         gate_target.raw(), prefix_len);
    g.add(r);
    return Tensor(r, &g);
}

Tensor rms_norm_nchw(const Tensor& x, const Tensor& gamma, float eps, bool silu) {
    Graph& g = cur();
    ggml_tensor* r = ggml_rms_norm_nchw(g.ctx(), x.raw(), gamma.raw(), eps, silu);
    g.add(r);
    return Tensor(r, &g);
}

Tensor quantize_row_i8(const Tensor& x, int rot_size) {
    Graph& g = cur();
    ggml_tensor* r = ggml_quantize_row_i8(g.ctx(), x.raw(), rot_size);
    g.add(r);
    return Tensor(r, &g);
}

Tensor swiglu_quantize_row_i8(const Tensor& x, int rot_size) {
    Graph& g = cur();
    ggml_tensor* r = ggml_swiglu_quantize_row_i8(g.ctx(), x.raw(), rot_size);
    g.add(r);
    return Tensor(r, &g);
}

Tensor adaln_mod_quantize_row_i8(const Tensor& x, const Tensor& scale_prefix,
                                 const Tensor& scale_target, int prefix_len,
                                 float eps, int rot_size) {
    Graph& g = cur();
    ggml_tensor* r = ggml_adaln_mod_quantize_row_i8(
        g.ctx(), x.raw(), scale_prefix.raw(), scale_target.raw(), prefix_len, eps, rot_size);
    g.add(r);
    return Tensor(r, &g);
}

Tensor mul_mat_i8(const Tensor& w_q, const Tensor& x_q, const Tensor& w_scale,
                  const Tensor* x_scale, const Tensor* bias, bool out_f16) {
    Graph& g = cur();
    ggml_tensor* r = ggml_mul_mat_i8(
        g.ctx(), w_q.raw(), x_q.raw(), w_scale.raw(),
        x_scale ? x_scale->raw() : nullptr,
        bias ? bias->raw() : nullptr,
        out_f16);
    g.add(r);
    return Tensor(r, &g);
}

Tensor int8_linear(const Tensor& x, const Tensor& w_q, const Tensor& w_scale,
                   const Tensor* bias, int rot_size, bool out_f16) {
    Tensor x_packed = quantize_row_i8(x, rot_size);
    return mul_mat_i8(w_q, x_packed, w_scale, nullptr, bias, out_f16);
}

Tensor fft_r2c_2d(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_fft_r2c_2d(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor fft_c2r_2d(const Tensor& a) {
    Graph& g = cur();
    ggml_tensor* r = ggml_fft_c2r_2d(g.ctx(), a.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor mul_mat_id(const Tensor& as, const Tensor& b, const Tensor& ids) {
    Graph& g = cur();
    ggml_tensor* r = ggml_mul_mat_id(g.ctx(), as.raw(), b.raw(), ids.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor add_id(const Tensor& a, const Tensor& b, const Tensor& ids) {
    Graph& g = cur();
    ggml_tensor* r = ggml_add_id(g.ctx(), a.raw(), b.raw(), ids.raw());
    g.add(r);
    return Tensor(r, &g);
}

Tensor argsort(const Tensor& a, int order) {
    Graph& g = cur();
    const auto ord = order == 0 ? GGML_SORT_ORDER_ASC : GGML_SORT_ORDER_DESC;
    ggml_tensor* r = ggml_argsort(g.ctx(), a.raw(), ord);
    g.add(r);
    return Tensor(r, &g);
}

Tensor argsort_top_k(const Tensor& a, int k) {
    Graph& g = cur();
    ggml_tensor* r = ggml_argsort_top_k(g.ctx(), a.raw(), k);
    g.add(r);
    return Tensor(r, &g);
}

Tensor top_k(const Tensor& a, int k) {
    Graph& g = cur();
    ggml_tensor* r = ggml_top_k(g.ctx(), a.raw(), k);
    g.add(r);
    return Tensor(r, &g);
}

Tensor moe_group_topk(const Tensor& scores, int top_k, int n_group, int topk_group, int group_topk_n) {
    Graph& g = cur();
    ggml_tensor* r = ggml_moe_group_topk(g.ctx(), scores.raw(), top_k, n_group, topk_group, group_topk_n);
    g.add(r);
    return Tensor(r, &g);
}

}  // namespace vt
