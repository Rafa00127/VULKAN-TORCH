#include "graph.h"

#include "runtime.h"
#include "tensor.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace vt {

ggml_tensor* new_tensor_pt(ggml_context* ctx, ggml_type type,
                           const std::vector<int64_t>& pt_shape) {
    std::vector<int64_t> ne(pt_shape.rbegin(), pt_shape.rend());
    return ggml_new_tensor(ctx, type, static_cast<int>(ne.size()), ne.data());
}

int64_t pt_numel(const std::vector<int64_t>& pt_shape) {
    int64_t n = 1;
    for (int64_t s : pt_shape) n *= s;
    return n;
}

static thread_local Graph* t_current = nullptr;

Graph* Graph::current() { return t_current; }

void Graph::enter() {
    prev_ = t_current;
    t_current = this;
}

void Graph::exit() { t_current = prev_; }

Graph::Graph(ggml_backend_t backend, ggml_backend_sched_t sched, size_t max_nodes)
    : backend_(backend), sched_(sched), device_(backend, "device") {
    const size_t bytes = ggml_tensor_overhead() * max_nodes +
                         ggml_graph_overhead_custom(max_nodes, false);
    owned_meta_.resize(bytes);
    init(owned_meta_.data(), bytes, max_nodes);
}

Graph::Graph(ggml_backend_t backend, ggml_backend_sched_t sched, void* meta_buf, size_t meta_bytes,
             size_t max_nodes)
    : backend_(backend), sched_(sched), device_(backend, "device") {
    init(meta_buf, meta_bytes, max_nodes);
}

Graph::Graph(Runtime& rt, size_t max_nodes) : Graph(rt, rt.gpu(), max_nodes) {}

Graph::Graph(Runtime& rt, Device dev, size_t max_nodes)
    : backend_(dev.backend()), sched_(rt.sched()), state_(rt.state()), device_(dev) {
    const size_t bytes = ggml_tensor_overhead() * max_nodes +
                         ggml_graph_overhead_custom(max_nodes, false);
    owned_meta_.resize(bytes);
    init(owned_meta_.data(), bytes, max_nodes);
}

Graph::Graph(Stream& s, size_t max_nodes) : Graph(s, s.gpu(), max_nodes) {}

Graph::Graph(Stream& s, Device dev, size_t max_nodes)
    : backend_(s.gpu().backend()), sched_(s.sched()), state_(s.state()), device_(s.gpu()) {
    (void)dev;
    const size_t bytes = ggml_tensor_overhead() * max_nodes +
                         ggml_graph_overhead_custom(max_nodes, false);
    owned_meta_.resize(bytes);
    init(owned_meta_.data(), bytes, max_nodes);
}

void Graph::init(void* meta_buf, size_t meta_bytes, size_t max_nodes) {
    ggml_init_params params = {meta_bytes, meta_buf, /*no_alloc=*/true};
    ctx_ = ggml_init(params);
    if (ctx_ == nullptr) throw std::runtime_error("Graph: ggml_init failed");
    gf_ = ggml_new_graph_custom(ctx_, max_nodes, /*grads=*/false);
    if (gf_ == nullptr) throw std::runtime_error("Graph: ggml_new_graph_custom failed");
}

Graph::~Graph() {
    if (gallocr_ != nullptr) {
        ggml_gallocr_free(gallocr_);
        gallocr_ = nullptr;
    }
    if (state_ && state_->last_computed == this) {
        ggml_backend_sched_reset(sched_);
        state_->last_computed = nullptr;
    }
    if (ctx_ != nullptr) ggml_free(ctx_);
}

Tensor Graph::input(const std::vector<int64_t>& pt_shape) {
    ggml_tensor* t = new_tensor_pt(ctx_, GGML_TYPE_F32, pt_shape);
    ggml_set_input(t);
    return Tensor(t, this);
}

Tensor Graph::input(const std::vector<int64_t>& pt_shape, const void* data, size_t bytes) {
    ggml_tensor* t = new_tensor_pt(ctx_, GGML_TYPE_F32, pt_shape);
    ggml_set_input(t);
    set_input(t, data, bytes);
    return Tensor(t, this);
}

Tensor Graph::input(const std::vector<int64_t>& pt_shape, const std::vector<float>& data) {
    return input(pt_shape, data.data(), data.size() * sizeof(float));
}

Tensor Graph::input_i32(const std::vector<int64_t>& pt_shape, const void* data, size_t bytes) {
    ggml_tensor* t = new_tensor_pt(ctx_, GGML_TYPE_I32, pt_shape);
    ggml_set_input(t);
    set_input(t, data, bytes);
    return Tensor(t, this);
}

Tensor Graph::input_f16(const std::vector<int64_t>& pt_shape) {
    ggml_tensor* t = new_tensor_pt(ctx_, GGML_TYPE_F16, pt_shape);
    ggml_set_input(t);
    return Tensor(t, this);
}

Tensor Graph::input_f16(const std::vector<int64_t>& pt_shape, const void* data, size_t bytes) {
    ggml_tensor* t = new_tensor_pt(ctx_, GGML_TYPE_F16, pt_shape);
    ggml_set_input(t);
    set_input(t, data, bytes);
    return Tensor(t, this);
}

void Graph::set_input(ggml_tensor* node, const void* data, size_t bytes) {
    // Reuse existing storage capacity when updating an already-registered input
    // so hot replay loops do zero heap allocations.
    for (auto& [n, existing] : inputs_) {
        if (n == node) {
            existing.resize(bytes);
            if (bytes > 0) std::memcpy(existing.data(), data, bytes);
            return;
        }
    }
    std::vector<uint8_t> buf(bytes);
    if (bytes > 0) std::memcpy(buf.data(), data, bytes);
    inputs_.emplace_back(node, std::move(buf));
}

void Graph::upload_input(ggml_tensor* node, const void* data, size_t bytes) {
    if (node == nullptr || node->buffer == nullptr) {
        throw std::runtime_error("Graph::upload_input: call alloc_static() before direct upload");
    }
    if (ggml_backend_buffer_get_type(node->buffer) == ggml_backend_get_default_buffer_type(backend_)) {
        ggml_backend_tensor_set_async(backend_, node, data, 0, bytes);
    } else {
        ggml_backend_tensor_set(node, data, 0, bytes);
    }
    // Remove any stale staged copy for this node so submit_static/compute_static
    // will not overwrite the directly uploaded data.
    for (auto it = inputs_.begin(); it != inputs_.end(); ++it) {
        if (it->first == node) {
            inputs_.erase(it);
            break;
        }
    }
}

void Graph::apply_matmul_prec() {
    if (!matmul_f32acc_) return;
    const int n = ggml_graph_n_nodes(gf_);
    for (int i = 0; i < n; ++i) {
        ggml_tensor* node = ggml_graph_node(gf_, i);
        if (node->op == GGML_OP_MUL_MAT) {
            ggml_mul_mat_set_prec(node, GGML_PREC_F32);
        } else if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            // attention scores / AV accumulation: f16acc by default on fp16
            // devices, f32acc with GGML_PREC_F32 (op_params[3] in the backend)
            ggml_flash_attn_ext_set_prec(node, GGML_PREC_F32);
        }
    }
}

void Graph::compute() {
    // One-shot only. Re-running the scheduler's reset+alloc rewrites the graph's
    // buffers in a way that changes the RESULT on many graphs (see
    // tests/repro_graphcache.cpp): the output then depends on the allocation pass
    // rather than on the inputs. Replay must go through alloc_static()/compute_static().
    if (computed_) {
        throw std::runtime_error(
            "Graph::compute(): this graph was already computed. Replaying a scheduler-"
            "allocated graph is not supported (see tests/repro_graphcache.cpp) -- use "
            "alloc_static() + compute_static() for replay.");
    }
    apply_matmul_prec();
    ggml_backend_sched_reset(sched_);

    // Placement is driven by the tensors themselves (torch-style): weights live
    // on a device via Memory, and ggml runs each op on the backend of its
    // weight. Graph inputs are copied over as needed. op_offload lets ops the
    // device does not support fall back to CPU.
    if (!ggml_backend_sched_alloc_graph(sched_, gf_)) {
        throw std::runtime_error("Graph: ggml_backend_sched_alloc_graph failed");
    }
    for (auto& [node, data] : inputs_) {
        if (node->buffer != nullptr &&
            ggml_backend_buffer_get_type(node->buffer) == ggml_backend_get_default_buffer_type(backend_)) {
            ggml_backend_tensor_set_async(backend_, node, data.data(), 0, data.size());
        } else {
            ggml_backend_tensor_set(node, data.data(), 0, data.size());
        }
    }

    const ggml_status st = ggml_backend_sched_graph_compute(sched_, gf_);
    if (st != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Graph: ggml_backend_sched_graph_compute failed");
    }
    computed_ = true;
    if (state_) state_->last_computed = this;
}

void Graph::alloc_static() {
    if (gallocr_ != nullptr) return;
    apply_matmul_prec();
    gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (gallocr_ == nullptr) throw std::runtime_error("Graph: ggml_gallocr_new failed");
    if (!ggml_gallocr_alloc_graph(gallocr_, gf_)) {
        throw std::runtime_error("Graph: ggml_gallocr_alloc_graph failed");
    }
}

void Graph::submit_static() {
    if (gallocr_ == nullptr) {
        throw std::runtime_error("Graph::submit_static: call alloc_static() first");
    }
    apply_matmul_prec();
    for (auto& [node, data] : inputs_) {
        if (node->buffer != nullptr &&
            ggml_backend_buffer_get_type(node->buffer) == ggml_backend_get_default_buffer_type(backend_)) {
            ggml_backend_tensor_set_async(backend_, node, data.data(), 0, data.size());
        } else {
            ggml_backend_tensor_set(node, data.data(), 0, data.size());
        }
    }
    const ggml_status st = ggml_backend_graph_compute_async(backend_, gf_);
    if (st != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Graph: ggml_backend_graph_compute_async failed");
    }
    computed_ = true;
}

void Graph::compute_static() {
    submit_static();
    ggml_backend_synchronize(backend_);
}

void Graph::compute_if_needed() {
    if (computed_) return;
    compute();
}

void Graph::read(ggml_tensor* node, void* dst, size_t bytes) {
    compute_if_needed();
    if (node->buffer != nullptr &&
        ggml_backend_buffer_get_type(node->buffer) == ggml_backend_get_default_buffer_type(backend_)) {
        ggml_backend_tensor_get_async(backend_, node, dst, 0, bytes);
        ggml_backend_synchronize(backend_);
    } else {
        ggml_backend_tensor_get(node, dst, 0, bytes);
    }
}

void Graph::read_async(ggml_tensor* node, void* dst, size_t bytes) {
    compute_if_needed();
    if (node->buffer != nullptr &&
        ggml_backend_buffer_get_type(node->buffer) == ggml_backend_get_default_buffer_type(backend_)) {
        ggml_backend_tensor_get_async(backend_, node, dst, 0, bytes);
    } else {
        ggml_backend_synchronize(backend_);
        ggml_backend_tensor_get(node, dst, 0, bytes);
    }
}

}  // namespace vt
