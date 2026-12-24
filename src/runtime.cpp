#include "runtime.h"
#include "tensor.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace vt {

// Pick the GPU device. VT_BACKEND=vulkan|hip selects by name (HIP devices are
// named "ROCm*"); otherwise the first GPU is used.
static ggml_backend_dev_t pick_gpu() {
    const char* want_env = std::getenv("VT_BACKEND");
    std::string want = want_env ? want_env : "";
    std::transform(want.begin(), want.end(), want.begin(), ::tolower);

    const size_t n = ggml_backend_dev_count();
    ggml_backend_dev_t first = nullptr;
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (first == nullptr) first = d;
        if (want.empty()) continue;

        std::string name = ggml_backend_dev_name(d);
        std::string desc = ggml_backend_dev_description(d);
        std::transform(name.begin(), name.end(), name.begin(), ::tolower);
        std::transform(desc.begin(), desc.end(), desc.begin(), ::tolower);
        const bool hit = name.find(want) != std::string::npos ||
                         desc.find(want) != std::string::npos ||
                         (want == "hip" && name.find("rocm") != std::string::npos);
        if (hit) return d;
    }
    return first;
}

// The scheduler references the backends, so it must go first.
BackendState::~BackendState() {
    if (sched != nullptr) ggml_backend_sched_free(sched);
    if (backend_cpu != nullptr) ggml_backend_free(backend_cpu);
    if (backend != nullptr) ggml_backend_free(backend);
}

static std::shared_ptr<BackendState> make_backend_state(ggml_backend_dev_t gpu, int queue_index) {
    // Built into a local first: if we throw part-way, the shared_ptr unwinds and
    // frees whatever was already created (a throwing constructor never runs its own
    // destructor, so an in-place version would leak the backend on failure).
    auto state = std::make_shared<BackendState>();

    std::string params;
    const char* params_cstr = nullptr;
    if (queue_index >= 0) {
        params = "queue=" + std::to_string(queue_index);
        params_cstr = params.c_str();
    }

    state->backend = ggml_backend_dev_init(gpu, params_cstr);
    if (state->backend == nullptr) {
        throw std::runtime_error("Runtime: ggml_backend_dev_init failed");
    }

    // CPU backend as a fallback for ops the GPU backend does not implement.
    ggml_backend_t backends[2];
    int n = 0;
    backends[n++] = state->backend;
    const bool gpu_only = std::getenv("MINITORCH_GPU_ONLY") != nullptr;
    ggml_backend_dev_t cpu = gpu_only ? nullptr : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu != nullptr) {
        state->backend_cpu = ggml_backend_dev_init(cpu, nullptr);
        if (state->backend_cpu != nullptr) backends[n++] = state->backend_cpu;
    }

    state->sched = ggml_backend_sched_new(backends, nullptr, n, /*graph_size=*/16384,
                                          /*parallel=*/false, /*op_offload=*/true);
    if (state->sched == nullptr) {
        throw std::runtime_error("Runtime: ggml_backend_sched_new failed");
    }

    return state;
}

void Event::reset() {
    if (ev_ != nullptr) {
        ggml_backend_event_free(ev_);
        ev_ = nullptr;
    }
    state_.reset();
}

void Event::synchronize() const {
    if (ev_ != nullptr) {
        ggml_backend_event_synchronize(ev_);
    }
}

PinnedBuffer::PinnedBuffer(ggml_backend_dev_t dev, size_t bytes, std::shared_ptr<BackendState> state)
    : size_(bytes), state_(std::move(state)) {
    if (bytes == 0) return;
    ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    if (host_buft != nullptr) {
        buf_ = ggml_backend_buft_alloc_buffer(host_buft, bytes);
        if (buf_ != nullptr) {
            data_ = ggml_backend_buffer_get_base(buf_);
            return;
        }
    }
    fallback_.resize(bytes);
    data_ = fallback_.data();
}

void PinnedBuffer::reset() {
    if (buf_ != nullptr) {
        ggml_backend_buffer_free(buf_);
        buf_ = nullptr;
    }
    fallback_.clear();
    data_ = nullptr;
    size_ = 0;
    state_.reset();
}

static void copy_tensor_on_backend(ggml_backend_t backend, const Tensor& src, const Tensor& dst) {
    if (!src.defined() || !dst.defined()) {
        throw std::runtime_error("copy_tensor: undefined tensor");
    }
    ggml_tensor* s = src.raw();
    ggml_tensor* d = dst.raw();
    if (ggml_nbytes(s) != ggml_nbytes(d)) {
        throw std::runtime_error("copy_tensor: byte size mismatch");
    }
    if (s->buffer == nullptr || d->buffer == nullptr) {
        throw std::runtime_error("copy_tensor: tensor has no allocated buffer");
    }
    if (backend != nullptr) {
        ggml_backend_tensor_copy_async(backend, backend, s, d);
    } else {
        ggml_backend_tensor_copy(s, d);
    }
}

Stream::Stream(ggml_backend_dev_t gpu_dev, std::string name, int queue_index)
    : state_(make_backend_state(gpu_dev, queue_index)), gpu_dev_(gpu_dev), name_(std::move(name)) {}

void Stream::synchronize() const {
    if (state_ && state_->backend != nullptr) {
        ggml_backend_synchronize(state_->backend);
    }
}

Event Stream::create_event() const {
    ggml_backend_event_t ev = ggml_backend_event_new(gpu_dev_);
    if (ev == nullptr) throw std::runtime_error("Stream::create_event: backend does not support events");
    return Event(ev, state_);
}

PinnedBuffer Stream::alloc_pinned(size_t bytes) const {
    return PinnedBuffer(gpu_dev_, bytes, state_);
}

void Stream::record_event(Event& ev) const {
    if (!ev.defined()) throw std::runtime_error("Stream::record_event: undefined event");
    ggml_backend_event_record(ev.raw(), state_->backend);
}

void Stream::wait_event(Event& ev) const {
    if (!ev.defined()) throw std::runtime_error("Stream::wait_event: undefined event");
    ggml_backend_event_wait(state_->backend, ev.raw());
}

static void copy_tensor_bytes_on_backend(ggml_backend_t backend,
                                         const Tensor& src, size_t src_offset,
                                         const Tensor& dst, size_t dst_offset, size_t nbytes) {
    if (!src.defined() || !dst.defined()) {
        throw std::runtime_error("copy_tensor_bytes: undefined tensor");
    }
    if (nbytes == 0) return;
    ggml_tensor* s = src.raw();
    ggml_tensor* d = dst.raw();
    if (s->buffer == nullptr || d->buffer == nullptr) {
        throw std::runtime_error("copy_tensor_bytes: tensor has no allocated buffer");
    }
    if (src_offset + nbytes > ggml_nbytes(s) || dst_offset + nbytes > ggml_nbytes(d)) {
        throw std::runtime_error("copy_tensor_bytes: byte range out of bounds");
    }
    if (backend != nullptr) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg != nullptr) {
            typedef int (*fn_t)(ggml_backend_t, const ggml_tensor*, size_t, ggml_tensor*, size_t, size_t);
            fn_t fn = reinterpret_cast<fn_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_copy_tensor_range_async"));
            if (fn != nullptr && fn(backend, s, src_offset, d, dst_offset, nbytes) != 0) {
                return;
            }
        }
        ggml_backend_synchronize(backend);
    }
    std::vector<uint8_t> tmp(nbytes);
    ggml_backend_tensor_get(s, tmp.data(), src_offset, nbytes);
    ggml_backend_tensor_set(d, tmp.data(), dst_offset, nbytes);
}

void Stream::copy_tensor(const Tensor& src, const Tensor& dst) const {
    copy_tensor_on_backend(state_->backend, src, dst);
}

void Stream::copy_tensor_bytes(const Tensor& src, size_t src_offset,
                               const Tensor& dst, size_t dst_offset, size_t nbytes) const {
    copy_tensor_bytes_on_backend(state_->backend, src, src_offset, dst, dst_offset, nbytes);
}

Runtime::Runtime(int queue_index) {
    ggml_backend_load_all();

    gpu_dev_ = pick_gpu();
    if (gpu_dev_ == nullptr) {
        throw std::runtime_error("Runtime: no GPU backend available (is ggml-vulkan built?)");
    }

    name_ = std::string(ggml_backend_dev_name(gpu_dev_)) + ": " +
            ggml_backend_dev_description(gpu_dev_);
    state_ = make_backend_state(gpu_dev_, queue_index);
}

Stream Runtime::create_stream(int queue_index) const {
    return Stream(gpu_dev_, name_, queue_index);
}

void Runtime::synchronize() const {
    if (state_ && state_->backend != nullptr) {
        ggml_backend_synchronize(state_->backend);
    }
}

Event Runtime::create_event() const {
    ggml_backend_event_t ev = ggml_backend_event_new(gpu_dev_);
    if (ev == nullptr) throw std::runtime_error("Runtime::create_event: backend does not support events");
    return Event(ev, state_);
}

PinnedBuffer Runtime::alloc_pinned(size_t bytes) const {
    return PinnedBuffer(gpu_dev_, bytes, state_);
}

void Runtime::record_event(Event& ev) const {
    if (!ev.defined()) throw std::runtime_error("Runtime::record_event: undefined event");
    ggml_backend_event_record(ev.raw(), state_->backend);
}

void Runtime::wait_event(Event& ev) const {
    if (!ev.defined()) throw std::runtime_error("Runtime::wait_event: undefined event");
    ggml_backend_event_wait(state_->backend, ev.raw());
}

void Runtime::copy_tensor(const Tensor& src, const Tensor& dst) const {
    copy_tensor_on_backend(state_->backend, src, dst);
}

void Runtime::copy_tensor_bytes(const Tensor& src, size_t src_offset,
                                const Tensor& dst, size_t dst_offset, size_t nbytes) const {
    copy_tensor_bytes_on_backend(state_->backend, src, src_offset, dst, dst_offset, nbytes);
}

int Device::queue_index() const {
    if (backend_ == nullptr) return -1;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    if (dev == nullptr) return -1;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) return -1;

    typedef int (*fn_t)(ggml_backend_t);
    fn_t fn = reinterpret_cast<fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_queue_index"));
    return fn != nullptr ? fn(backend_) : -1;
}

int Device::queue_count() const {
    if (backend_ == nullptr) return 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    if (dev == nullptr) return 0;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) return 0;

    typedef int (*fn_t)(ggml_backend_t);
    fn_t fn = reinterpret_cast<fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_queue_count"));
    return fn != nullptr ? fn(backend_) : 0;
}

uint64_t Device::graph_cache_hits() const {
    if (backend_ == nullptr) return 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    if (dev == nullptr) return 0;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) return 0;

    typedef uint64_t (*fn_t)(ggml_backend_t);
    fn_t fn = reinterpret_cast<fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_graph_cache_hits"));
    return fn != nullptr ? fn(backend_) : 0;
}

uint64_t Device::graph_cache_captures() const {
    if (backend_ == nullptr) return 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    if (dev == nullptr) return 0;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) return 0;

    typedef uint64_t (*fn_t)(ggml_backend_t);
    fn_t fn = reinterpret_cast<fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_graph_cache_captures"));
    return fn != nullptr ? fn(backend_) : 0;
}

// Look the capability up through the backend registry rather than linking the
// Vulkan backend directly: src/ is backend-agnostic (VT_BACKEND picks vulkan or
// hip), so a missing or non-Vulkan backend must simply answer false.
bool Device::conv_coopmat() const {
    if (backend_ == nullptr) return false;

    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    if (dev == nullptr) return false;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) return false;

    // Backends that do not provide it (CPU, HIP, a stub reg) answer NULL.
    typedef int (*fn_t)(ggml_backend_t);
    fn_t fn = reinterpret_cast<fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_conv_coopmat_available"));
    return fn != nullptr && fn(backend_) != 0;
}

bool Device::conv_transpose_1d_native() const {
    if (backend_ == nullptr) return false;

    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    if (dev == nullptr) return false;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) return false;

    typedef int (*fn_t)(ggml_backend_t);
    fn_t fn = reinterpret_cast<fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_conv_transpose_1d_available"));
    return fn != nullptr && fn(backend_) != 0;
}

bool Device::conv1d_native() const {
    if (backend_ == nullptr) return false;

    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    if (dev == nullptr) return false;

    // CPU implements GGML_OP_CONV_1D directly (ggml_compute_forward_conv_1d).
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) return true;

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) return false;

    typedef int (*fn_t)(ggml_backend_t);
    fn_t fn = reinterpret_cast<fn_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_conv_1d_available"));
    return fn != nullptr && fn(backend_) != 0;
}

}  // namespace vt
