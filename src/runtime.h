#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vt {

class Event;
class Graph;
class PinnedBuffer;
class Runtime;
class Stream;
class Tensor;

// The ggml objects a Device borrows from, refcounted so they cannot be freed while
// anything still points at them.
//
// Why this exists: a Graph stores the handles it takes from a Runtime (the scheduler
// and the backend) as bare pointers, and their owner used to be the Runtime alone.
// That is fine in C++, where locals die in reverse order -- but the objects here are
// usually owned by *Python*, which drops its module globals in an arbitrary order at
// interpreter shutdown. Destroy the Runtime first and a later ~Graph dereferences a
// freed scheduler (use-after-free, segfault, sometimes heap corruption). Moving the
// owned handles into a shared state and having Device hold a share of it makes the
// destruction order irrelevant: whoever still holds a Device keeps them alive.
struct BackendState {
    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    // The graph whose allocation `sched` currently holds. Stored per-scheduler
    // so independent Streams/Runtimes running concurrently never race on it.
    Graph* last_computed = nullptr;

    ~BackendState();
};

// A compute device: a handle to a ggml backend (GPU or CPU). Mirrors torch's
// torch.device. Placement is explicit: a Graph runs its nodes on one Device.
class Device {
public:
    Device() = default;
    // `state` is the Runtime's; pass it unless you own the handles yourself (in
    // which case you also own keeping them alive for as long as this Device lives).
    Device(ggml_backend_t backend, std::string name,
           std::shared_ptr<BackendState> state = nullptr)
        : backend_(backend), name_(std::move(name)), state_(std::move(state)) {}

    ggml_backend_t backend() const { return backend_; }
    const std::string& name() const { return name_; }
    bool defined() const { return backend_ != nullptr; }
    const std::shared_ptr<BackendState>& state() const { return state_; }

    // Hardware compute queue index assigned to this backend (-1 if unknown/CPU),
    // and total compute queues available on this physical device (0 if unknown).
    int queue_index() const;
    int queue_count() const;
    uint64_t graph_cache_hits() const;
    uint64_t graph_cache_captures() const;

    // Where the backend runs its fused 2D conv (GGML_OP_CONV_2D) on matrix cores.
    // That is what decides whether the fused conv beats the im2col one, so callers
    // route on it. Backend-generic: an unknown backend (or a CPU device) answers
    // false, and the fused path must then be treated as the scalar-FMA fallback.
    bool conv_coopmat() const;
    // True where the backend natively implements ConvTranspose1d with the
    // pre-permuted w_perm layout (Vulkan cm1 polyphase kernel). False on CPU/HIP
    // or without the matrix-core path; callers then fall back to the LEGACY
    // mul_mat + col2im_1d composition (kept only for those backends, not default).
    bool conv_transpose_1d_native() const;
    // True where the backend implements the native fused conv1d op
    // (GGML_OP_CONV_1D: Vulkan cm1 shader conv1d.comp, or CPU direct loop).
    // False on CUDA/HIP / non-cm1 Vulkan (and VT_VK_NO_CONV1D=1); callers then
    // fall back to the LEGACY im2col_rafa + mul_mat composition.
    bool conv1d_native() const;

private:
    ggml_backend_t backend_ = nullptr;
    std::string name_;

    // Keeping this alive is the whole point: a Graph/Memory/GgufFile that copies the
    // Device can then outlive the Runtime it was built from.
    std::shared_ptr<BackendState> state_;
};

// A GPU synchronization event (timeline semaphore across streams on Vulkan,
// lightweight VkEvent within the same queue). Reusable across iterations.
class Event {
public:
    Event() = default;
    Event(Event&& other) noexcept
        : ev_(other.ev_), state_(std::move(other.state_)) {
        other.ev_ = nullptr;
    }
    Event& operator=(Event&& other) noexcept {
        if (this != &other) {
            reset();
            ev_ = other.ev_;
            state_ = std::move(other.state_);
            other.ev_ = nullptr;
        }
        return *this;
    }
    ~Event() { reset(); }

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    bool defined() const { return ev_ != nullptr; }
    ggml_backend_event_t raw() const { return ev_; }
    // Block the calling CPU thread until the recorded GPU work completes.
    void synchronize() const;

private:
    friend class Runtime;
    friend class Stream;
    Event(ggml_backend_event_t ev, std::shared_ptr<BackendState> state)
        : ev_(ev), state_(std::move(state)) {}
    void reset();

    ggml_backend_event_t ev_ = nullptr;
    std::shared_ptr<BackendState> state_;
};

// Host-visible pinned staging buffer registered with the GPU backend.
// Passing pointers inside this buffer to Graph::upload_input / read_async enables
// zero-copy direct GPU DMA without intermediate sync_staging memcpy.
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    PinnedBuffer(PinnedBuffer&& other) noexcept
        : buf_(other.buf_), data_(other.data_), size_(other.size_),
          fallback_(std::move(other.fallback_)), state_(std::move(other.state_)) {
        other.buf_ = nullptr;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            buf_ = other.buf_;
            data_ = other.data_;
            size_ = other.size_;
            fallback_ = std::move(other.fallback_);
            state_ = std::move(other.state_);
            other.buf_ = nullptr;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }
    ~PinnedBuffer() { reset(); }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    void* data() const { return data_; }
    size_t size() const { return size_; }
    bool is_pinned() const { return buf_ != nullptr; }

private:
    friend class Runtime;
    friend class Stream;
    PinnedBuffer(ggml_backend_dev_t dev, size_t bytes, std::shared_ptr<BackendState> state);
    void reset();

    ggml_backend_buffer_t buf_ = nullptr;
    void* data_ = nullptr;
    size_t size_ = 0;
    std::vector<uint8_t> fallback_;
    std::shared_ptr<BackendState> state_;
};

// An independent execution stream on the same physical GPU as its parent Runtime.
// Each Stream owns its own ggml backend context (bound to a hardware compute queue
// when the device exposes multiple queues) and its own scheduler, while sharing
// device-resident read-only weights (Memory / GgufFile) with zero duplication.
//
// Thread safety: do not share one Stream or its Graphs concurrently across threads;
// create one Stream per worker thread and share read-only weights across them.
class Stream {
public:
    Stream(Stream&&) noexcept = default;
    Stream& operator=(Stream&&) noexcept = default;
    ~Stream() = default;

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    const char* name() const { return name_.c_str(); }
    ggml_backend_t backend() const { return state_->backend; }
    ggml_backend_sched_t sched() const { return state_->sched; }
    const std::shared_ptr<BackendState>& state() const { return state_; }

    Device gpu() const { return Device(state_->backend, name_, state_); }
    Device cpu() const { return Device(state_->backend_cpu, "cpu", state_); }

    int queue_index() const { return gpu().queue_index(); }
    int queue_count() const { return gpu().queue_count(); }
    uint64_t graph_cache_hits() const { return gpu().graph_cache_hits(); }
    uint64_t graph_cache_captures() const { return gpu().graph_cache_captures(); }
    void synchronize() const;

    Event create_event() const;
    PinnedBuffer alloc_pinned(size_t bytes) const;
    void record_event(Event& ev) const;
    void wait_event(Event& ev) const;
    // Asynchronous GPU-to-GPU tensor copy on this stream (falls back to sync if cross-device).
    void copy_tensor(const Tensor& src, const Tensor& dst) const;
    // Asynchronous GPU-to-GPU byte-range copy (for KV prefix snapshot/restore or slice copy).
    void copy_tensor_bytes(const Tensor& src, size_t src_offset,
                           const Tensor& dst, size_t dst_offset, size_t nbytes) const;

private:
    friend class Runtime;
    Stream(ggml_backend_dev_t gpu_dev, std::string name, int queue_index);

    std::shared_ptr<BackendState> state_;
    ggml_backend_dev_t gpu_dev_ = nullptr;
    std::string name_;
};

// Owns the primary ggml backend and scheduler, and spawns sibling Streams on
// the same physical GPU so concurrent workers can share read-only weights.
class Runtime {
public:
    explicit Runtime(int queue_index = -1);
    ~Runtime() = default;

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    const char* name() const { return name_.c_str(); }
    ggml_backend_t backend() const { return state_->backend; }
    ggml_backend_sched_t sched() const { return state_->sched; }
    const std::shared_ptr<BackendState>& state() const { return state_; }

    Device gpu() const { return Device(state_->backend, name_, state_); }
    Device cpu() const { return Device(state_->backend_cpu, "cpu", state_); }

    // Create a new independent execution stream on the same physical GPU.
    // queue_index < 0 round-robins across the device's hardware compute queues.
    Stream create_stream(int queue_index = -1) const;

    int queue_index() const { return gpu().queue_index(); }
    int queue_count() const { return gpu().queue_count(); }
    uint64_t graph_cache_hits() const { return gpu().graph_cache_hits(); }
    uint64_t graph_cache_captures() const { return gpu().graph_cache_captures(); }
    void synchronize() const;

    Event create_event() const;
    PinnedBuffer alloc_pinned(size_t bytes) const;
    void record_event(Event& ev) const;
    void wait_event(Event& ev) const;
    void copy_tensor(const Tensor& src, const Tensor& dst) const;
    void copy_tensor_bytes(const Tensor& src, size_t src_offset,
                           const Tensor& dst, size_t dst_offset, size_t nbytes) const;

private:
    // Shared with every Device handed out; frees the ggml objects when the last of
    // them (and this Runtime) is gone.
    std::shared_ptr<BackendState> state_;
    ggml_backend_dev_t gpu_dev_ = nullptr;
    std::string name_;
};

}  // namespace vt
