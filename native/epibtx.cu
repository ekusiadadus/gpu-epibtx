#include <cuda_runtime.h>

#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>

#include "problem.cuh"
#include "candidates.cuh"
#include "search.cuh"

namespace {

thread_local char last_error[512] = {};

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

template <typename T>
class DeviceBuffer {
public:
    ~DeviceBuffer() {
        if (ptr_) {
            cudaFree(ptr_);
        }
    }

    T* resize(size_t count) {
        if (count > capacity_) {
            if (ptr_) {
                check(cudaFree(ptr_), "cudaFree");
                ptr_ = nullptr;
                capacity_ = 0;
            }
            check(cudaMalloc(&ptr_, count * sizeof(T)), "cudaMalloc");
            capacity_ = count;
        }
        return ptr_;
    }

    const T* upload(const T* src, size_t count, cudaStream_t stream) {
        T* dst = resize(count);
        if (count > 0) {
            check(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyHostToDevice, stream),
                  "upload");
        }
        return dst;
    }

    T* reset(size_t count, int byte, cudaStream_t stream) {
        T* dst = resize(count);
        check(cudaMemsetAsync(dst, byte, count * sizeof(T), stream), "reset");
        return dst;
    }

private:
    T* ptr_ = nullptr;
    size_t capacity_ = 0;
};

struct Parameters {
    int agents;
    int ops;
    int depth;
    int cells;
    int slots;
    int guided;
    int op_inherit;
    int wait_retry_passes;
    int revisit;
    double inherit_bonus;
};

struct Workspace {
    explicit Workspace(int ordinal) : device(ordinal) {
        check(cudaSetDevice(device), "cudaSetDevice");
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
        device_name = props.name;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    }

    ~Workspace() {
        cudaSetDevice(device);
        cudaStreamDestroy(stream);
    }

    void prepare(const Parameters& cfg, const Agent* agents, const Node* nodes,
                 const int* actions, const int* locks, const int* exclusive,
                 const double* hm, size_t hm_count, const int* order) {
        const size_t pairs = static_cast<size_t>(cfg.agents) * cfg.ops;
        p = {cfg.agents, cfg.ops, cfg.depth, cfg.cells, cfg.slots,
             cfg.guided, cfg.op_inherit, cfg.wait_retry_passes, cfg.revisit,
             cfg.inherit_bonus,
             d_agents.upload(agents, cfg.agents, stream),
             d_nodes.upload(nodes, static_cast<size_t>(cfg.cells) * 4, stream),
             d_actions.upload(actions, static_cast<size_t>(cfg.ops) * cfg.depth, stream),
             d_locks.upload(locks, static_cast<size_t>(cfg.agents) * cfg.depth, stream),
             d_exclusive.upload(exclusive, cfg.cells, stream),
             d_hm.upload(hm, hm_count, stream),
             d_order.upload(order, cfg.agents, stream)};
        prepared = {key_count.resize(pairs), keys.resize(pairs * 5 * p.depth),
                    biased.resize(pairs), unbiased.resize(pairs),
                    {candidate_counts[0].resize(p.agents), candidate_counts[1].resize(p.agents)},
                    {candidates[0].resize(pairs), candidates[1].resize(pairs)}};
        m = {owners.reset(p.slots, -1, stream), des.reset(p.agents, 0, stream),
             skipped.reset(p.agents, 0, stream), visited.reset(p.agents, 0, stream),
             visited_num.reset(p.agents, 0, stream), current.reset(p.agents, 0, stream),
             stack.resize(p.agents), visit_id.reset(1, 0, stream),
             stats.reset(1, 0, stream)};
        prepare_candidates(p, prepared, stream);
        check(cudaGetLastError(), "prepare_candidates launch");
        check(cudaStreamSynchronize(stream), "prepare_candidates");
    }

    void collect(int* output, SearchStats* result) const {
        check(cudaGetLastError(), "EPiBTx search launch");
        check(cudaMemcpyAsync(output, m.des, p.agents * sizeof(int),
                              cudaMemcpyDeviceToHost, stream), "download horizons");
        check(cudaMemcpyAsync(result, m.stats, sizeof(*result), cudaMemcpyDeviceToHost, stream),
              "download search stats");
        check(cudaStreamSynchronize(stream), "EPiBTx search");
        if (result->error) {
            throw std::runtime_error(result->error == 1 ? "EPiBTx reservation already owned"
                                                       : "EPiBTx reservation owner mismatch");
        }
    }

    int device;
    std::string device_name;
    cudaStream_t stream{};
    Problem p{};
    Prepared prepared{};
    SearchMemory m{};
    DeviceBuffer<Agent> d_agents;
    DeviceBuffer<Node> d_nodes;
    DeviceBuffer<double> d_hm, biased, unbiased;
    DeviceBuffer<int> d_actions, d_locks, d_exclusive, d_order, sweep_order;
    DeviceBuffer<int> key_count, keys, candidate_counts[2], candidates[2];
    DeviceBuffer<int> owners, des, skipped, visited, visited_num, current, visit_id;
    DeviceBuffer<Frame> stack;
    DeviceBuffer<SearchStats> stats;
};

template <typename Action>
int invoke(Workspace* w, Action action) {
    try {
        check(cudaSetDevice(w->device), "cudaSetDevice");
        action();
        return 0;
    } catch (const std::exception& error) {
        // Any queued copies must stop using the caller's buffers before return.
        cudaStreamSynchronize(w->stream);
        std::snprintf(last_error, sizeof(last_error), "%s", error.what());
        return -1;
    }
}

} // namespace

extern "C" {

const char* epibtx_cuda_error() {
    return last_error;
}

Workspace* epibtx_cuda_create(int ordinal) {
    try {
        return new Workspace(ordinal);
    } catch (const std::exception& error) {
        std::snprintf(last_error, sizeof(last_error), "%s", error.what());
        return nullptr;
    }
}

void epibtx_cuda_destroy(Workspace* workspace) {
    delete workspace;
}

const char* epibtx_cuda_device(const Workspace* workspace) {
    return workspace->device_name.c_str();
}

int epibtx_cuda_prepare(Workspace* w, const Parameters* cfg, const Agent* agents,
                        const Node* nodes, const int* actions, const int* locks,
                        const int* exclusive, const double* hm, size_t hm_count,
                        const int* order) {
    return invoke(w, [&] {
        w->prepare(*cfg, agents, nodes, actions, locks, exclusive, hm, hm_count, order);
    });
}

int epibtx_cuda_construct(Workspace* w, int initial, unsigned long long budget,
                          int* output, SearchStats* result) {
    return invoke(w, [&] {
        construct_kernel<<<1, 32, 0, w->stream>>>(w->p, w->prepared, w->m,
                                                initial ? 0 : 1, initial, budget);
        w->collect(output, result);
    });
}

int epibtx_cuda_sweep(Workspace* w, const int* order, unsigned long long budget,
                      int* output, SearchStats* result) {
    return invoke(w, [&] {
        const int* device_order = w->sweep_order.upload(order, w->p.agents, w->stream);
        sweep_kernel<<<1, 32, 0, w->stream>>>(w->p, w->prepared, w->m, device_order, budget);
        w->collect(output, result);
    });
}

} // extern "C"
