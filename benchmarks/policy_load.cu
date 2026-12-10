#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace {
constexpr int kWidth = 1024;
struct Policy {
    cublasHandle_t blas{};
    cudaStream_t stream{};
    void *a{}, *b{}, *c{};
    ~Policy() {
        if (blas) cublasDestroy(blas);
        if (a) cudaFree(a);
        if (b) cudaFree(b);
        if (c) cudaFree(c);
        if (stream) cudaStreamDestroy(stream);
    }
};
}
extern "C" Policy* policy_create(int choose_high_priority) {
    auto* p = new Policy;
    const int elements = kWidth * kWidth;
    int lowest = 0, highest = 0;
    if (cudaDeviceGetStreamPriorityRange(&lowest, &highest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&p->stream, cudaStreamNonBlocking,
                                     choose_high_priority ? highest : 0) != cudaSuccess ||
        cublasCreate(&p->blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(p->blas, p->stream) != CUBLAS_STATUS_SUCCESS ||
        cudaMalloc(&p->a, elements * 2) != cudaSuccess ||
        cudaMalloc(&p->b, elements * 2) != cudaSuccess ||
        cudaMalloc(&p->c, elements * 4) != cudaSuccess ||
        cudaMemsetAsync(p->a, 0, elements * 2, p->stream) != cudaSuccess ||
        cudaMemsetAsync(p->b, 0, elements * 2, p->stream) != cudaSuccess ||
        cudaStreamSynchronize(p->stream) != cudaSuccess) {
        delete p;
        return nullptr;
    }
    return p;
}
extern "C" int policy_run(Policy* p) {
    constexpr float alpha = 1.0f, beta = 0.0f;
    for (int layer = 0; layer < 6; ++layer) {
        if (cublasGemmEx(p->blas, CUBLAS_OP_N, CUBLAS_OP_N, kWidth, kWidth, kWidth,
                         &alpha, p->a, CUDA_R_16F, kWidth, p->b, CUDA_R_16F, kWidth,
                         &beta, p->c, CUDA_R_32F, kWidth, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return 1;
        }
    }
    return cudaStreamSynchronize(p->stream) == cudaSuccess ? 0 : 2;
}
extern "C" void policy_destroy(Policy* p) { delete p; }
