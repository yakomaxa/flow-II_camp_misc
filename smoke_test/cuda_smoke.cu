#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            fprintf(stderr, "%s:%d: %s\n",                    \
                    __FILE__, __LINE__,                       \
                    cudaGetErrorString(err));                 \
            exit(EXIT_FAILURE);                               \
        }                                                     \
    } while (0)

__global__ void smoke_kernel(int* result)
{
    *result = 42;
}

int main()
{
    int driver_version = 0;
    int runtime_version = 0;

    CUDA_CHECK(cudaDriverGetVersion(&driver_version));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));

    printf("Driver API version: %d\n", driver_version);
    printf("Runtime version:    %d\n", runtime_version);

    int device;
    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    printf("GPU: %s\n", prop.name);
    printf("Compute capability: %d.%d\n",
           prop.major, prop.minor);

    int* d_result = nullptr;
    int result = 0;

    CUDA_CHECK(cudaMalloc(&d_result, sizeof(int)));

    smoke_kernel<<<1, 1>>>(d_result);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        &result,
        d_result,
        sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaFree(d_result));

    printf("Result: %d\n", result);
    printf("CUDA smoke test: %s\n",
           result == 42 ? "PASS" : "FAIL");

    return result == 42 ? EXIT_SUCCESS : EXIT_FAILURE;
}
