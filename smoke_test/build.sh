nvcc -std=c++17 -O2 -lineinfo \
    -gencode arch=compute_86,code=sm_86 \
    cuda_smoke.cu -o cuda_smoke

./cuda_smoke
