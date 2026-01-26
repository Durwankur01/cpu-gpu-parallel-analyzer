#include <cuda_runtime.h>
#include <vector>

#define BLOCK_SIZE 256

__global__ void reduceKernel(const int* input,
                             long long* blockSums,
                             int N)
{
    __shared__ long long sdata[BLOCK_SIZE];

    int tid = threadIdx.x;
    int globalIdx = blockIdx.x * blockDim.x + tid;

    // Load global memory into shared memory
    sdata[tid] = (globalIdx < N) ? input[globalIdx] : 0;
    __syncthreads();

    // Tree-based reduction inside a block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }

    // Write one sum per block
    if (tid == 0)
        blockSums[blockIdx.x] = sdata[0];
}

long long gpuReduceSum(const std::vector<int>& data)
{
    int N = data.size();
    if (N == 0) return 0;

    int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    int* d_input;
    long long* d_blockSums;

    cudaMalloc(&d_input, N * sizeof(int));
    cudaMalloc(&d_blockSums, numBlocks * sizeof(long long));

    cudaMemcpy(d_input, data.data(),
               N * sizeof(int),
               cudaMemcpyHostToDevice);

    reduceKernel<<<numBlocks, BLOCK_SIZE>>>(d_input, d_blockSums, N);
    cudaDeviceSynchronize();

    std::vector<long long> h_blockSums(numBlocks);
    cudaMemcpy(h_blockSums.data(), d_blockSums,
               numBlocks * sizeof(long long),
               cudaMemcpyDeviceToHost);

    // Final reduction on CPU
    long long finalSum = 0;
    for (long long v : h_blockSums)
        finalSum += v;

    cudaFree(d_input);
    cudaFree(d_blockSums);

    return finalSum;
}
