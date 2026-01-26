#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__global__ void reduceKernel(const int *input, long long *blockSums, int N) {
  int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ long long sdata[BLOCK_SIZE];

  sdata[threadIdx.x] = (globalIdx < N) ? input[globalIdx] : 0;
  __syncthreads();

  // Inter-warp reduction
  for (int stride = blockDim.x / 2; stride > 32; stride >>= 1) {
    if (threadIdx.x < stride)
      sdata[threadIdx.x] += sdata[threadIdx.x + stride];
    __syncthreads();
  }

  // Warp-level reduction
  if (threadIdx.x < 32) {
    sdata[threadIdx.x] += sdata[threadIdx.x + 32];
    sdata[threadIdx.x] += sdata[threadIdx.x + 16];
    sdata[threadIdx.x] += sdata[threadIdx.x + 8];
    sdata[threadIdx.x] += sdata[threadIdx.x + 4];
    sdata[threadIdx.x] += sdata[threadIdx.x + 2];
    sdata[threadIdx.x] += sdata[threadIdx.x + 1];
  }

  if (threadIdx.x == 0)
    blockSums[blockIdx.x] = sdata[0];
}

long long gpuReduceSum(const std::vector<int> &data) {
  int N = data.size();
  if (N == 0)
    return 0;

  int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

  int *d_input = nullptr;
  long long *d_blockSums = nullptr;

  cudaMalloc((void **)&d_input, N * sizeof(int));
  cudaMalloc((void **)&d_blockSums, numBlocks * sizeof(long long));

  cudaMemcpy(d_input, data.data(), N * sizeof(int), cudaMemcpyHostToDevice);

  reduceKernel<<<numBlocks, BLOCK_SIZE>>>(d_input, d_blockSums, N);
  cudaDeviceSynchronize();

  std::vector<long long> h_blockSums(numBlocks);
  cudaMemcpy(h_blockSums.data(), d_blockSums, numBlocks * sizeof(long long),
             cudaMemcpyDeviceToHost);

  long long finalSum = 0;
  for (long long val : h_blockSums)
    finalSum += val;

  cudaFree(d_input);
  cudaFree(d_blockSums);

  return finalSum;
}
