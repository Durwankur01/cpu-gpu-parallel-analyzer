#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__global__ void scanKernel(const int *input, long long *output, int N) {
  __shared__ long long sdata[BLOCK_SIZE];

  int tid = threadIdx.x;
  int globalIdx = blockIdx.x * blockDim.x + tid;

  if (globalIdx < N)
    sdata[tid] = input[globalIdx];
  else
    sdata[tid] = 0;

  __syncthreads();

  // Upsweep phase
  for (int stride = 1; stride < blockDim.x; stride <<= 1) {
    int idx = (tid + 1) * stride * 2 - 1;
    if (idx < blockDim.x)
      sdata[idx] += sdata[idx - stride];
    __syncthreads();
  }

  // Downsweep phase
  if (tid == 0)
    sdata[blockDim.x - 1] = 0;

  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    int idx = (tid + 1) * stride * 2 - 1;
    if (idx < blockDim.x) {
      long long temp = sdata[idx - stride];
      sdata[idx - stride] = sdata[idx];
      sdata[idx] += temp;
    }
    __syncthreads();
  }

  // Convert exclusive to inclusive
  if (globalIdx < N)
    output[globalIdx] = sdata[tid] + input[globalIdx];
}
