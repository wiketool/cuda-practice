#include "ops/dotprod.h"

#include <cstdint>
#include <cstdio>

namespace ops {

__device__ float dot_prod_reduce_sum_f32_warp_kernel(float val) {
#pragma unroll
  for (uint32_t stride = 16; stride >= 1; stride >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, stride);
  }
  return val;
}

__global__ void dot_prod_f32_kernel(float* a, float* b, float* out, int size) {
  __shared__ float s_warp_sum[32];
  const uint32_t tid = threadIdx.x;
  float sum = 0.0f;
  for (uint32_t idx = blockDim.x * blockIdx.x + tid; idx < size;
       idx += gridDim.x * blockDim.x) {
    sum += a[idx] * b[idx];
  }
  //   进行warp级别规约
  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t land_id = threadIdx.x % 32;
  const uint32_t num_warps = (blockDim.x + 31) / 32;
  sum = dot_prod_reduce_sum_f32_warp_kernel(sum);
  if (land_id == 0) {
    s_warp_sum[warp_id] = sum;
  }
  __syncthreads();
  if (warp_id == 0) {
    sum = land_id < num_warps ? s_warp_sum[land_id] : 0.0f;
    sum = dot_prod_reduce_sum_f32_warp_kernel(sum);
  }
  if (tid == 0) {
    atomicAdd(out, sum);
  }
}

template <const int NUM_THREADS>
void dot_prod_f32(float* a, float* b, float* out, int size) {
  int device;
  cudaGetDevice(&device);
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, device);
  uint32_t stream_precessors = prop.multiProcessorCount;
  dim3 block_dim{NUM_THREADS};
  dim3 grid_dim{stream_precessors * 2};
  printf("block_dim: %d, grid_dim: %d\n", block_dim.x, grid_dim.x);
  dot_prod_f32_kernel<<<grid_dim, block_dim>>>(a, b, out, size);
}

template void dot_prod_f32<256>(float* a, float* b, float* out, int size);

}  // namespace ops
