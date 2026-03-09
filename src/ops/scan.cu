#include "common/cuda_check.h"
#include "ops/scan.h"

namespace ops {
__global__ void block_add_f32_kernel(float* input, float* block_sums,
                                     uint32_t size) {
  const uint32_t tid = threadIdx.x;
  const uint32_t offset = blockDim.x * blockIdx.x;
  const uint32_t block_idx = blockIdx.x;

  if (tid + offset < size && block_idx > 0) {
    input[tid + offset] += block_sums[block_idx - 1];
  }
}

__device__ float scan_hillis_f32_warp(float val, const uint32_t lane_id) {
#pragma unroll
  for (uint32_t stride = 1; stride <= 16; stride <<= 1) {
    float n = __shfl_up_sync(0xffffffff, val, stride);
    if (lane_id >= stride) {
      val += n;
    }
  }
  return val;
};

template <const uint32_t NUM_THREADS>
__global__ void scan_hillis_f32_kernel(float* input, float* block_sums,
                                       uint32_t size) {
  __shared__ float s_warp_scan[32];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / 32;
  const uint32_t lane_id = tid % 32;
  const uint32_t num_warps = (blockDim.x + 31) / 32;
  const uint32_t offset = blockDim.x * blockIdx.x;
  // load from global
  float reg_sum = (offset + tid) < size ? input[offset + tid] : 0.0f;
  reg_sum = scan_hillis_f32_warp(reg_sum, lane_id);
  if (lane_id == 31) {
    s_warp_scan[warp_id] = reg_sum;
  }
  __syncthreads();
  if (warp_id == 0) {
    float reg_warp_sum;
    reg_warp_sum = (lane_id < num_warps) ? s_warp_scan[lane_id] : 0.0f;
    reg_warp_sum = scan_hillis_f32_warp(reg_warp_sum, lane_id);
    s_warp_scan[lane_id] = reg_warp_sum;
  }
  __syncthreads();
  if (warp_id > 0) {
    reg_sum += s_warp_scan[warp_id - 1];
  }
  if (offset + tid < size) {
    input[offset + tid] = reg_sum;
  }
  if (tid == blockDim.x - 1) {
    block_sums[blockIdx.x] = reg_sum;
  }
}

template <const uint32_t NUM_THREADS>
void scan_hillis_inclusive_f32(float* input, uint32_t size) {
  dim3 block_dim{NUM_THREADS};
  dim3 grid_dim{(size + block_dim.x - 1) / block_dim.x};
  float* block_sums;
  cudaMalloc(&block_sums, grid_dim.x * sizeof(float));
  scan_hillis_f32_kernel<NUM_THREADS>
      <<<grid_dim, block_dim>>>(input, block_sums, size);
  printf("grid_dim.x: %d block_dim: %d\n", grid_dim.x, block_dim.x);
  if (grid_dim.x > 1) {
    scan_hillis_inclusive_f32<NUM_THREADS>(block_sums, grid_dim.x);
    block_add_f32_kernel<<<grid_dim, block_dim>>>(input, block_sums, size);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFree(block_sums));
};

template void scan_hillis_inclusive_f32<256>(float* input, uint32_t size);
}  // namespace ops