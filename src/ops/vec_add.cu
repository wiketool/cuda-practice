#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "common/cuda_check.h"
#include "ops/vec_add.h"

namespace ops {

__global__ void vec_add_basic_kernel(float* a, float* b, float* c,
                                     std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                          static_cast<std::size_t>(threadIdx.x);
  if (idx < n) {
    c[idx] = a[idx] + b[idx];
  }
}
template <const int BLOCKDIM>
void vec_add_f32_v1(float* d_a, float* d_b, float* d_c, std::size_t n) {
  if (n == 0) {
    return;
  }
  dim3 block_dim{BLOCKDIM};
  dim3 grid_dim{((uint32_t)n + block_dim.x - 1) / block_dim.x};
  vec_add_basic_kernel<<<grid_dim, block_dim>>>(d_a, d_b, d_c, n);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void vec_add_f32x4_kernel(float* a_d, float* b_d, float* c_d,
                                          std::size_t n) {
  uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
  uint32_t idx = tid << 2;
  if (idx < n) {
    float4 a_f4 = reinterpret_cast<float4*>(a_d + idx)[0];
    float4 b_f4 = reinterpret_cast<float4*>(b_d + idx)[0];
    float4 c_f4;
    c_f4.x = a_f4.x + b_f4.x;
    c_f4.y = a_f4.y + b_f4.y;
    c_f4.z = a_f4.z + b_f4.z;
    c_f4.w = a_f4.w + b_f4.w;
    reinterpret_cast<float4*>(c_d + idx)[0] = c_f4;
  }
}

template <const int BLOCKDIM>
void vec_add_f32_v2(float* d_a, float* d_b, float* d_c, std::size_t n) {
  if (n == 0) {
    return;
  }
  if ((n & 3) != 0) {
    throw std::runtime_error("n必须是4的倍数");
  }
  dim3 block_dim{BLOCKDIM};
  dim3 grid_dim{((uint32_t)(n >> 2) + block_dim.x - 1) / block_dim.x};
  vec_add_f32x4_kernel<<<grid_dim, block_dim>>>(d_a, d_b, d_c, n);
  CUDA_CHECK(cudaGetLastError());
}

template void vec_add_f32_v1<128>(float* d_a, float* d_b, float* d_c, std::size_t n);
template void vec_add_f32_v2<128>(float* d_a, float* d_b, float* d_c, std::size_t n);

}  // namespace ops
