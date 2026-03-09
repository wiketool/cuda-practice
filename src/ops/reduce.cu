#include "common/cuda_check.h"
#include "ops/reduce.h"

namespace ops {

// warp内线程利用率低
__global__ void reduce_sum_f32_naive_kernel(float* input, float* output,
                                            int size) {
  const uint32_t tid = threadIdx.x;
  const uint32_t offset = blockDim.x * blockIdx.x * 2;
  for (uint32_t stride = 1; stride <= (blockDim.x); stride <<= 1) {
    if (tid % stride == 0 && (offset + tid * 2 + stride) < size) {
      input[offset + tid * 2] += input[offset + tid * 2 + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    output[blockIdx.x] = input[offset + tid];
  }
}

// 让active的线程始终连续
__global__ void reduce_sum_f32_v2_kernel(float* input, float* output,
                                         int size) {
  const uint32_t tid = threadIdx.x;
  const uint32_t offset = blockDim.x * blockIdx.x * 2;
  for (uint32_t stride = blockDim.x; stride >= 1; stride >>= 1) {
    if (tid < stride && (offset + tid + stride) < size) {
      input[offset + tid] += input[offset + tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    output[blockIdx.x] = input[offset + tid];
  }
}

// 函数假设NUM_THREADS至少为64，方便last warp展开
__global__ void reduce_sum_f32_v3_kernel(float* input, float* output,
                                         int size) {
  const uint32_t tid = threadIdx.x;
  const uint32_t offset = blockDim.x * blockIdx.x * 2;
  for (uint32_t stride = blockDim.x; stride > 32; stride >>= 1) {
    if (tid < stride && (offset + tid + stride) < size) {
      input[offset + tid] += input[offset + tid + stride];
    }
    __syncthreads();
  }
  if (tid < 32) {
    for (uint32_t stride = 32; stride >= 1; stride >>= 1) {
      if (tid < stride && (offset + tid + stride) < size) {
        input[offset + tid] += input[offset + tid + stride];
      }
    }
  }
  if (tid == 0) {
    output[blockIdx.x] = input[offset + tid];
  }
}

// 函数假设NUM_THREADS至少为64，方便last warp展开
template <const int NUM_THREADS>
__global__ void reduce_sum_f32_v4_kernel(float* input, float* output,
                                         int size) {
  __shared__ float s_input[NUM_THREADS];
  const uint32_t tid = threadIdx.x;
  const uint32_t offset = blockDim.x * blockIdx.x * 2;
  if (offset + tid < size) {
    s_input[tid] = input[offset + tid];
  } else {
    s_input[tid] = 0.0f;
  }
  if (offset + tid + NUM_THREADS < size) {
    s_input[tid] += input[offset + tid + NUM_THREADS];
  }
  __syncthreads();
  for (uint32_t stride = blockDim.x / 2; stride > 32; stride >>= 1) {
    if (tid < stride) {
      s_input[tid] += s_input[tid + stride];
    }
    __syncthreads();
  }
  if (tid < 32) {
#pragma unroll
    for (uint32_t stride = 32; stride >= 1; stride >>= 1) {
      if (tid < stride) {
        // 这行必须有，不然寄存器缓存会导致结果错掉
        volatile float* ptr = reinterpret_cast<volatile float*>(s_input);
        ptr[tid] += ptr[tid + stride];
      }
    }
    /*  另一种写法
        s_input[tid] += s_input[tid + 32];
        float val = s_input[tid];
    #pragma unroll
        for (uint32_t stride = 16; stride >= 1; stride >>= 1) {
          val += __shfl_xor_sync(0xffffffff, val, stride);
        }
        s_input[tid] = val;
    */
  }
  if (tid == 0) {
    output[blockIdx.x] = s_input[tid];
  }
}

__device__ float reduce_sum_f32_warp_kernel(float val) {
#pragma unroll
  for (uint32_t stride = 16; stride >= 1; stride >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, stride);
  }
  return val;
}

// 如果还要优化，还可以在最外面套一个grid_stride
__global__ void reduce_sum_f32_v5_kernel(float* input, float* output,
                                         int size) {
  __shared__ float s_warp_sum[32];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;
  const uint32_t offset = blockDim.x * blockIdx.x * 2;
  const uint32_t num_warps = (blockDim.x + 31) / 32;

  float reg_sum = 0;
#pragma unroll
  for (uint32_t i = 0; i < 2; i++) {
    const uint32_t idx = offset + blockDim.x * i + tid;
    if (idx < size) {
      reg_sum += input[idx];
    }
  }
  reg_sum = reduce_sum_f32_warp_kernel(reg_sum);
  if (lane_id == 0) {
    s_warp_sum[warp_id] = reg_sum;
  }
  __syncthreads();
  if (warp_id == 0) {
    if (lane_id < num_warps) {
      reg_sum = s_warp_sum[lane_id];
    } else {
      reg_sum = 0;
    }
    reg_sum = reduce_sum_f32_warp_kernel(reg_sum);
  }
  if (tid == 0) {
    output[blockIdx.x] = reg_sum;
  }
}

template <const int NUM_THREADS>
void reduce_sum_f32_common(float* input, float* output, int size,
                           KernelPtr func) {
  dim3 block_dim{NUM_THREADS};
  const uint32_t first_grid = (size + block_dim.x * 2 - 1) / (block_dim.x * 2);
  float* input_d = input;
  float* output_d = nullptr;
  float* tmp_d = nullptr;
  printf("Malloc %ld and %ld bytes\n", first_grid * sizeof(float),
         first_grid * sizeof(float));
  CUDA_CHECK(cudaMalloc(&output_d, first_grid * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&tmp_d, first_grid * sizeof(float)));
  while (true) {
    dim3 grid_dim{(size + block_dim.x * 2 - 1) / (block_dim.x * 2)};
    func<<<grid_dim, block_dim>>>(input_d, output_d, size);
    CUDA_CHECK(cudaGetLastError());
    printf("grid_dim:%d  elements: %d\n", grid_dim.x, size);
    if (grid_dim.x == 1) {
      break;
    }
    cudaMemcpy(tmp_d, output_d, grid_dim.x * sizeof(float),
               cudaMemcpyDeviceToDevice);
    input_d = tmp_d;
    size = grid_dim.x;
  }
  cudaMemcpy(output, output_d, sizeof(float), cudaMemcpyDeviceToDevice);
  cudaFree(output_d);
  cudaFree(tmp_d);
};

template <const int NUM_THREADS>
void reduce_sum_f32_naive(float* input, float* output, int size) {
  reduce_sum_f32_common<NUM_THREADS>(input, output, size,
                                     reduce_sum_f32_naive_kernel);
};

template <const int NUM_THREADS>
void reduce_sum_f32_v2(float* input, float* output, int size) {
  reduce_sum_f32_common<NUM_THREADS>(input, output, size,
                                     reduce_sum_f32_v2_kernel);
};

template <const int NUM_THREADS>
void reduce_sum_f32_v3(float* input, float* output, int size) {
  reduce_sum_f32_common<NUM_THREADS>(input, output, size,
                                     reduce_sum_f32_v3_kernel);
};

template <const int NUM_THREADS>
void reduce_sum_f32_v4(float* input, float* output, int size) {
  KernelPtr func = reduce_sum_f32_v4_kernel<NUM_THREADS>;
  reduce_sum_f32_common<NUM_THREADS>(input, output, size, func);
};

template <const int NUM_THREADS>
void reduce_sum_f32_v5(float* input, float* output, int size) {
  KernelPtr func = reduce_sum_f32_v5_kernel;
  reduce_sum_f32_common<NUM_THREADS>(input, output, size, func);
};

template void reduce_sum_f32_naive<256>(float* input, float* output, int size);
template void reduce_sum_f32_v2<256>(float* input, float* output, int size);
template void reduce_sum_f32_v3<256>(float* input, float* output, int size);
template void reduce_sum_f32_v4<256>(float* input, float* output, int size);
template void reduce_sum_f32_v5<256>(float* input, float* output, int size);
}  // namespace ops
