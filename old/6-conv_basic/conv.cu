#include <cstdio>
#include <map>
#include <ctime>
#include <fstream>
#include <iostream>

using namespace std;

constexpr uint32_t MASK_DIM = 5;

__constant__ float conv_mask[MASK_DIM][MASK_DIM];

__host__ __device__ inline uint32_t conv_output_shape(uint32_t input,
                                                      uint32_t kernel,
                                                      uint32_t padding = 0,
                                                      uint32_t stride = 1) {
  return (input + 2 * padding - kernel) / stride + 1;
};

/**
 * padding 默认上下左右相同填充
 */
__global__ void conv_basic_kernel(float* input, float* output,
                                  uint32_t const inputWidth,
                                  uint32_t const inputHeight,
                                  uint32_t const padding = 0,
                                  uint32_t const stride = 1) {
  uint32_t const outRow = blockDim.y * blockIdx.y + threadIdx.y;
  uint32_t const outCol = blockDim.x * blockIdx.x + threadIdx.x;
  uint32_t const outputWidth =
      conv_output_shape(inputWidth, MASK_DIM, padding, stride);
  uint32_t const outputHeight =
      conv_output_shape(inputHeight, MASK_DIM, padding, stride);

  if (outRow < outputHeight && outCol < outputWidth) {
    float sum = 0.0f;
    for (uint32_t mask_row = 0; mask_row < MASK_DIM; mask_row++) {
      for (uint32_t mask_col = 0; mask_col < MASK_DIM; mask_col++) {
        // 为什么是在outRow上乘stride？
        // 因为padding是虚拟偏移量，减padding是为了找出左上角实际对应的位置
        // 先对outRow*stride算出来当前kernel左上角对应input哪个位置，由于有padding，所以我们需要再减去（只需要减左边和上边的）
        int32_t const input_rowStart = outRow * stride - padding;
        int32_t const input_colStart = outCol * stride - padding;
        int32_t const input_row = input_rowStart + mask_row;
        int32_t const input_col = input_colStart + mask_col;
        if (input_row >= 0 && input_col >= 0 && input_row < inputHeight &&
            input_col < inputWidth) {
          sum += input[input_row * inputWidth + input_col] *
                 conv_mask[mask_row][mask_col];
        }
      }
    }
    output[outRow * outputWidth + outCol] = sum;
  }
};

constexpr uint32_t TILE_DIM = 8;
/**
 * padding 默认上下左右相同填充
 */
__global__ void conv_tile_kernel(float* input, float* output,
                                 uint32_t const inputWidth,
                                 uint32_t const inputHeight,
                                 uint32_t const padding = 0,
                                 uint32_t const stride = 1) {
  uint32_t const inputTileDim = (TILE_DIM - 1) * stride + MASK_DIM;
  extern __shared__ float tile_shared[];
  int32_t const blockOutputRowStart = blockDim.y * blockIdx.y;
  int32_t const blockOutputColStart = blockDim.x * blockIdx.x;
  int32_t const blockInputRowStart = blockOutputRowStart * stride - padding;
  int32_t const blockInputColStart = blockOutputColStart * stride - padding;

  // load data from global mem to shared memory
  for (uint32_t tileRow = threadIdx.y; tileRow < inputTileDim;
       tileRow += blockDim.y) {
    for (uint32_t tileCol = threadIdx.x; tileCol < inputTileDim;
         tileCol += blockDim.x) {
      int32_t const inputRow = blockInputRowStart + tileRow;
      int32_t const inputCol = blockInputColStart + tileCol;
      if (inputRow >= 0 && inputCol >= 0 && inputRow < inputHeight &&
          inputCol < inputWidth) {
        tile_shared[tileRow * inputTileDim + tileCol] =
            input[inputRow * inputWidth + inputCol];
      } else {
        tile_shared[tileRow * inputTileDim + tileCol] = 0.0f;
      }
    }
  }
  __syncthreads();
  uint32_t const outputWidth =
      conv_output_shape(inputWidth, MASK_DIM, padding, stride);
  uint32_t const outputHeight =
      conv_output_shape(inputHeight, MASK_DIM, padding, stride);
  int32_t const outputRow = blockOutputRowStart + threadIdx.y;
  int32_t const outputCol = blockOutputColStart + threadIdx.x;
  
  if (outputRow < outputHeight && outputCol < outputWidth) {
    // compute the output
    float sum = 0.0f;
    int32_t inputTileRowStart = threadIdx.y * stride;
    int32_t inputTileColStart = threadIdx.x * stride;
#pragma unroll
    for (uint32_t maskRow = 0; maskRow < MASK_DIM; maskRow++) {
#pragma unroll
      for (uint32_t maskCol = 0; maskCol < MASK_DIM; maskCol++) {
        sum += conv_mask[maskRow][maskCol] *
               tile_shared[(inputTileRowStart + maskRow) * inputTileDim +
                           inputTileColStart + maskCol];
      }
    }
    output[outputRow * outputWidth + outputCol] = sum;
  }
};

int main() {
  float kernelExecuteSecs;
  cudaEvent_t start_evt, end_evt;
  cudaError_t cuda_err;
  map<int ,int > a;
  uint32_t inputWidth, inputHeight, kernel_width = MASK_DIM,
                                    kernel_height = MASK_DIM;
  uint32_t outputWidth, outputHeight;
  uint32_t padding = 0, stride = 1;
  float *input, *conv, *output;
  float *input_d, *output_d;
  {
    ifstream ifs("inputs.txt");
    ifs >> inputWidth >> inputHeight;
    ifs >> padding >> stride;
  }
  outputWidth = conv_output_shape(inputWidth, kernel_width, padding, stride);
  outputHeight = conv_output_shape(inputHeight, kernel_height, padding, stride);
  input = new float[inputWidth * inputHeight];
  conv = new float[kernel_width * kernel_height];
  output = new float[outputWidth * outputHeight];
  {
    ifstream ifs("inputs.bin", ios_base::binary);
    ifs.read(reinterpret_cast<char*>(input),
             inputWidth * inputHeight * sizeof(float));
    ifs.read(reinterpret_cast<char*>(conv),
             kernel_width * kernel_height * sizeof(float));
  }
  cudaEventCreate(&start_evt);
  cudaEventCreate(&end_evt);
  cudaMalloc(&input_d, sizeof(float) * inputWidth * inputHeight);
  cudaMemcpyToSymbol(conv_mask, conv,
                     kernel_width * kernel_height * sizeof(float));
  cudaMalloc(&output_d, sizeof(float) * outputWidth * outputHeight);
  cudaMemcpy(input_d, input, inputWidth * inputHeight * sizeof(float),
             cudaMemcpyHostToDevice);
  // basic kernel
  dim3 blockSize(32, 32);
  dim3 gridSize((outputWidth + blockSize.x - 1) / blockSize.x,
                (outputHeight + blockSize.y - 1) / blockSize.y);
  cudaEventRecord(start_evt);
  conv_basic_kernel<<<gridSize, blockSize>>>(input_d, output_d, inputWidth,
                                             inputHeight, padding, stride);
  cudaEventRecord(end_evt);
  cudaMemcpy(output, output_d, outputWidth * outputHeight * sizeof(float),
             cudaMemcpyDeviceToHost);
  cuda_err = cudaEventSynchronize(end_evt);
  if (cuda_err != cudaSuccess) {
    printf("conv_basic_kernel Error: %d\n", cuda_err);
  }
  cudaEventElapsedTime(&kernelExecuteSecs, start_evt, end_evt);
  kernelExecuteSecs /= 1000;
  printf("conv_basic_kernel execute time: %f secs\n", kernelExecuteSecs);

  // blockTile optimize kernel
  blockSize = dim3(TILE_DIM, TILE_DIM);
  gridSize = dim3((outputWidth + blockSize.x - 1) / blockSize.x,
                  (outputHeight + blockSize.y - 1) / blockSize.y);
  uint32_t const inputTileDim = stride * (TILE_DIM - 1) + MASK_DIM;
  uint32_t const inputTileSize = sizeof(float) * inputTileDim * inputTileDim;
  cudaMemset(output_d, 0, outputWidth * outputHeight * sizeof(float));
  cudaEventRecord(start_evt);
  conv_tile_kernel<<<gridSize, blockSize, inputTileSize>>>(
      input_d, output_d, inputWidth, inputHeight, padding, stride);
  cudaEventRecord(end_evt);
  cudaEventSynchronize(end_evt);
  cudaEventElapsedTime(&kernelExecuteSecs, start_evt, end_evt);
  kernelExecuteSecs /= 1000;
  printf("conv_tile_kernel execute time: %f\n", kernelExecuteSecs);

  // output result
  {
    ofstream ofs("outputs.txt");
    ofs << outputWidth << " " << outputHeight << std::endl;
  }
  {
    ofstream ofs("outputs.bin", ios_base::binary);
    ofs.write(reinterpret_cast<char*>(output),
              outputWidth * outputHeight * sizeof(float));
  }
  return 0;
}