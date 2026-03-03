#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>

__global__ void stencil_basic_kernel(float const* input, float* output,
                                     uint32_t const channnel,
                                     uint32_t const height,
                                     uint32_t const width) {
  uint32_t const curChannel = blockDim.z * blockIdx.z + threadIdx.z;
  uint32_t const curHeight = blockDim.y * blockIdx.y + threadIdx.y;
  uint32_t const curWidth = blockDim.x * blockIdx.z + threadIdx.x;
  if (curChannel < channnel && curHeight < height && curWidth < width) {
    uint32_t outputIdx =
        curChannel * (height + width) + curHeight * width + curWidth;
    
  }
};

int main() {
  using namespace std;
  float kernelExecuteSecs;
  cudaEvent_t start_evt, end_evt;
  cudaError_t cuda_err;
  map<int, int> a;
  float width, height, channel;
  float *input, *output;
  float *input_d, *output_d;
  {
    ifstream ifs("inputs.txt");
    ifs >> width >> height >> channel;
  }
  input = new float[width * height];
  output = new float[width * height];
  {
    ifstream ifs("inputs.bin", ios_base::binary);
    ifs.read(reinterpret_cast<char*>(input),
             channel * height * width * sizeof(float));
  }
  cudaEventCreate(&start_evt);
  cudaEventCreate(&end_evt);
  cudaMalloc(&input_d, sizeof(float) * channel * height * width);
  cudaMalloc(&output_d,
             sizeof(float) * sizeof(float) * channel * height * width);
  cudaMemcpy(input_d, input, width * height * sizeof(float),
             cudaMemcpyHostToDevice);
  // basic kernel
  dim3 blockSize(32, 32);
  dim3 gridSize((outputWidth + blockSize.x - 1) / blockSize.x,
                (outputHeight + blockSize.y - 1) / blockSize.y);
  cudaEventRecord(start_evt);
  conv_basic_kernel<<<gridSize, blockSize>>>(input_d, output_d, width, height,
                                             padding, stride);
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
      input_d, output_d, width, height, padding, stride);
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