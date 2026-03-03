#include <fstream>
#include <iostream>

typedef unsigned char color;

__global__ void blur_gpu(color *input, color *output, unsigned int width,
                         unsigned int height) {
  // TODO: 可以用sharedmem优化
  int row = blockDim.y * blockIdx.y + threadIdx.y;
  int col = blockDim.x * blockIdx.x + threadIdx.x;
  unsigned int idx = row * width + col;

  unsigned int cnt = 0;
  unsigned int acc = 0;
  if (row < height && col < width) {
    for (int i = row - 1; i <= row + 1; i++) {
      for (int j = col - 1; j <= col + 1; j++) {
        if (i >= 0 && j >= 0 && i < height && j < width) {
          acc += input[i * width + j];
          cnt += 1;
        }
      }
    }
    output[idx] = acc / cnt;
  }
}

int main() {
  unsigned int width, height;
  color *input, *output;
  color *input_d, *output_d;

  std::ifstream ifs("output.txt");
  ifs >> width >> height;
  input = new color[width * height];
  output = new color[width * height];
  unsigned int tmp;
  for (unsigned int i = 0; i < width * height; i++) {
    ifs >> tmp;
    input[i] = static_cast<color>(tmp);
  }
  ifs.close();
  cudaMalloc(&input_d, width * height * sizeof(color));
  cudaMalloc(&output_d, width * height * sizeof(color));
  cudaMemcpy(input_d, input, width * height * sizeof(color),
             cudaMemcpyHostToDevice);

  dim3 numThreadPerBlock(32, 32);
  dim3 numBlocks((width + numThreadPerBlock.x - 1) / numThreadPerBlock.x,
                 (height + numThreadPerBlock.y - 1) / numThreadPerBlock.y);
  cudaDeviceSynchronize();
  blur_gpu<<<numBlocks, numThreadPerBlock>>>(input_d, output_d, width, height);
  cudaDeviceSynchronize();
  cudaMemcpy(output, output_d, width * height * sizeof(color),
             cudaMemcpyDeviceToHost);
  std::ofstream ofs("process.txt");
  ofs << (int)width << " " << (int)height << std::endl;
  for (unsigned int i = 0; i < width * height; i++) {
    ofs << (int)output[i] << " ";
  }
  ofs << std::endl;
  ofs.close();
  return 0;
}