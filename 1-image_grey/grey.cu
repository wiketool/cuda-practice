#include <fstream>
#include <iostream>

typedef unsigned char color;

__global__ void grey_gpu(color *r, color *g, color *b, color *grey,
                         unsigned int width, unsigned int height) {
  unsigned int row = blockDim.y * blockIdx.y + threadIdx.y;
  unsigned int col = blockDim.x * blockIdx.x + threadIdx.x;
  unsigned int idx = row * width + col;
  if (row < height && col < width) {
    grey[idx] = r[idx] * 3 / 10 + g[idx] * 6 / 10 + b[idx] * 1 / 10;
  }
}

int main() {
  unsigned int width, height;
  color *r, *g, *b, *grey;
  color *r_d, *g_d, *b_d, *grey_d;

  std::ifstream ifs("output.txt");
  ifs >> width >> height;
  r = new color[width * height];
  g = new color[width * height];
  b = new color[width * height];
  grey = new color[width * height];
  unsigned int tmp;
  for (unsigned int i = 0; i < width * height; i++) {
    ifs >> tmp;
    r[i] = static_cast<color>(tmp);
  }
  for (unsigned int i = 0; i < width * height; i++) {
    ifs >> tmp;
    g[i] = static_cast<color>(tmp);
  }
  for (unsigned int i = 0; i < width * height; i++) {
    ifs >> tmp;
    b[i] = static_cast<color>(tmp);
  }
  ifs.close();
  cudaMalloc(&r_d, width * height * sizeof(color));
  cudaMalloc(&g_d, width * height * sizeof(color));
  cudaMalloc(&b_d, width * height * sizeof(color));
  cudaMalloc(&grey_d, width * height * sizeof(color));
  cudaMemcpy(r_d, r, width * height * sizeof(color), cudaMemcpyHostToDevice);
  cudaMemcpy(g_d, g, width * height * sizeof(color), cudaMemcpyHostToDevice);
  cudaMemcpy(b_d, b, width * height * sizeof(color), cudaMemcpyHostToDevice);

  dim3 numThreadPerBlock(32, 32);
  dim3 numBlocks((width + numThreadPerBlock.x - 1) / numThreadPerBlock.x,
                 (height + numThreadPerBlock.y - 1) / numThreadPerBlock.y);
  cudaDeviceSynchronize();
  grey_gpu<<<numBlocks, numThreadPerBlock>>>(r_d, g_d, b_d, grey_d, width,
                                             height);
  cudaDeviceSynchronize();
  cudaMemcpy(grey, grey_d, width * height * sizeof(color),
             cudaMemcpyDeviceToHost);
  std::ofstream ofs("process.txt");
  ofs << (int)width << " " << (int)height << std::endl;
  for (unsigned int i = 0; i < width * height; i++) {
    ofs << (int)grey[i] << " ";
  }
  ofs << std::endl;
  ofs.close();
  return 0;
}