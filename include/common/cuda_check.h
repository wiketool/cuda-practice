#pragma once

#include <cstdlib>
#include <iostream>

#include "cuda_runtime.h"

#define CUDA_CHECK(call)                                                 \
  do {                                                                   \
    const cudaError_t err__ = (call);                                    \
    if (err__ != cudaSuccess) {                                          \
      std::cerr << "CUDA error: " << cudaGetErrorString(err__) << " ("   \
                << static_cast<int>(err__) << ") at " << __FILE__ << ':' \
                << __LINE__ << std::endl;                                \
      std::exit(EXIT_FAILURE);                                           \
    }                                                                    \
  } while (0)
