// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace panel_test {
inline void require(bool value, const char *why) {
  if (!value)
    throw std::runtime_error(why);
}
inline void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

template <class T> struct Memory {
  T *p;
  std::vector<T> h;
  explicit Memory(std::size_t n) : h(n) {
    check(cudaMalloc(&p, n * sizeof(T)));
  }
  Memory(const Memory &) = delete;
  Memory &operator=(const Memory &) = delete;
  ~Memory() { cudaFree(p); }
  void put() {
    check(
        cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  void get() {
    check(
        cudaMemcpy(h.data(), p, h.size() * sizeof(T), cudaMemcpyDeviceToHost));
  }
};
} // namespace panel_test
