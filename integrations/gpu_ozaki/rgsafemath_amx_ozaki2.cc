// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
//
// The INT8 product with Intel AMX (tdpbssd), with the bits of the GPU program.
//
//   g++ -O3 -std=c++17 -fopenmp -march=sapphirerapids -ffp-contract=off \
//       rgsafemath_amx_ozaki2.cc -o rgsafemath_amx_ozaki2

#include <sys/syscall.h>
#include <unistd.h>

#include "rgsafemath_ozaki2_cpu.hpp"

namespace {

// Linux hands out the tile registers on request, for all threads of the process.
bool request_tiles() {
  constexpr int kRequestPermission = 0x1023;  // ARCH_REQ_XCOMP_PERM
  constexpr int kTileData = 18;               // XFEATURE_XTILEDATA
  return syscall(SYS_arch_prctl, kRequestPermission, kTileData) == 0;
}

// Palette 1: eight tiles of 16 rows of 64 bytes.
struct alignas(64) TileConfig {
  uint8_t palette = 1;
  uint8_t start_row = 0;
  uint8_t reserved[14] = {};
  uint16_t bytes[16] = {64, 64, 64, 64, 64, 64, 64, 64};
  uint8_t rows[16] = {16, 16, 16, 16, 16, 16, 16, 16};
};
const TileConfig kTiles;

struct Amx {
  static constexpr int kPanel = 16;
  static constexpr int kFlip = 0;

  // 32 x 32 entries at a time: sums in tiles 0 to 3, A in 4 and 5, B in 6 and 7.
  static void product(const int8_t *A, const int8_t *B, int32_t *C, int order) {
    const size_t N = static_cast<size_t>(order);
    const size_t row = N * sizeof(int32_t);
#pragma omp parallel
    {
      _tile_loadconfig(&kTiles);
#pragma omp for schedule(static) collapse(2)
      for (int j = 0; j < order; j += 32) {
        for (int i = 0; i < order; i += 32) {
          const int8_t *a = A + i * N;
          const int8_t *b = B + j * N;
          int32_t *c = C + i * N + j;
          _tile_zero(0);
          _tile_zero(1);
          _tile_zero(2);
          _tile_zero(3);
          for (size_t k = 0; k < N; k += 64) {
            _tile_loadd(4, a + k, N);
            _tile_loadd(5, a + 16 * N + k, N);
            _tile_loadd(6, b + kPanel * k, 64);
            _tile_loadd(7, b + kPanel * (N + k), 64);
            _tile_dpbssd(0, 4, 6);
            _tile_dpbssd(1, 4, 7);
            _tile_dpbssd(2, 5, 6);
            _tile_dpbssd(3, 5, 7);
          }
          _tile_stored(0, c, row);
          _tile_stored(1, c + 16, row);
          _tile_stored(2, c + 16 * N, row);
          _tile_stored(3, c + 16 * N + 16, row);
        }
      }
      _tile_release();
    }
  }
};

}  // namespace

int main() {
  if (!request_tiles()) {
    std::fprintf(stderr, "the kernel refuses the AMX tile registers\n");
    return 1;
  }
  return ozaki2_host::benchmark<Amx>("AMX INT8", {10, 12, 14, 16});
}
