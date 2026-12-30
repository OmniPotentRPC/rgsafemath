// SPDX-License-Identifier: MIT
// The covariance, panel factorization and solve share one order of
// operations across implementations of the trailing Gram update.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rgsm {
namespace covariance {

#if defined(RGSM_WASM_CPU)
// glibc and Emscripten exp differ by one ulp on some arguments. The WebAssembly
// CPU run and the native CPU run of this same source both use this reduction
// so the covariance, the factor, and the weights compare bit for bit.
inline double rgsm_exp(double x) {
  if (!(x == x)) return x;
  if (x > 709.78271289338397) return INFINITY;
  if (x < -745.1332191019412) return 0.0;
  const double inv_ln2 = 0x1.71547652b82fep+0;
  const double ln2 = 0x1.62e42fefa39efp-1;
  double n_d = std::floor(x * inv_ln2 + 0.5);
  double r = x - n_d * ln2;
  // Horner form of the degree-14 Taylor polynomial. Every rounding is a
  // plain multiply or add, so both compilers produce the same bits.
  double p = 0x1.93974a8c07c9dp-37;  // 1/14!
  p = p * r + 0x1.6124613a86d09p-33; // 1/13!
  p = p * r + 0x1.1eed8eff8d898p-29; // 1/12!
  p = p * r + 0x1.ae64567f544e4p-26; // 1/11!
  p = p * r + 0x1.27e4fb7789f5cp-22; // 1/10!
  p = p * r + 0x1.71de3a556c734p-19; // 1/9!
  p = p * r + 0x1.a01a01a01a01ap-16; // 1/8!
  p = p * r + 0x1.a01a01a01a01ap-13; // 1/7!
  p = p * r + 0x1.6c16c16c16c17p-10; // 1/6!
  p = p * r + 0x1.1111111111111p-7;  // 1/5!
  p = p * r + 0x1.5555555555555p-5;  // 1/4!
  p = p * r + 0x1.5555555555555p-3;  // 1/3!
  p = p * r + 0.5;
  p = p * r + 1.0;
  p = p * r + 1.0;
  return std::ldexp(p, static_cast<int>(n_d));
}

// sin and cos of the geometry. glibc and Emscripten differ by one ulp.
inline double rgsm_sin(double x) {
  if (!(x == x)) return x;
  const double two_pi = 0x1.921fb54442d18p+2;
  const double pi = 0x1.921fb54442d18p+1;
  const double inv_two_pi = 0x1.45f306dc9c883p-3;
  double n_d = std::floor(x * inv_two_pi);
  double r = x - n_d * two_pi;
  if (r > pi) r -= two_pi;
  double r2 = r * r;
  double p = 0x1.259f98b4358adp-103;
  p = p * r2 + -0x1.d1ab1c2dccea3p-94;
  p = p * r2 + 0x1.3f3ccdd165fa9p-84;
  p = p * r2 + -0x1.761b41316381ap-75;
  p = p * r2 + 0x1.71b8ef6dcf572p-66;
  p = p * r2 + -0x1.2f49b46814157p-57;
  p = p * r2 + 0x1.952c77030ad4ap-49;
  p = p * r2 + -0x1.ae7f3e733b81fp-41;
  p = p * r2 + 0x1.6124613a86d09p-33;
  p = p * r2 + -0x1.ae64567f544e4p-26;
  p = p * r2 + 0x1.71de3a556c734p-19;
  p = p * r2 + -0x1.a01a01a01a01ap-13;
  p = p * r2 + 0x1.1111111111111p-7;
  p = p * r2 + -0x1.5555555555555p-3;
  p = p * r2 + 1.0;
  return p * r;
}

inline double rgsm_cos(double x) {
  if (!(x == x)) return x;
  const double two_pi = 0x1.921fb54442d18p+2;
  const double pi = 0x1.921fb54442d18p+1;
  const double inv_two_pi = 0x1.45f306dc9c883p-3;
  double n_d = std::floor(x * inv_two_pi);
  double r = x - n_d * two_pi;
  if (r > pi) r -= two_pi;
  double r2 = r * r;
  double p = 0x1.0a18a2635085dp-98;
  p = p * r2 + -0x1.88e85fc6a4e5ap-89;
  p = p * r2 + 0x1.f2cf01972f578p-80;
  p = p * r2 + -0x1.0ce396db7f853p-70;
  p = p * r2 + 0x1.e542ba4020225p-62;
  p = p * r2 + -0x1.6827863b97d97p-53;
  p = p * r2 + 0x1.ae7f3e733b81fp-45;
  p = p * r2 + -0x1.93974a8c07c9dp-37;
  p = p * r2 + 0x1.1eed8eff8d898p-29;
  p = p * r2 + -0x1.27e4fb7789f5cp-22;
  p = p * r2 + 0x1.a01a01a01a01ap-16;
  p = p * r2 + -0x1.6c16c16c16c17p-10;
  p = p * r2 + 0x1.5555555555555p-5;
  p = p * r2 + -0.5;
  p = p * r2 + 1.0;
  return p;
}
#endif

inline uint64_t fnv1a_f64(const double *p, size_t n) {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < n; ++i) {
    uint64_t b = 0;
    std::memcpy(&b, &p[i], 8);
    if ((b << 1) == 0) b = 0;
    for (int k = 0; k < 8; ++k) {
      h ^= (b >> (k * 8)) & 0xFFULL;
      h *= 1099511628211ULL;
    }
  }
  return h;
}

inline bool factor_panel_colmajor(double *L, int64_t ld, int64_t rows, int64_t width) {
  for (int64_t j = 0; j < width; ++j) {
    double diag = L[j + j * ld];
    for (int64_t k = 0; k < j; ++k) {
      double v = L[j + k * ld];
      diag -= v * v;
    }
    if (!(diag > 0.0)) return false;
    double ljj = std::sqrt(diag);
    L[j + j * ld] = ljj;
    double inv_ljj = 1.0 / ljj;
    for (int64_t i = j + 1; i < rows; ++i) {
      double sum = L[i + j * ld];
      for (int64_t k = 0; k < j; ++k) sum -= L[i + k * ld] * L[j + k * ld];
      L[i + j * ld] = sum * inv_ljj;
    }
  }
  return true;
}

inline std::vector<double> synthetic_positions(int M_images, int A) {
  const int F = 3 * A;
  uint64_t rng = 0x517cc1b727220a95ULL;
  auto next_u = [&]() -> double {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(rng >> 11) * 0x1.0p-53;
  };
  std::vector<double> R(static_cast<size_t>(M_images) * F, 0.0);
  for (int m = 0; m < M_images; ++m) {
    double s = static_cast<double>(m) / std::max(1, M_images - 1); // reaction coord in [0,1]
    for (int a = 0; a < A; ++a) {
      double angle = 2.0 * M_PI * static_cast<double>(a) / static_cast<double>(A);
      double rad = 1.55 + 0.35 * (a % 2) + 0.45 * s * (a == 0 ? 1.4 : (a == 1 ? -0.5 : 0.15));
#if defined(RGSM_WASM_CPU)
      double z = 0.65 * rgsm_sin(angle + 1.1 * s) + (a == 0 ? 0.9 * s : 0.0);
      R[static_cast<size_t>(m) * F + 3 * a + 0] = rad * rgsm_cos(angle) + 0.06 * (next_u() - 0.5);
      R[static_cast<size_t>(m) * F + 3 * a + 1] = rad * rgsm_sin(angle) + 0.06 * (next_u() - 0.5);
#else
      double z = 0.65 * std::sin(angle + 1.1 * s) + (a == 0 ? 0.9 * s : 0.0);
      R[static_cast<size_t>(m) * F + 3 * a + 0] = rad * std::cos(angle) + 0.06 * (next_u() - 0.5);
      R[static_cast<size_t>(m) * F + 3 * a + 1] = rad * std::sin(angle) + 0.06 * (next_u() - 0.5);
#endif
      R[static_cast<size_t>(m) * F + 3 * a + 2] = z + 0.06 * (next_u() - 0.5);
    }
  }
  return R;
}

struct KernelExp {
  double operator()(double x) const {
#if defined(RGSM_WASM_CPU)
    return rgsm_exp(x);
#else
    return std::exp(x);
#endif
  }
};

// Each geometry contributes an energy and 3A Cartesian derivatives.
// Supply an exponential to change only the scalar kernel calculation.
template <class Exponential = KernelExp>
inline void build_sexpat_invdist_gp(int M_images, int A, double sigma_m2, double ell,
                                    double noise_E, double noise_F,
                                    std::vector<double> &K, std::vector<double> &y,
                                    double &mean_cs_bits_gained,
                                    const std::vector<double> *coordinates = nullptr,
                                    Exponential exponential = {}) {
  // Pair and force indices are int. Check the products before
  // converting them or allocating the dense arrays.
  constexpr int limit = std::numeric_limits<int>::max();
  if (M_images < 1 || A < 2 || A > (limit - 1) / 3)
    throw std::invalid_argument("invalid covariance dimensions");
  const int F = 3 * A;
  const int D = 1 + F;
  const int64_t pairs = int64_t(A) * (A - 1) / 2;
  if (pairs > limit / F || M_images > limit / D)
    throw std::invalid_argument("covariance indices exceed integer range");
  const int P = static_cast<int>(pairs);
  const int N = M_images * D;
  if (static_cast<size_t>(N) > K.max_size() / N ||
      static_cast<size_t>(M_images) > K.max_size() / P / F)
    throw std::length_error("covariance storage exceeds addressable range");
  const double inv_ell2 = 1.0 / (ell * ell);

  // Coordinates are in image, atom, component order. Observations on
  // either geometry set use the same analytic benchmark potential.
  const auto R = coordinates ? *coordinates : synthetic_positions(M_images, A);
  if (R.size() != static_cast<size_t>(M_images) * F ||
      !std::all_of(R.begin(), R.end(), [](double x) { return std::isfinite(x); }))
    throw std::invalid_argument("invalid covariance coordinates");

  // Precompute inverse distances u[m][p] = 1/r_{ab} and Jacobians J[m][p][c] = du_p / dR_c
  std::vector<double> U(static_cast<size_t>(M_images) * P, 0.0);
  std::vector<double> J(static_cast<size_t>(M_images) * P * F, 0.0);
  y.assign(N, 0.0);

  for (int m = 0; m < M_images; ++m) {
    const double *Rm = &R[static_cast<size_t>(m) * F];
    double *Um = &U[static_cast<size_t>(m) * P];
    double *Jm = &J[static_cast<size_t>(m) * P * F];
    int p = 0;
    double E_m = 0.0;
    double *Fm = &y[static_cast<size_t>(m) * D + 1];
    for (int a = 0; a < A; ++a) {
      for (int b = a + 1; b < A; ++b, ++p) {
        double dx = Rm[3 * a + 0] - Rm[3 * b + 0];
        double dy = Rm[3 * a + 1] - Rm[3 * b + 1];
        double dz = Rm[3 * a + 2] - Rm[3 * b + 2];
        double r2 = dx * dx + dy * dy + dz * dz;
        if (!(r2 > 0.0) || !std::isfinite(r2))
          throw std::invalid_argument("invalid squared pair distance");
        double r = std::sqrt(r2);
        double inv_r = 1.0 / r;
        double inv_r3 = inv_r / r2;
        Um[p] = inv_r;
        // du_p / dr_a = -(r_a - r_b) / r^3 ; du_p / dr_b = +(r_a - r_b) / r^3
        Jm[p * F + 3 * a + 0] = -dx * inv_r3;
        Jm[p * F + 3 * a + 1] = -dy * inv_r3;
        Jm[p * F + 3 * a + 2] = -dz * inv_r3;
        Jm[p * F + 3 * b + 0] = +dx * inv_r3;
        Jm[p * F + 3 * b + 1] = +dy * inv_r3;
        Jm[p * F + 3 * b + 2] = +dz * inv_r3;

        // Analytic test energy and coordinate derivatives in u = 1/r.
        double u_eq = 0.48;
        double du = inv_r - u_eq;
        E_m += 0.5 * du * du + 0.1 * inv_r;
        double dE_du = du + 0.1;
        for (int c = 0; c < 3; ++c) {
          Fm[3 * a + c] += dE_du * Jm[p * F + 3 * a + c];
          Fm[3 * b + c] += dE_du * Jm[p * F + 3 * b + c];
        }
      }
    }
    y[static_cast<size_t>(m) * D] = E_m;
  }

  // Assemble the joint covariance in column-major order.
  K.assign(static_cast<size_t>(N) * N, 0.0);
  std::vector<double> d_vec(P), gI(F), gJ(F);
  for (int I = 0; I < M_images; ++I) {
    const double *UI = &U[static_cast<size_t>(I) * P];
    const double *JI = &J[static_cast<size_t>(I) * P * F];
    for (int Jidx = I; Jidx < M_images; ++Jidx) {
      const double *UJ = &U[static_cast<size_t>(Jidx) * P];
      const double *JJ = &J[static_cast<size_t>(Jidx) * P * F];
      double q = 0.0;
      for (int p = 0; p < P; ++p) {
        double diff = UI[p] - UJ[p];
        q += diff * diff * inv_ell2;
        d_vec[p] = diff * inv_ell2;
      }
      const double k_val = sigma_m2 * exponential(-0.5 * q);
      // gI = JI^T * d_vec, gJ = JJ^T * d_vec
      std::fill(gI.begin(), gI.end(), 0.0);
      std::fill(gJ.begin(), gJ.end(), 0.0);
      for (int p = 0; p < P; ++p) {
        double dp = d_vec[p];
        const double *JIp = &JI[p * F];
        const double *JJp = &JJ[p * F];
        for (int c = 0; c < F; ++c) {
          gI[c] += JIp[c] * dp;
          gJ[c] += JJp[c] * dp;
        }
      }

      int r0 = I * D;
      int c0 = Jidx * D;
      // Energy-Energy
      K[r0 + static_cast<size_t>(c0) * N] = k_val;
      K[c0 + static_cast<size_t>(r0) * N] = k_val;
      // Energy-Force & Force-Energy
      for (int c = 0; c < F; ++c) {
        double k_EF = +k_val * gJ[c];
        double k_FE = -k_val * gI[c];
        K[r0 + static_cast<size_t>(c0 + 1 + c) * N] = k_EF;
        K[(c0 + 1 + c) + static_cast<size_t>(r0) * N] = k_EF;
        K[(r0 + 1 + c) + static_cast<size_t>(c0) * N] = k_FE;
        K[c0 + static_cast<size_t>(r0 + 1 + c) * N] = k_FE;
      }
      // Force-Force Hessian block: k * (JI^T * diag(inv_ell2) * JJ - gI * gJ^T)
      for (int ci = 0; ci < F; ++ci) {
        for (int cj = 0; cj < F; ++cj) {
          double dot = 0.0;
          for (int p = 0; p < P; ++p) dot += JI[p * F + ci] * JJ[p * F + cj];
          double h_ij = k_val * (inv_ell2 * dot - gI[ci] * gJ[cj]);
          K[(r0 + 1 + ci) + static_cast<size_t>(c0 + 1 + cj) * N] = h_ij;
          K[(c0 + 1 + cj) + static_cast<size_t>(r0 + 1 + ci) * N] = h_ij;
        }
      }
    }
    // Diagonal noise floors (separate energy vs force noise as in gpridge!)
    int r0 = I * D;
    K[r0 + static_cast<size_t>(r0) * N] += noise_E;
    for (int c = 0; c < F; ++c) {
      K[(r0 + 1 + c) + static_cast<size_t>(r0 + 1 + c) * N] += noise_F;
    }
  }

  // Average the change in the norm estimate across rows of K.
  double sum_bits = 0.0;
  for (int i = 0; i < N; ++i) {
    double maxv = 0.0, s2 = 0.0;
    for (int j = 0; j < N; ++j) {
      double v = std::fabs(K[i + static_cast<size_t>(j) * N]);
      if (v > maxv) maxv = v;
      s2 += v * v;
    }
    double l2 = std::sqrt(s2);
    if (l2 > 0.0 && maxv > 0.0) {
      sum_bits += 2.0 * std::log2((std::sqrt(static_cast<double>(N)) * maxv) / l2);
    }
  }
  mean_cs_bits_gained = sum_bits / static_cast<double>(N);
}

inline std::vector<double> solve_cholesky(const std::vector<double> &L, int N,
                                          const std::vector<double> &y, double &logdet) {
  std::vector<double> z = y;
  logdet = 0.0;
  for (int i = 0; i < N; ++i) {
    double s = z[i];
    for (int k = 0; k < i; ++k) s -= L[i + static_cast<size_t>(k) * N] * z[k];
    double d = L[i + static_cast<size_t>(i) * N];
    z[i] = s / d;
    logdet += 2.0 * std::log(d);
  }
  std::vector<double> alpha = z;
  for (int i = N - 1; i >= 0; --i) {
    double s = alpha[i];
    for (int k = i + 1; k < N; ++k) s -= L[k + static_cast<size_t>(i) * N] * alpha[k];
    alpha[i] = s / L[i + static_cast<size_t>(i) * N];
  }
  return alpha;
}

inline double gp_residual(const std::vector<double> &K, int N,
                          const std::vector<double> &alpha, const std::vector<double> &y) {
  double num = 0.0, den = 0.0;
  for (int i = 0; i < N; ++i) {
    double s = 0.0;
    for (int j = 0; j < N; ++j) s += K[i + static_cast<size_t>(j) * N] * alpha[j];
    double r = s - y[i];
    num += r * r;
    den += y[i] * y[i];
  }
  return std::sqrt(num / den);
}

struct BenchOut {
  bool ok;
  double wall_ms;
  double gemm_ms;
  double rel_res;
  double nlml;
  uint64_t digest_L;
  uint64_t digest_alpha;
};

// update(rem, width, border, trailing, N) subtracts border times its
// transpose from the lower triangle and returns false on failure.
template<class Update>
inline BenchOut factor_and_solve(const std::vector<double> &K_orig,
                                  const std::vector<double> &y, int N,
                                  Update update,
                                  std::vector<double> *weights = nullptr) {
  if (N <= 0 || y.size() != static_cast<size_t>(N) ||
      K_orig.size() / N != y.size() || K_orig.size() % N != 0)
    throw std::invalid_argument("inconsistent covariance matrix or right hand side");
  constexpr int pw = 256;
  std::vector<double> L = K_orig;
  for (int j = 0; j < N; ++j)
    for (int i = 0; i < j; ++i)
      L[i + static_cast<size_t>(j) * N] = 0.0;

  double gemm_ms = 0.0;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = true;
  for (int first = 0; first < N; first += pw) {
    int rows = N - first;
    int width = std::min(pw, rows);
    if (!factor_panel_colmajor(L.data() + first + static_cast<size_t>(first) * N, N, rows, width)) {
      ok = false; break;
    }
    int rem = rows - width;
    if (rem > 0) {
      const double *border = L.data() + (first + width) + static_cast<size_t>(first) * N;
      double *trailing = L.data() + (first + width) + static_cast<size_t>(first + width) * N;
      auto tg0 = std::chrono::steady_clock::now();
      if (!update(rem, width, border, trailing, N)) {
        ok = false;
        break;
      }
      gemm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
    }
  }
  double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (!ok) return {false, wall_ms, gemm_ms, 1.0, 0.0, 0, 0};

  for (int j = 0; j < N; ++j)
    for (int i = 0; i < j; ++i)
      L[i + static_cast<size_t>(j) * N] = 0.0;

  double logdet = 0.0;
  auto alpha = solve_cholesky(L, N, y, logdet);
  if (weights) *weights = alpha;
  double quad = 0.0;
  for (int i = 0; i < N; ++i) quad += y[i] * alpha[i];
  double nlml = 0.5 * (quad + logdet + N * std::log(2.0 * M_PI));
  double res = gp_residual(K_orig, N, alpha, y);
  return {true, wall_ms, gemm_ms, res, nlml,
          fnv1a_f64(L.data(), L.size()), fnv1a_f64(alpha.data(), alpha.size())};
}

} // namespace covariance
} // namespace rgsm
