/* Eigen 3.4 reference for the float64 norm and dot.
 * This process does not call the library.
 * One thread uses Eigen's own norm and dot.
 * More than one thread splits the vector with OpenMP and sums the partials.
 */
#define _GNU_SOURCE
#include "window.h"

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>

struct Job {
    int kind;
    int threads;
    const double *x;
    const double *y;
    size_t n;
};

static double job_call(void *p) {
    Job *j = static_cast<Job *>(p);
    if (j->threads <= 1) {
        Eigen::Map<const Eigen::VectorXd> xv(j->x, static_cast<Eigen::Index>(j->n));
        if (j->kind == 0) {
            return xv.norm();
        }
        Eigen::Map<const Eigen::VectorXd> yv(j->y, static_cast<Eigen::Index>(j->n));
        return xv.dot(yv);
    }
    int nt = j->threads;
    if (nt > 16) {
        nt = 16;
    }
    double parts[16];
    for (int t = 0; t < 16; t++) {
        parts[t] = 0.0;
    }
    omp_set_num_threads(nt);
#pragma omp parallel
    {
        int id = omp_get_thread_num();
        int nthreads = omp_get_num_threads();
        size_t a = (j->n * static_cast<size_t>(id)) / static_cast<size_t>(nthreads);
        size_t b = (j->n * static_cast<size_t>(id + 1)) / static_cast<size_t>(nthreads);
        Eigen::Map<const Eigen::VectorXd> seg(j->x + a, static_cast<Eigen::Index>(b - a));
        if (j->kind == 0) {
            parts[id] = seg.squaredNorm();
        } else {
            Eigen::Map<const Eigen::VectorXd> ys(j->y + a, static_cast<Eigen::Index>(b - a));
            parts[id] = seg.dot(ys);
        }
    }
    double sum = 0.0;
    for (int t = 0; t < nt; t++) {
        sum += parts[t];
    }
    if (j->kind == 0) {
        return std::sqrt(sum < 0.0 ? 0.0 : sum);
    }
    return sum;
}

static void fill(double *x, double *y, size_t n, int zeros) {
    for (size_t i = 0; i < n; i++) {
        double a = 0.1 + static_cast<double>(i % 97) * 0.01;
        x[i] = (zeros && (i % 3) == 0) ? 0.0 : a;
        if (y != nullptr) {
            y[i] = 0.2 + static_cast<double>(i % 89) * 0.01;
        }
    }
}

static void run_row(const char *march, int threads, const char *kind, int zeros, Job *job) {
    int reps = 1;
    double kept = 0.0;
    double per_call = harness_measure(job_call, job, &reps, &kept);
    double bytes = (job->kind == 0) ? static_cast<double>(job->n) * 8.0
                                    : static_cast<double>(job->n) * 16.0;
    std::printf("ref eigen march %s threads %d kind %s n %zu zeros %d reps %d samples %d "
                "median_ns %.3f ns_per_elem %.6f bytes_per_s %.6e value %.17g\n",
                march, threads, kind, job->n, zeros, reps, HARNESS_SAMPLES, per_call,
                per_call / static_cast<double>(job->n), bytes / (per_call * 1e-9), kept);
    std::fflush(stdout);
}

int main(int argc, char **argv) {
    const char *march = argc > 1 ? argv[1] : "native";
    int threads = argc > 2 ? std::atoi(argv[2]) : 1;
    const size_t norm_n[] = {2048, 100000, 48000000};
    const size_t dot_n[] = {2048, 100000, 24000000};
    if (threads < 1) {
        threads = 1;
    }
    double *x = static_cast<double *>(std::aligned_alloc(64, 48000000 * sizeof(double)));
    double *y = static_cast<double *>(std::aligned_alloc(64, 24000000 * sizeof(double)));
    if (x == nullptr || y == nullptr) {
        std::fprintf(stderr, "alloc failed\n");
        return 1;
    }
    std::printf("ref eigen march %s threads %d\n", march, threads);
    harness_clock_line();
    for (int zeros = 0; zeros <= 1; zeros++) {
        fill(x, y, 24000000, zeros);
        if (zeros) {
            for (size_t i = 24000000; i < 48000000; i++) {
                double a = 0.1 + static_cast<double>(i % 97) * 0.01;
                x[i] = ((i % 3) == 0) ? 0.0 : a;
            }
        } else {
            fill(x, nullptr, 48000000, 0);
        }
        for (size_t r = 0; r < 3; r++) {
            if (zeros && norm_n[r] > 100000) {
                continue;
            }
            Job job = {};
            job.kind = 0;
            job.threads = threads;
            job.x = x;
            job.n = norm_n[r];
            run_row(march, threads, "norm", zeros, &job);
        }
        for (size_t r = 0; r < 3; r++) {
            if (zeros && dot_n[r] > 100000) {
                continue;
            }
            Job job = {};
            job.kind = 1;
            job.threads = threads;
            job.x = x;
            job.y = y;
            job.n = dot_n[r];
            run_row(march, threads, "dot", zeros, &job);
        }
    }
    std::free(x);
    std::free(y);
    return 0;
}
