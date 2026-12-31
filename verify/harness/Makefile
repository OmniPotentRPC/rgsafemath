# Independent bit and timing harness.
# The library is loaded at run time. References are separate binaries.
# Native references keep fused multiply-add.
# The contraction-off binaries are an extra comparison row.
CC = gcc
CXX = g++
CFLAGS = -O2 -std=c11 -Wall -Wextra -ffp-contract=off -fno-math-errno -mfma
PLAIN_BASE = -O3 -std=c11 -Wall -Wextra -fno-math-errno -march=x86-64 -fopenmp
PLAIN_NATIVE = -O3 -std=c11 -Wall -Wextra -ffp-contract=fast -fno-math-errno -march=native -fopenmp
PLAIN_OFF = -O3 -std=c11 -Wall -Wextra -ffp-contract=off -fno-math-errno -march=native -fopenmp
EIGEN ?= $(if $(wildcard ../../.pixi/envs/default/include/eigen3/Eigen/Core),../../.pixi/envs/default/include/eigen3,/tmp/deps/eigen-3.4.0)
EIGEN_BASE = -O3 -std=c++17 -Wall -Wextra -fno-math-errno -march=x86-64 -fopenmp -I$(EIGEN)
EIGEN_NATIVE = -O3 -std=c++17 -Wall -Wextra -fno-math-errno -march=native -fopenmp -I$(EIGEN)
EIGEN_OFF = -O3 -std=c++17 -Wall -Wextra -ffp-contract=off -fno-math-errno -march=native -fopenmp -I$(EIGEN)
QBLAS = /usr/local
# QBLAS 1.5.0 includes sleefquad.h. SLEEF defaults to the QBLAS prefix.
SLEEF ?= $(QBLAS)
QBLAS_FLAGS = -O3 -std=c11 -Wall -Wextra -march=native -fopenmp -I$(QBLAS)/include -I$(SLEEF)/include -Wl,-rpath-link,$(SLEEF)/lib -Wl,-rpath,$(QBLAS)/lib -Wl,-rpath,$(SLEEF)/lib

.PHONY: all disasm qblas clean

all: bit_f64 time_f64_lib time_f64_opts time_f64_plain_base time_f64_plain_native time_f64_plain_off \
	time_f64_eigen_base time_f64_eigen_native time_f64_eigen_off \
	bit_b128 time_b128_lib time_b128_quad qblas

bit_f64: bit_f64.c
	$(CC) $(CFLAGS) -o $@ bit_f64.c -ldl -lm

time_f64_lib: time_f64_lib.c window.h
	$(CC) $(CFLAGS) -o $@ time_f64_lib.c -ldl -lm

time_f64_opts: time_f64_opts.c window.h
	$(CC) $(CFLAGS) -o $@ time_f64_opts.c -ldl -lm

time_f64_plain_base: time_f64_plain.c window.h
	$(CC) $(PLAIN_BASE) -o $@ time_f64_plain.c -lm

time_f64_plain_native: time_f64_plain.c window.h
	$(CC) $(PLAIN_NATIVE) -o $@ time_f64_plain.c -lm

time_f64_plain_off: time_f64_plain.c window.h
	$(CC) $(PLAIN_OFF) -o $@ time_f64_plain.c -lm

time_f64_eigen_base: time_f64_eigen.cpp window.h
	$(CXX) $(EIGEN_BASE) -o $@ time_f64_eigen.cpp

time_f64_eigen_native: time_f64_eigen.cpp window.h
	$(CXX) $(EIGEN_NATIVE) -o $@ time_f64_eigen.cpp

time_f64_eigen_off: time_f64_eigen.cpp window.h
	$(CXX) $(EIGEN_OFF) -o $@ time_f64_eigen.cpp

bit_b128: bit_b128.c
	$(CC) $(CFLAGS) -o $@ bit_b128.c -ldl

time_b128_lib: time_b128_lib.c window.h
	$(CC) $(CFLAGS) -o $@ time_b128_lib.c -ldl

time_b128_quad: time_b128_quad.c window.h
	$(CC) -O2 -std=c11 -Wall -Wextra -fopenmp -o $@ time_b128_quad.c -lquadmath

time_b128_qblas: time_b128_qblas.c window.h
	$(CC) $(QBLAS_FLAGS) -o $@ time_b128_qblas.c -L$(QBLAS)/lib -L$(SLEEF)/lib -lqblas -lm

# The timer is built when the QBLAS header is present.
# A missing sleefquad.h fails the build so the reference is not skipped.
qblas:
	@if [ ! -f "$(QBLAS)/include/qblas/qblas.h" ]; then \
		echo "QBLAS header absent under $(QBLAS); set QBLAS to build time_b128_qblas"; \
	elif [ ! -f "$(SLEEF)/include/sleefquad.h" ]; then \
		echo "sleefquad.h absent under $(SLEEF); set SLEEF to the prefix QBLAS includes"; \
		exit 1; \
	else \
		$(MAKE) QBLAS="$(QBLAS)" SLEEF="$(SLEEF)" time_b128_qblas; \
	fi

disasm: time_f64_plain_base time_f64_plain_native time_f64_plain_off \
	time_f64_eigen_base time_f64_eigen_native time_f64_eigen_off
	objdump -d time_f64_plain_base | awk '/<packed_norm_range>/,/^$$/' > plain_base_norm.s
	objdump -d time_f64_plain_native | awk '/<packed_norm_range>/,/^$$/' > plain_native_norm.s
	objdump -d time_f64_plain_off | awk '/<packed_norm_range>/,/^$$/' > plain_off_norm.s
	objdump -d time_f64_plain_base | awk '/<packed_dot_range>/,/^$$/' > plain_base_dot.s
	objdump -d time_f64_plain_native | awk '/<packed_dot_range>/,/^$$/' > plain_native_dot.s
	objdump -d time_f64_plain_off | awk '/<packed_dot_range>/,/^$$/' > plain_off_dot.s
	objdump -d time_f64_eigen_base | awk '/<_ZL8job_callPv>:/,/^$$/' > eigen_base_job.s
	objdump -d time_f64_eigen_native | awk '/<_ZL8job_callPv>:/,/^$$/' > eigen_native_job.s
	objdump -d time_f64_eigen_off | awk '/<_ZL8job_callPv>:/,/^$$/' > eigen_off_job.s

clean:
	rm -f bit_f64 bit_b128 time_f64_lib time_f64_opts time_f64_plain_base time_f64_plain_native \
		time_f64_plain_off time_f64_eigen_base time_f64_eigen_native time_f64_eigen_off \
		time_b128_lib time_b128_quad time_b128_qblas *.s
