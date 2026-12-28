// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Rohit Goswami

#pragma once

#include <cstddef>

inline constexpr auto verified_tasks = [](std::size_t n, auto work) {
#pragma omp parallel for schedule(static)
    for (std::size_t j = 0; j < n; ++j) work(j);
};
