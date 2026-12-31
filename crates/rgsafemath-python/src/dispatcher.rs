// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The choice of the algorithm for `exact_gemm`.

use std::array;

use pyo3::prelude::*;
use rgsafemath_core::{
    DispatchPolicy, HardwareTopology, TopologySource, global_dispatcher_reset,
    global_dispatcher_set_policy, global_dispatcher_stats,
};

use crate::arguments::{choice, nonnegative};

/// The dictionary that `hardware_topology` returns.
#[derive(IntoPyObject)]
pub struct Topology {
    source: &'static str,
    l1d_bytes: usize,
    l2_bytes: usize,
    l3_bytes: usize,
    physical_cores: usize,
    logical_cpus: usize,
    numa_nodes: usize,
    has_avx512f: bool,
    has_avx512vnni: bool,
    has_avx2: bool,
    has_fma: bool,
    has_neon: bool,
    has_simd128: bool,
}

/// The processor as ``exact_gemm`` sees it, as a dictionary.
///
/// The sizes of the caches are in bytes. ``source`` tells where the entries come from: ``hwloc``,
/// ``sysfs`` or ``compile_time``.
///
/// >>> rgsafemath.hardware_topology()["logical_cpus"] >= 1
/// True
#[pyfunction]
pub fn hardware_topology() -> Topology {
    let found = HardwareTopology::detect();
    Topology {
        source: match found.source {
            TopologySource::Hwloc => "hwloc",
            TopologySource::Sysfs => "sysfs",
            TopologySource::CompileTime => "compile_time",
        },
        l1d_bytes: found.l1d_bytes,
        l2_bytes: found.l2_bytes,
        l3_bytes: found.l3_bytes,
        physical_cores: found.physical_cores,
        logical_cpus: found.logical_cpus,
        numa_nodes: found.numa_nodes,
        has_avx512f: found.has_avx512f,
        has_avx512vnni: found.has_avx512vnni,
        has_avx2: found.has_avx2,
        has_fma: found.has_fma,
        has_neon: found.has_neon,
        has_simd128: found.has_simd128(),
    }
}

/// What the dispatcher knows about one algorithm.
#[derive(IntoPyObject)]
pub struct Arm {
    observations: u64,
    total_ns: u64,
    selects: u64,
}

#[derive(IntoPyObject)]
pub struct Arms {
    bounded_limb: Arm,
    sparse_panel: Arm,
    output_lattice_crt: Arm,
    output_lattice_low_byte: Arm,
}

/// The dictionary that `dispatcher_stats` returns.
#[derive(IntoPyObject)]
pub struct Statistics {
    policy: &'static str,
    beta: Option<f64>,
    seed: Option<u64>,
    arms: Arms,
}

/// The policy of ``exact_gemm``, and what it has measured in this process, as a dictionary.
///
/// ``arms`` has the number of observations, their total time in nanoseconds and the number of
/// selections for each algorithm.
///
/// >>> sorted(rgsafemath.dispatcher_stats())
/// ['arms', 'beta', 'policy', 'seed']
#[pyfunction]
pub fn dispatcher_stats() -> Statistics {
    let stats = global_dispatcher_stats();
    let (policy, beta, seed) = match stats.policy {
        DispatchPolicy::AnalyticalOnly => ("analytical", None, None),
        DispatchPolicy::BayesianLcb { beta } => ("bayesian_lcb", Some(beta), None),
        DispatchPolicy::Thompson { seed } => ("thompson", None, Some(seed)),
    };
    let [
        bounded_limb,
        sparse_panel,
        output_lattice_crt,
        output_lattice_low_byte,
    ] = array::from_fn(|arm| Arm {
        observations: stats.observations[arm],
        total_ns: stats.total_ns[arm],
        selects: stats.selects[arm],
    });
    Statistics {
        policy,
        beta,
        seed,
        arms: Arms {
            bounded_limb,
            sparse_panel,
            output_lattice_crt,
            output_lattice_low_byte,
        },
    }
}

/// Forgets what ``exact_gemm`` has measured in this process. The policy stays.
///
/// >>> rgsafemath.dispatcher_reset()
/// >>> rgsafemath.dispatcher_stats()["arms"]["sparse_panel"]["observations"]
/// 0
#[pyfunction]
pub fn dispatcher_reset() {
    global_dispatcher_reset();
}

/// Sets how ``exact_gemm`` chooses its algorithm in this process. Every choice gives the same bits.
///
/// ``policy`` is ``analytical``, which uses estimates only, or ``bayesian_lcb`` or ``thompson``,
/// which also learn from the time of the earlier products. A larger ``beta`` lets
/// ``bayesian_lcb`` try algorithms more often of which it knows little.
///
/// >>> rgsafemath.dispatcher_set_policy("bayesian_lcb", beta=0.25)
/// >>> rgsafemath.dispatcher_stats()["policy"]
/// 'bayesian_lcb'
#[pyfunction]
#[pyo3(signature = (policy, beta=0.25))]
pub fn dispatcher_set_policy(
    policy: &str,
    #[pyo3(from_py_with = crate::arguments::arg_f64_beta)] beta: f64,
) -> PyResult<()> {
    let beta = nonnegative(beta, "beta")?;
    let analytical = DispatchPolicy::AnalyticalOnly;
    let bayesian = DispatchPolicy::BayesianLcb { beta };
    let policies = [
        ("analytical", analytical),
        ("analytical_only", analytical),
        ("bayesian_lcb", bayesian),
        ("lcb", bayesian),
        ("thompson", DispatchPolicy::Thompson { seed: 0x5A17_C0DE }),
    ];
    global_dispatcher_set_policy(choice(policy, "policy", &policies)?);
    Ok(())
}
