// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The C headers declare the functions, structures and status codes of the library, and no
//! others.

use std::collections::BTreeMap;

const HEADERS: [&str; 2] = [
    include_str!("../../../include/rgsafemath.h"),
    include_str!("../../../include/rgsafemath_dlpack.h"),
];

/// The exported functions, and the structures that they take or return.
const SOURCES: [&str; 14] = [
    include_str!("../src/lib.rs"),
    include_str!("../src/assignment.rs"),
    include_str!("../src/binary128.rs"),
    include_str!("../src/ordered.rs"),
    include_str!("../src/partial.rs"),
    include_str!("../src/scimap.rs"),
    include_str!("../../rgsafemath-core/src/partial.rs"),
    include_str!("../../rgsafemath-core/src/repro.rs"),
    include_str!("../../rgsafemath-core/src/binary128/mod.rs"),
    include_str!("../../rgsafemath-core/src/spd.rs"),
    include_str!("../../rgsafemath-core/src/siam.rs"),
    include_str!("../../rgsafemath-core/src/statistics.rs"),
    include_str!("../../rgsafemath-core/src/frameops.rs"),
    include_str!("../../rgsafemath-core/src/eig_cert.rs"),
];

/// Names in Rust and in C, where they differ.
const NAMES: [(&str, &str); 36] = [
    ("f64", "double"),
    ("f32", "float"),
    ("usize", "size_t"),
    ("i8", "int8_t"),
    ("i32", "int32_t"),
    ("i64", "int64_t"),
    ("u8", "uint8_t"),
    ("u16", "uint16_t"),
    ("u32", "uint32_t"),
    ("u64", "uint64_t"),
    ("c_char", "char"),
    ("c_void", "void"),
    ("REPRO_LIMBS", "RGSAFEMATH_REPRO_LIMBS"),
    ("TRIPLE_LIMBS", "RGSAFEMATH_TRIPLE_LIMBS"),
    ("RgsafemathVersion", "rgsafemath_version_t"),
    ("RgsafemathEftPair", "rgsafemath_eft_pair_t"),
    ("RgsafemathSum2", "rgsafemath_sum2_t"),
    (
        "RgsafemathHardwareTopology",
        "rgsafemath_hardware_topology_t",
    ),
    ("RgsafemathSpdFactor", "rgsafemath_spd_factor"),
    ("ReproAcc", "rgsafemath_repro_acc_t"),
    ("ExactTripleAcc", "rgsafemath_exact_triple_acc_t"),
    ("PartialSum", "rgsafemath_partial_t"),
    ("SumDigits", "int64_t"),
    ("OrderedF64", "rgsafemath_ordered_t"),
    ("Binary128", "rgsafemath_binary128_t"),
    ("Binary128Opts", "rgsafemath_binary128_opts_t"),
    ("OzakiCholeskyStats", "rgsafemath_ozaki_cholesky_stats_t"),
    ("WeightedWelfordState", "rgsafemath_weighted_welford_t"),
    ("BlockingLevel", "rgsafemath_blocking_level_t"),
    ("EquilibrationResult", "rgsafemath_equilibration_t"),
    ("PebayCovState", "rgsafemath_pebay_cov_t"),
    ("CellGeometry", "rgsafemath_cell_geometry_t"),
    ("TriclinicCell", "rgsafemath_triclinic_cell_t"),
    (
        "ClusterSubspaceBound",
        "rgsafemath_cluster_subspace_bound_t",
    ),
    ("GsvdCertBound", "rgsafemath_gsvd_cert_bound_t"),
    (
        "RgsafemathAssignmentConfig",
        "rgsafemath_assignment_config_t",
    ),
];

/// `text` without the parts from each `open` to the next `close`.
fn without(text: &str, open: &str, close: &str) -> String {
    let mut parts = text.split(open);
    let mut rest = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        rest.push_str(part.split_once(close).map_or("", |(_, rest)| rest));
    }
    rest
}

/// The words of a C declaration with one space between them.
fn words(declaration: &str) -> String {
    let words = declaration.replace('*', " * ");
    words.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The C type of a Rust type.
fn c_type(rust: &str) -> String {
    let rust = rust.trim();
    if let Some(target) = rust.strip_prefix("*const ") {
        return format!("const {} *", c_type(target));
    }
    if let Some(target) = rust.strip_prefix("*mut ") {
        return format!("{} *", c_type(target));
    }
    let name = rust.rsplit("::").next().unwrap_or(rust);
    let c = NAMES.iter().find(|(rust, _)| *rust == name);
    c.map_or(name, |(_, c)| c).to_owned()
}

/// Result and parameters of a function in one text.
fn signature(result: &str, parameters: Vec<String>) -> String {
    format!("{result} ({})", parameters.join(", "))
}

/// The function that a C statement declares, unless it is none of the library.
fn prototype(statement: &str) -> Option<(String, String)> {
    let (head, parameters) = statement.split_once('(')?;
    let head = words(head);
    let (result, name) = head.rsplit_once(' ')?;
    if !name.starts_with("rgsafemath_") {
        return None;
    }
    let parameters = parameters.trim_end().strip_suffix(')')?.split(',');
    let types = parameters.filter_map(|p| Some(words(p).rsplit_once(' ')?.0.to_owned()));
    Some((name.to_owned(), signature(result, types.collect())))
}

/// Functions that a C header declares. It also defines inline ones, which the library lacks.
fn declared(header: &str) -> Vec<(String, String)> {
    let mut text = without(&without(header, "/*", "*/"), "#", "\n");
    // Only a C++ compiler reads these two.
    for block in ["extern \"C\" {", "typedef enum : int32_t {"] {
        text = text.replace(block, "");
    }
    let mut functions = Vec::new();
    let (mut statement, mut depth) = (String::new(), 0);
    for symbol in text.chars() {
        match symbol {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                statement.clear();
            }
            ';' if depth == 0 => functions.extend(prototype(&std::mem::take(&mut statement))),
            _ if depth == 0 => statement.push(symbol),
            _ => {}
        }
    }
    functions
}

/// Functions with a C interface in a Rust source.
fn defined(source: &str) -> Vec<(String, String)> {
    let text = without(source, "//", "\n");
    let functions = text.split("extern \"C\" fn ").skip(1);
    let functions = functions.map(|function| {
        let (head, body) = function.split_once(')').unwrap();
        let (name, parameters) = head.split_once('(').unwrap();
        let result = body.split_once('{').unwrap().0.trim().strip_prefix("->");
        let result = result.map_or("void".to_owned(), c_type);
        let parameters = parameters.split(',').filter_map(|p| p.split_once(':'));
        let types = parameters.map(|(_, rust)| c_type(rust)).collect();
        (name.to_owned(), signature(&result, types))
    });
    functions.collect()
}

#[test]
fn functions() {
    let declared: BTreeMap<_, _> = HEADERS.into_iter().flat_map(declared).collect();
    let defined: BTreeMap<_, _> = SOURCES.into_iter().flat_map(defined).collect();
    for name in declared.keys().chain(defined.keys()) {
        assert_eq!(declared.get(name), defined.get(name), "{name}");
    }
    let exported = SOURCES.map(|source| source.matches("#[unsafe(no_mangle)]").count());
    assert_eq!(exported.iter().sum::<usize>(), defined.len());
}

/// Name and members of each structure that a C header defines.
fn c_structures(header: &str) -> Vec<(String, Vec<String>)> {
    // This enumeration has the values of an int32_t.
    let text =
        without(header, "/*", "*/").replace("DLDeviceType device_type", "int32_t device_type");
    let structures = text.split("typedef struct").skip(1);
    let structures = structures.filter_map(|structure| {
        let (tag, rest) = structure.split_once('{')?;
        if tag.contains(';') {
            return None;
        }
        let (members, rest) = rest.split_once('}')?;
        let members = members.split(';').map(words).filter(|m| !m.is_empty());
        let name = rest.split_once(';')?.0.trim();
        Some((name.to_owned(), members.collect()))
    });
    structures.collect()
}

/// Name and members of each public structure in a Rust source, as C has them.
fn rust_structures(source: &str) -> Vec<(String, Vec<String>)> {
    let text = without(source, "//", "\n");
    let structures = text.split("pub struct ").skip(1);
    let structures = structures.filter_map(|structure| {
        let (name, rest) = structure.split_once(" {")?;
        let members = rest.split_once('}')?.0.split(',');
        let members = members.filter_map(|member| {
            let (name, rust) = member.trim().strip_prefix("pub ")?.split_once(':')?;
            let array = rust.trim().strip_prefix('[');
            Some(
                match array.and_then(|array| array.strip_suffix(']')?.split_once(';')) {
                    Some((rust, len)) => format!("{} {name}[{}]", c_type(rust), c_type(len)),
                    None => format!("{} {name}", c_type(rust)),
                },
            )
        });
        Some((c_type(name), members.collect()))
    });
    structures.collect()
}

#[test]
fn structures() {
    // The library takes no managed tensor.
    let unused = [
        "DLManagedTensor",
        "DLManagedTensorVersioned",
        "DLPackVersion",
    ];
    let library: BTreeMap<_, _> = SOURCES.into_iter().flat_map(rust_structures).collect();
    let mut count = 0;
    for (name, members) in HEADERS.into_iter().flat_map(c_structures) {
        if !unused.contains(&name.as_str()) {
            assert_eq!(library.get(&name), Some(&members), "{name}");
            count += 1;
        }
    }
    assert_eq!(count, 25);
}

#[test]
fn status_codes() {
    let define = |line: &str| {
        let (name, value) = line.strip_prefix("#define ")?.split_once(' ')?;
        let is_status = name == "RGSAFEMATH_OK" || name.starts_with("RGSAFEMATH_ERR_");
        is_status.then(|| (name.to_owned(), value.trim().to_owned()))
    };
    let constant = |line: &str| {
        let (name, value) = line.strip_prefix("pub const ")?.split_once(": i32 = ")?;
        Some((name.to_owned(), value.strip_suffix(';')?.to_owned()))
    };
    let header: BTreeMap<_, _> = HEADERS[0].lines().filter_map(define).collect();
    let library: BTreeMap<_, _> = SOURCES[0].lines().filter_map(constant).collect();
    assert_eq!(header, library);
    assert_eq!(header.len(), 6);
}
