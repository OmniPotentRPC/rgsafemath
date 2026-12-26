//! The functions that take the lanes of a vector are `#[inline(always)]`. Compiled on its own such
//! a function does not have the features of the CPU, and every vector operation in it stays a call.
//! A slice can then be slower than a loop over the scalar function.

#![cfg(not(target_arch = "wasm32"))]

use std::fs;
use std::path::Path;

#[test]
fn every_function_over_lanes_is_inlined() {
    let mut folders = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
    let (mut seen, mut calls) = (0, Vec::new());
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(&folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
                continue;
            }
            let mut attributes = String::new();
            for line in fs::read_to_string(&path).unwrap().lines().map(str::trim) {
                if line.starts_with("#[") {
                    attributes.push_str(line);
                } else if !line.starts_with("//") {
                    let name = line.split_once("fn ").and_then(|(_, f)| f.split_once('('));
                    let over_lanes = name.is_some_and(|(generics, _)| {
                        generics.contains(": Lanes") || generics.contains(": Vector")
                    });
                    // A line that ends in a semicolon declares the method of a trait.
                    if over_lanes && !line.ends_with(';') {
                        seen += 1;
                        if !attributes.contains("inline(always)")
                            && !attributes.contains("target_feature")
                        {
                            calls.push(format!("{}: {line}", path.display()));
                        }
                    }
                    attributes.clear();
                }
            }
        }
    }
    assert!(seen > 100, "found only {seen} functions over lanes");
    assert!(calls.is_empty(), "{calls:#?}");
}
