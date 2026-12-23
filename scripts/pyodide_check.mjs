import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { pathToFileURL } from "node:url";

const pyodideEntry = process.env.PYODIDE_ENTRY;
if (!pyodideEntry) {
  console.error("PYODIDE_ENTRY must be the pyodide.mjs installed for this check");
  process.exit(2);
}
const { loadPyodide } = await import(pathToFileURL(pyodideEntry).href);

const wheel = process.argv[2];
const nativePath = process.argv[3];
const agreePath = process.argv[4];
const figurePath = process.argv[5];
const outDir = process.argv[6];

if (!wheel || !nativePath || !agreePath || !figurePath || !outDir) {
  console.error(
    "usage: node scripts/pyodide_check.mjs WHEEL NATIVE.json AGREE.py FIGURE.py OUTDIR",
  );
  process.exit(2);
}

const numericKeys = [
  "verify_no_fp_contraction",
  "unit_roundoff",
  "sum2",
  "repro_sum",
  "exact_sum",
  "dot2",
  "exact_dot",
  "repro_dot",
  "ozaki2_dot",
  "ozaki2_dot_bound",
  "gemm_dot2",
  "exact_gemm",
  "ozaki2_gemm",
  "ozaki2_gemm_bound",
  "exp_certified",
  "ln_certified",
  "erfcx_certified_slice",
  "sinpi_certified",
  "log1mexp",
  "blue_norm2_rows",
  "solve_quadratic_real",
];

const native = JSON.parse(readFileSync(nativePath, "utf8"));
mkdirSync(outDir, { recursive: true });

let pyodide;
try {
  pyodide = await loadPyodide();
} catch (err) {
  const message = err && err.message ? err.message : String(err);
  const stack = err && err.stack ? String(err.stack).split("\n").slice(0, 12) : [];
  console.error(message);
  console.error(stack.join("\n"));
  process.exit(1);
}
await pyodide.loadPackage(["micropip", "numpy"]);
const wheelName = wheel.split("/").pop();
pyodide.FS.writeFile(`/tmp/${wheelName}`, readFileSync(wheel));
pyodide.FS.writeFile("/tmp/agree.py", readFileSync(agreePath));
pyodide.FS.writeFile("/tmp/figure.py", readFileSync(figurePath));
await pyodide.runPythonAsync(`
import micropip
await micropip.install("emfs:/tmp/${wheelName}", deps=False)
import rgsafemath
print("imported rgsafemath", rgsafemath.__version__)
`);

const wasmText = await pyodide.runPythonAsync(`
import io
import contextlib
import runpy
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    runpy.run_path("/tmp/agree.py", run_name="__main__")
buf.getvalue()
`);
const wasm = JSON.parse(wasmText);
writeFileSync(`${outDir}/pyodide.json`, JSON.stringify(wasm, null, 2) + "\n");

const mismatches = [];
for (const key of numericKeys) {
  if (JSON.stringify(wasm[key]) !== JSON.stringify(native[key])) {
    mismatches.push(key);
  }
}
if (wasm.topology_source !== "compile_time") {
  mismatches.push("topology_source");
}
for (const key of ["topology_avx2", "topology_neon", "topology_fma"]) {
  if (wasm[key] !== false) {
    mismatches.push(key);
  }
}
if (!String(wasm.gpu_error || "").includes("WebAssembly")) {
  mismatches.push("gpu_error");
}
if (mismatches.length) {
  console.error("Pyodide results differ: " + mismatches.join(", "));
  console.error(JSON.stringify({ native, wasm }, null, 2));
  process.exit(1);
}
console.log("kernels agree: " + numericKeys.length + " fields");
console.log("topology " + wasm.topology_source);
console.log("gpu " + wasm.gpu_error);

await pyodide.loadPackage(["matplotlib", "scipy"]);
const figureLog = await pyodide.runPythonAsync(`
import micropip
await micropip.install(["pint", "click", "packaging", "rich"])
await micropip.install(["chemparseplot", "rgpycrumbs"], deps=False)
import io
import contextlib
import runpy
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    runpy.run_path("/tmp/figure.py", run_name="__main__")
buf.getvalue()
`);
console.log(figureLog.trim());
const png = pyodide.FS.readFile("/tmp/rgsafemath_pyodide.png");
const pngPath = `${outDir}/rgsafemath_pyodide.png`;
writeFileSync(pngPath, png);
console.log("wrote " + pngPath + " (" + png.length + " bytes)");
