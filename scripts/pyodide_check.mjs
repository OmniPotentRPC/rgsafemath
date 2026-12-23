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

const vendor = process.env.RGSAFEMATH_VENDOR;
if (!vendor) {
  console.error("RGSAFEMATH_VENDOR must hold the pinned chemparseplot and rgpycrumbs trees");
  process.exit(2);
}

const platformKeys = new Set([
  "topology_source",
  "topology_avx2",
  "topology_neon",
  "topology_fma",
  "gpu_error",
  "jax_gpu_error",
]);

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
pyodide.FS.mkdirTree("/vendor");
pyodide.FS.mount(pyodide.FS.filesystems.NODEFS, { root: vendor }, "/vendor");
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

const numericKeys = Object.keys(native).filter((key) => !platformKeys.has(key));
if (numericKeys.length !== 27) {
  console.error("expected 27 kernel fields, got " + numericKeys.length);
  console.error(numericKeys.join(", "));
  process.exit(1);
}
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
for (const key of ["gpu_error", "jax_gpu_error"]) {
  const text = String(wasm[key] || "");
  if (!text.includes("WebAssembly") || !text.includes("CUDA") || !text.includes("HIP")) {
    mismatches.push(key);
  }
}
if (mismatches.length) {
  console.error("Pyodide results differ: " + mismatches.join(", "));
  console.error(JSON.stringify({ native, wasm }, null, 2));
  process.exit(1);
}
console.log("kernels agree: " + numericKeys.length + " fields");
console.log("topology " + wasm.topology_source);
console.log("gpu " + wasm.gpu_error);
console.log("jax " + wasm.jax_gpu_error);

await pyodide.loadPackage(["matplotlib", "scipy"]);
const figureLog = await pyodide.runPythonAsync(`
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
