// Load a wheel in Pyodide 314 and run scripts/wasm_verify.py.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const entry = process.env.PYODIDE_ENTRY;
if (!entry) {
  console.error("PYODIDE_ENTRY must point at pyodide.mjs");
  process.exit(2);
}
const wheel = process.argv[2];
const script = process.argv[3];
if (!wheel || !script) {
  console.error("usage: node scripts/wasm_verify.mjs WHEEL wasm_verify.py");
  process.exit(2);
}
const { loadPyodide } = await import(pathToFileURL(entry).href);
const pyodide = await loadPyodide({
  stdout: (line) => console.error(line),
  stderr: (line) => console.error(line),
});
await pyodide.loadPackage(["micropip", "numpy"]);
const wheelName = wheel.split("/").pop();
pyodide.FS.writeFile(`/tmp/${wheelName}`, readFileSync(wheel));
pyodide.FS.writeFile("/tmp/wasm_verify.py", readFileSync(script));
await pyodide.runPythonAsync(`
import micropip
await micropip.install("emfs:/tmp/${wheelName}", deps=False)
`);
const text = await pyodide.runPythonAsync(`
import io, contextlib, runpy
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    runpy.run_path("/tmp/wasm_verify.py", run_name="__main__")
buf.getvalue()
`);
process.stdout.write(String(text));
