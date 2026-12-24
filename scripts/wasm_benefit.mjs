import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const pyodideEntry = process.env.PYODIDE_ENTRY;
const wheel = process.argv[2];
const script = process.argv[3];
const outPath = process.argv[4];
if (!pyodideEntry || !wheel || !script) {
  console.error(
    "usage: PYODIDE_ENTRY=... node scripts/wasm_benefit.mjs WHEEL SCRIPT.py [OUT.json]",
  );
  process.exit(2);
}
const { loadPyodide } = await import(pathToFileURL(pyodideEntry).href);
const pyodide = await loadPyodide();
await pyodide.loadPackage(["micropip", "numpy"]);
const wheelName = wheel.split("/").pop();
pyodide.FS.writeFile(`/tmp/${wheelName}`, readFileSync(wheel));
pyodide.FS.writeFile("/tmp/wasm_benefit.py", readFileSync(script));
await pyodide.runPythonAsync(`
import micropip
await micropip.install("emfs:/tmp/${wheelName}", deps=False)
`);
const text = await pyodide.runPythonAsync(`
import io, contextlib, runpy
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    runpy.run_path("/tmp/wasm_benefit.py", run_name="__main__")
buf.getvalue()
`);
const body = text.endsWith("\n") ? text : text + "\n";
if (outPath) {
  writeFileSync(outPath, body);
} else {
  process.stdout.write(body);
}
