// Import rgsafemath.webgpu from Pyodide inside headless Chrome on SwiftShader.
import { createServer } from "node:http";
import { readFileSync, existsSync, mkdtempSync } from "node:fs";
import { spawn } from "node:child_process";
import { extname, join } from "node:path";
import { tmpdir } from "node:os";

const [pyodideDir, wheel, script] = process.argv.slice(2);
if (!pyodideDir || !wheel || !script) {
  console.error("usage: node scripts/pyodide_webgpu_chrome.mjs PYODIDE_DIR WHEEL PROBE.py");
  process.exit(2);
}
const wheelName = wheel.split("/").pop();
const chromeBin = process.env.CHROME || "/usr/bin/google-chrome-stable";
const types = {
  ".html": "text/html",
  ".mjs": "text/javascript",
  ".js": "text/javascript",
  ".wasm": "application/wasm",
  ".json": "application/json",
};
const html = `<!doctype html>
<pre id="out">pending</pre>
<script type="module">
  const out = document.getElementById("out");
  const lines = [];
  const say = (text) => {
    lines.push(text);
    out.textContent = lines.join("\\n");
  };
  try {
    const { loadPyodide } = await import("/pyodide/pyodide.mjs");
    const py = await loadPyodide({
      indexURL: "/pyodide/",
      packageBaseUrl: "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/",
      stdout: say,
      stderr: say,
    });
    say("pyodide " + py.version + " jspi " + typeof WebAssembly.Suspending);
    await py.loadPackage(["micropip", "numpy"]);
    const wheelBytes = new Uint8Array(await (await fetch("/wheel")).arrayBuffer());
    py.FS.writeFile("/tmp/${wheelName}", wheelBytes);
    await py.runPythonAsync(
      "import micropip\\nawait micropip.install('emfs:/tmp/${wheelName}',deps=False)",
    );
    const source = await (await fetch("/script.py")).text();
    await py.runPythonAsync(source);
    say("done");
  } catch (error) {
    const detail = error && error.stack ? error.stack : error;
    say("error " + detail);
    say("done");
  }
</script>`;
const server = createServer((req, res) => {
  const url = req.url.split("?")[0];
  let body;
  let type = "application/octet-stream";
  if (url === "/") {
    body = html;
    type = "text/html";
  } else if (url === "/wheel") {
    body = readFileSync(wheel);
  } else if (url === "/script.py") {
    body = readFileSync(script);
    type = "text/plain";
  } else if (url.startsWith("/pyodide/")) {
    const file = join(pyodideDir, url.slice(9));
    if (!existsSync(file)) {
      res.writeHead(404);
      res.end();
      return;
    }
    body = readFileSync(file);
    type = types[extname(file)] || type;
  } else {
    res.writeHead(404);
    res.end();
    return;
  }
  res.writeHead(200, { "content-type": type });
  res.end(body);
});
await new Promise((resolve) => server.listen(8766, "127.0.0.1", resolve));
const profile = mkdtempSync(join(tmpdir(), "pywebgpu-"));
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const chrome = spawn(
  chromeBin,
  [
    "--headless=new",
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--user-data-dir=" + profile,
    "--remote-debugging-port=9334",
    "--use-angle=swiftshader",
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan",
    "--ignore-gpu-blocklist",
    "--disable-gpu-watchdog",
    "http://127.0.0.1:8766/",
  ],
  { stdio: "ignore" },
);
let text = "";
try {
  let page;
  for (let i = 0; i < 60 && !page; i++) {
    await delay(500);
    try {
      page = (await (await fetch("http://127.0.0.1:9334/json/list")).json()).find((tab) =>
        tab.url.includes("8766"),
      );
    } catch {
      // Chrome is still binding the debugging port.
    }
  }
  if (!page) throw new Error("chrome debugging port did not open");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve);
    ws.addEventListener("error", () => reject(new Error("chrome websocket failed")));
  });
  let id = 0;
  const pending = new Map();
  ws.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (pending.has(message.id)) {
      pending.get(message.id)(message);
      pending.delete(message.id);
    }
  });
  const send = (method, params) =>
    new Promise((resolve) => {
      pending.set(++id, resolve);
      ws.send(JSON.stringify({ id, method, params }));
    });
  for (let i = 0; i < 1200; i++) {
    const got = await send("Runtime.evaluate", {
      expression: "document.getElementById('out').textContent",
      returnByValue: true,
    });
    text = got.result?.result?.value ?? "";
    if (/(^|\n)done$/.test(text)) break;
    await delay(500);
  }
} catch (error) {
  text += `\nerror ${error && error.stack ? error.stack : error}`;
} finally {
  chrome.kill("SIGKILL");
  await delay(200);
  server.close();
  server.closeAllConnections();
}
console.log(text);
const typeError = /TypeError/.test(text);
const matched = /(^|\n)webgpu python failed 0(\n|$)/.test(text);
process.exit(matched && !typeError ? 0 : 1);
