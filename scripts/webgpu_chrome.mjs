// Submit the packaged WGSL from headless Chrome.
// Stdout is the page text. A host kernel is never computed here.
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as delay } from "node:timers/promises";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "python", "rgsafemath");
const shaderF4 = readFileSync(join(root, "webgpu_kernels.wgsl"), "utf8");
const shaderF5 = readFileSync(join(root, "webgpu_repro.wgsl"), "utf8");
const shaderF64 = readFileSync(join(root, "webgpu_f64.wgsl"), "utf8");
const f64Cases = JSON.parse(readFileSync(join(here, "webgpu_f64_cases.json"), "utf8"));
const generated = spawnSync(
  process.env.RGSAFEMATH_PYTHON || "python3",
  [
    "-c",
    [
      "import importlib.util, json",
      "from pathlib import Path",
      "path = Path('python/rgsafemath/webgpu_prog.py')",
      "spec = importlib.util.spec_from_file_location('webgpu_prog', path)",
      "mod = importlib.util.module_from_spec(spec)",
      "spec.loader.exec_module(mod)",
      "cases = []",
      "for n, hexbits in ((5316, '40b4c40000000000'), (5318, '40b4c60000000000')):",
      "    ones = [1.0] * n",
      "    cases.append(['prog_main', mod.program_dot2(ones, ones), hexbits, f'dot2 n={n}'])",
      "print(json.dumps(cases))",
    ].join("\n"),
  ],
  {
    cwd: join(here, ".."),
    env: { ...process.env, PYTHONPATH: join(here, "..", "python") },
    encoding: "utf8",
  },
);
if (generated.status !== 0) {
  process.stderr.write(generated.stderr || "");
  process.stderr.write("could not build the long dot2 programs\n");
  process.exit(1);
}
for (const item of JSON.parse(generated.stdout)) f64Cases.push(item);

const page = `<!DOCTYPE html>
<meta charset="utf-8">
<pre id="out">pending</pre>
<script>
const shaderF4 = ${JSON.stringify(shaderF4)};
const shaderF5 = ${JSON.stringify(shaderF5)};
const shaderF64 = ${JSON.stringify(shaderF64)};
const f64Cases = ${JSON.stringify(f64Cases)};
const out = document.getElementById("out");

function f64bits(values) {
  return new Uint8Array(new Float64Array(values).buffer);
}

function readF64(bytes) {
  const copy = new Uint8Array(bytes);
  return new Float64Array(copy.buffer)[0];
}

function hexF64(bytes) {
  const copy = new Uint8Array(bytes);
  const view = new DataView(copy.buffer);
  const hi = view.getUint32(4, true).toString(16).padStart(8, "0");
  const lo = view.getUint32(0, true).toString(16).padStart(8, "0");
  return hi + lo;
}

async function shaderError(module) {
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === "error");
  if (!errors.length) return "";
  return errors.map((message) => message.lineNum + ": " + message.message).join(" | ");
}

async function runF4(device, code, entry, values, timeoutMs = 25000) {
  const module = device.createShaderModule({ code });
  const failed = await Promise.race([
    shaderError(module),
    new Promise((_, reject) => setTimeout(() => reject(new Error(entry + " module timeout")), timeoutMs)),
  ]);
  if (failed) throw new Error(entry + " compile " + failed);
  const pipeline = await Promise.race([
    device.createComputePipelineAsync({
      layout: "auto",
      compute: { module, entryPoint: entry },
    }),
    new Promise((_, reject) => setTimeout(() => reject(new Error(entry + " pipeline timeout")), timeoutMs)),
  ]);
  const payload = f64bits(values);
  const input = device.createBuffer({
    size: payload.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const output = device.createBuffer({
    size: 8,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: 8,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(input, 0, payload);
  const bind = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: output } },
    ],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bind);
  pass.dispatchWorkgroups(1);
  pass.end();
  encoder.copyBufferToBuffer(output, 0, readback, 0, 8);
  device.queue.submit([encoder.finish()]);
  await Promise.race([
    device.queue.onSubmittedWorkDone(),
    new Promise((_, reject) => setTimeout(() => reject(new Error(entry + " submit timeout")), timeoutMs)),
  ]);
  await Promise.race([
    readback.mapAsync(GPUMapMode.READ),
    new Promise((_, reject) => setTimeout(() => reject(new Error(entry + " map timeout")), timeoutMs)),
  ]);
  const raw = new Uint8Array(readback.getMappedRange()).slice();
  readback.unmap();
  // The GPU process still owns these until the map finishes. Dropping the
  // JavaScript wrappers early is the InstanceDropped loss.
  void pipeline;
  void input;
  void output;
  void bind;
  return { value: readF64(raw), hex: hexF64(raw) };
}

function sum2Cover(n) {
  if (n < 8) return 0;
  if (n < 16) return 8;
  const blocks = Math.floor(n / 16) * 16;
  return n - blocks >= 8 ? blocks + 8 : blocks;
}

function sum2FoldWords(n) {
  const pairs = [];
  if (n >= 16) {
    for (let lane = 0; lane < 8; lane += 1) pairs.push(lane, 8 + lane);
  }
  if (n >= 8) {
    for (let k = 0; k < 4; k += 1) pairs.push(k, k + 4);
    pairs.push(0, 2, 1, 3, 0, 1);
  }
  return new Uint32Array([pairs.length / 2, ...pairs]);
}

const sum2Pipes = new Map();
async function sum2Pipe(device, code, entry) {
  if (sum2Pipes.has(entry)) return sum2Pipes.get(entry);
  const module = device.createShaderModule({ code });
  const failed = await shaderError(module);
  if (failed) throw new Error(entry + " compile " + failed);
  const pipeline = await device.createComputePipelineAsync({
    layout: "auto",
    compute: { module, entryPoint: entry },
  });
  sum2Pipes.set(entry, pipeline);
  return pipeline;
}

async function sum2Dispatch(device, pipeline, entries) {
  const bind = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bind);
  pass.dispatchWorkgroups(1);
  pass.end();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  void bind;
  void pipeline;
}

async function runSum2Par(device, code, values) {
  const n = values.length;
  const partial = device.createBuffer({
    size: 320,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  const header = new Uint32Array(80);
  header[64] = sum2Cover(n);
  device.queue.writeBuffer(partial, 0, header);
  const payload = f64bits(values);
  const input = device.createBuffer({
    size: Math.max(payload.byteLength, 16),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(input, 0, payload);
  if (n >= 8) {
    const acc = await sum2Pipe(device, code, "sum2_par");
    await sum2Dispatch(device, acc, [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: partial } },
    ]);
    const foldWords = sum2FoldWords(n);
    const foldBuf = device.createBuffer({
      size: Math.max(foldWords.byteLength, 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(foldBuf, 0, foldWords);
    const fold = await sum2Pipe(device, code, "sum2_fold");
    await sum2Dispatch(device, fold, [
      { binding: 1, resource: { buffer: partial } },
      { binding: 2, resource: { buffer: foldBuf } },
    ]);
    void foldBuf;
  }
  const fin = await sum2Pipe(device, code, "sum2_finish");
  const bind = device.createBindGroup({
    layout: fin.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: partial } },
    ],
  });
  const readback = device.createBuffer({
    size: 8,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(fin);
  pass.setBindGroup(0, bind);
  pass.dispatchWorkgroups(1);
  pass.end();
  encoder.copyBufferToBuffer(partial, 0, readback, 0, 8);
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  await readback.mapAsync(GPUMapMode.READ);
  const raw = new Uint8Array(readback.getMappedRange()).slice();
  readback.unmap();
  void input;
  void partial;
  void bind;
  void fin;
  void readback;
  return { value: readF64(raw), hex: hexF64(raw) };
}

async function runF5(device, code, values, partner, mode) {
  const count = values.length;
  const nthreads = count >= 64 ? 64 : Math.max(count, 1);
  const module = device.createShaderModule({ code });
  const failed = await shaderError(module);
  if (failed) throw new Error("repro compile " + failed);
  const xs = f64bits(values);
  const ys = f64bits(partner && partner.length ? partner : [0]);
  const params = new Uint32Array([count, nthreads, mode]);
  const partialBytes = nthreads * (67 * 8 + 8);

  function storage(size, extra) {
    return device.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | extra,
    });
  }
  const bx = storage(xs.byteLength, GPUBufferUsage.COPY_DST);
  const by = storage(Math.max(ys.byteLength, 8), GPUBufferUsage.COPY_DST);
  const bp = storage(16, GPUBufferUsage.COPY_DST);
  const bpartial = storage(partialBytes, GPUBufferUsage.COPY_SRC);
  const bout = storage(16, GPUBufferUsage.COPY_SRC);
  device.queue.writeBuffer(bx, 0, xs);
  device.queue.writeBuffer(by, 0, ys);
  device.queue.writeBuffer(bp, 0, params);
  const layout = device.createBindGroupLayout({
    entries: [0, 1, 2, 3, 4].map((binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type: binding === 2 || binding === 3 ? "storage" : "read-only-storage" },
    })),
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const bind = device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: { buffer: bx } },
      { binding: 1, resource: { buffer: bp } },
      { binding: 2, resource: { buffer: bpartial } },
      { binding: 3, resource: { buffer: bout } },
      { binding: 4, resource: { buffer: by } },
    ],
  });
  function pipeline(entry) {
    return device.createComputePipeline({
      layout: pipelineLayout,
      compute: { module, entryPoint: entry },
    });
  }
  const accum = pipeline("accum");
  const reduce = pipeline("main");
  const encoder = device.createCommandEncoder();
  const first = encoder.beginComputePass();
  first.setPipeline(accum);
  first.setBindGroup(0, bind);
  first.dispatchWorkgroups(Math.ceil(nthreads / 64));
  first.end();
  const second = encoder.beginComputePass();
  second.setPipeline(reduce);
  second.setBindGroup(0, bind);
  second.dispatchWorkgroups(1);
  second.end();
  const readback = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  encoder.copyBufferToBuffer(bout, 0, readback, 0, 16);
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  await readback.mapAsync(GPUMapMode.READ);
  const raw = new Uint8Array(readback.getMappedRange()).slice();
  readback.unmap();
  const value = readF64(raw);
  const flagCopy = new Uint8Array(raw);
  const flags = new Uint32Array(flagCopy.buffer)[2];
  return { value, flags };
}

const f64Pipes = new Map();
async function runWords(device, code, entry, words) {
  let pipeline = f64Pipes.get(entry);
  if (!pipeline) {
    const module = device.createShaderModule({ code });
    const failed = await shaderError(module);
    if (failed) throw new Error(entry + " compile " + failed);
    pipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module, entryPoint: entry },
    });
    f64Pipes.set(entry, pipeline);
  }
  const payload = new Uint32Array(words);
  const input = device.createBuffer({
    size: payload.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const output = device.createBuffer({
    size: 12,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: 12,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(input, 0, payload);
  const bind = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: output } },
    ],
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bind);
  pass.dispatchWorkgroups(1);
  pass.end();
  encoder.copyBufferToBuffer(output, 0, readback, 0, 12);
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  await readback.mapAsync(GPUMapMode.READ);
  const raw = new Uint8Array(readback.getMappedRange()).slice();
  readback.unmap();
  input.destroy();
  output.destroy();
  readback.destroy();
  void pipeline;
  void bind;
  const status = new DataView(raw.buffer, raw.byteOffset, raw.byteLength).getUint32(8, true);
  if (status !== 0) throw new Error("status " + status);
  return hexF64(raw.subarray(0, 8));
}

const lines = [];
function say(text) {
  lines.push(text);
  out.textContent = lines.join("\\n");
}
async function attempt(label, fn) {
  say(label + " start");
  try {
    const value = await fn();
    say(label + " " + value);
  } catch (err) {
    say(label + " error " + (err && err.message ? err.message : err));
  }
}
(async () => {
  try {
    if (!navigator.gpu) {
      say("no navigator.gpu");
      return;
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      say("adapter null");
      return;
    }
    const info = adapter.info || {};
    say("adapter present");
    say("vendor " + (info.vendor || ""));
    say("architecture " + (info.architecture || ""));
    say("device " + (info.device || ""));
    say("description " + (info.description || ""));
    say("isFallbackAdapter " + String(info.isFallbackAdapter));
    const device = await adapter.requestDevice();
    say("device ok");
    device.lost.then((info) => {
      say("device lost " + (info && info.message ? info.message : info));
    });
    const tile = [];
    for (let i = 0; i < 8; i += 1) tile.push(1e16, 1, -1e16);
    const only = (location.hash || "").replace("#", "");
    if (only === "sum2") {
      await attempt("f4_sum2", async () => (await runF4(device, shaderF4, "sum2_main", tile)).value);
      await attempt("f4_sum2_par", async () => (await runSum2Par(device, shaderF4, tile)).value);
      const varied = [];
      for (let i = 0; i < 24; i += 1) varied.push((i + 1) * 0.1);
      await attempt("f4_sum2_par_hex", async () => (await runSum2Par(device, shaderF4, varied)).hex);
      const short = [];
      for (let i = 0; i < 9; i += 1) short.push(1e16 + i);
      await attempt("f4_sum2_par_short", async () => (await runSum2Par(device, shaderF4, short)).hex);
      await attempt("f4_sum2_overflow", async () =>
        (await runF4(device, shaderF4, "sum2_main", [1e308, 1e308])).hex);
      say("done");
      return;
    }
    if (only === "f64") {
      let failed = 0;
      for (const item of f64Cases) {
        const got = await runWords(device, shaderF64, item[0], item[1]);
        if (got !== item[2]) {
          failed += 1;
          say("f64 MISMATCH " + item[3] + " " + got + " " + item[2]);
        } else {
          say("f64 " + item[3] + " " + got);
        }
      }
      say("f64 failed " + failed);
      say("done");
      return;
    }
    await attempt("f4_repro_sum", async () => (await runF4(device, shaderF4, "main", tile)).value);
    const wide = [];
    for (let i = 0; i < 1000; i += 1) wide.push(1e16, 1, -1e16, 0.5);
    await attempt("f5_repro_sum", async () => {
      const got = await runF5(device, shaderF5, wide, [0], 0);
      return got.value + " flags " + got.flags;
    });
    await attempt("f5_repro_dot", async () => {
      const got = await runF5(device, shaderF5, [1e16, 1, -1e16], [1, 1, 1], 1);
      return got.value + " flags " + got.flags;
    });
    await attempt("f5_huge", async () => {
      const got = await runF5(device, shaderF5, [1e200], [1e200], 1);
      return got.value + " flags " + got.flags;
    });
  } catch (err) {
    say("error " + (err && err.stack ? err.stack : err));
  }
  say("done");
})();
</script>
`;

const probePage = `<!DOCTYPE html><pre id="out">pending</pre><script>
const out = document.getElementById("out");
setTimeout(() => { if (out.textContent === "pending" || out.textContent === "gpu=true") out.textContent = "timeout"; }, 7000);
(async () => {
  if (!navigator.gpu) { out.textContent = "no navigator.gpu"; return; }
  out.textContent = "gpu=true";
  const adapter = await navigator.gpu.requestAdapter();
  const info = adapter && adapter.info || {};
  out.textContent = adapter
    ? "adapter present " + [info.vendor, info.architecture, "fallback=" + info.isFallbackAdapter].join(" ")
    : "adapter null";
})();
</script>`;

const dir = mkdtempSync(join(tmpdir(), "rgsafemath-webgpu-"));
const htmlPath = join(dir, "page.html");
const probePath = join(dir, "probe.html");
const profile = join(dir, "profile");
writeFileSync(htmlPath, page);
writeFileSync(probePath, probePage);

const shaderFlags = [
  "--use-angle=swiftshader",
  "--enable-unsafe-webgpu",
  "--enable-features=Vulkan",
  "--ignore-gpu-blocklist",
  "--disable-gpu-watchdog",
];
const probeSets = [
  ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--use-vulkan=swiftshader"],
  ["--enable-unsafe-webgpu", "--enable-features=WebGPU,Vulkan", "--use-vulkan=swiftshader"],
  ["--enable-unsafe-webgpu", "--use-gl=angle", "--use-angle=swiftshader"],
  ["--enable-unsafe-webgpu", "--enable-features=WebGPU"],
  shaderFlags,
];

function chromeBinary() {
  if (process.env.CHROME) return process.env.CHROME;
  // The google-chrome name on this image is a wrapper that injects its own
  // debugging port. The stable binary keeps the script's port and profile.
  if (existsSync("/usr/bin/google-chrome-stable")) return "/usr/bin/google-chrome-stable";
  return "google-chrome";
}

function launch(flags, port) {
  return spawn(
    chromeBinary(),
    [
      "--headless=new",
      "--no-sandbox",
      "--disable-dev-shm-usage",
      "--disable-gpu-sandbox",
      "--disable-gpu-watchdog",
      "--allow-file-access-from-files",
      "--user-data-dir=" + profile,
      "--remote-debugging-port=" + port,
      ...flags,
      "about:blank",
    ],
    { stdio: "ignore" },
  );
}

async function browserEndpoint(port) {
  for (let attempt = 0; attempt < 40; attempt += 1) {
    try {
      const version = await fetch(`http://127.0.0.1:${port}/json/version`).then((res) => res.json());
      if (version.webSocketDebuggerUrl) return version.webSocketDebuggerUrl;
    } catch {
      // Chrome is still binding the port.
    }
    await delay(250);
  }
  throw new Error("chrome debugging port did not open");
}

async function runOnce(flags, filePath, budget, until) {
  rmSync(profile, { recursive: true, force: true });
  const port = 9222;
  const chrome = launch(flags, port);
  try {
    const endpoint = await browserEndpoint(port);
    const version = new WebSocket(endpoint);
    await new Promise((resolve, reject) => {
      version.addEventListener("open", resolve);
      version.addEventListener("error", () => reject(new Error("debugger socket failed")));
    });
    let next = 0;
    const pending = new Map();
    version.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && pending.has(message.id)) {
        pending.get(message.id)(message);
        pending.delete(message.id);
      }
    });
    const send = (method, params = {}) =>
      new Promise((resolve) => {
        const id = ++next;
        pending.set(id, resolve);
        version.send(JSON.stringify({ id, method, params }));
      });
    const created = await send("Target.createTarget", { url: "file://" + filePath });
    const targetId = created.result.targetId;
    await delay(300);
    const listed = await fetch(`http://127.0.0.1:${port}/json/list`).then((res) => res.json());
    const pageTarget = listed.find((item) => item.id === targetId);
    const socket = new WebSocket(pageTarget.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      socket.addEventListener("open", resolve);
      socket.addEventListener("error", () => reject(new Error("page socket failed")));
    });
    let pageNext = 0;
    const pagePending = new Map();
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && pagePending.has(message.id)) {
        pagePending.get(message.id)(message);
        pagePending.delete(message.id);
      }
    });
    const pageSend = (method, params = {}) =>
      new Promise((resolve) => {
        const id = ++pageNext;
        pagePending.set(id, resolve);
        socket.send(JSON.stringify({ id, method, params }));
      });
    let text = "pending";
    const rounds = budget || 200;
    for (let attempt = 0; attempt < rounds; attempt += 1) {
      const evaluated = await pageSend("Runtime.evaluate", {
        expression: "document.getElementById('out').textContent",
        returnByValue: true,
      });
      text = evaluated.result?.result?.value ?? "";
      if (until(text)) break;
      await delay(500);
    }
    socket.close();
    version.close();
    return text;
  } finally {
    chrome.kill("SIGKILL");
    await delay(200);
  }
}

const probeUntil = (text) =>
  text.startsWith("adapter present") ||
  text === "timeout" ||
  text.startsWith("adapter null") ||
  text.startsWith("no navigator");
const shaderUntil = (text) =>
  text.includes("\ndone") ||
  text.endsWith("done") ||
  text.startsWith("adapter null") ||
  text.startsWith("no navigator");
const sum2Only = process.env.RGSAFEMATH_CHROME_SUM2_ONLY === "1";
if (!sum2Only) for (const flags of probeSets) {
  let text = "chrome did not start";
  try {
    text = await runOnce(flags, probePath, 20, probeUntil);
  } catch (err) {
    text = "error " + (err && err.message ? err.message : err);
  }
  process.stdout.write("probe " + flags.join(" ") + "\n" + text + "\n");
}
let last = "chrome did not start";
if (!sum2Only) {
  try {
    last = await runOnce(shaderFlags, htmlPath, 200, shaderUntil);
  } catch (err) {
    last = "error " + (err && err.stack ? err.stack : err);
  }
  process.stdout.write("shaders " + shaderFlags.join(" ") + "\n" + last + "\n");
}
let sum2 = "not run";
try {
  sum2 = await runOnce(shaderFlags, htmlPath + "#sum2", 600, shaderUntil);
} catch (err) {
  sum2 = "error " + (err && err.message ? err.message : err);
}
process.stdout.write("sum2-only " + shaderFlags.join(" ") + "\n" + sum2 + "\n");
let f64 = "not run";
if (!sum2Only) {
  try {
    f64 = await runOnce(shaderFlags, htmlPath + "#f64", 1600, shaderUntil);
  } catch (err) {
    f64 = "error " + (err && err.message ? err.message : err);
  }
  process.stdout.write("f64-only " + shaderFlags.join(" ") + "\n" + f64 + "\n");
}
rmSync(dir, { recursive: true, force: true });
const sum2Ok = /(?:^|\n)f4_sum2 [-+0-9.eE]+(?:\n|$)/.test(sum2) && /(?:^|\n)f4_sum2_par [-+0-9.eE]+(?:\n|$)/.test(sum2) && /f4_sum2_par_hex 403e000000000001/.test(sum2) && /f4_sum2_par_short 4373fbe85edc9002/.test(sum2);
const overflowOk = /f4_sum2_overflow fff8000000000000/.test(sum2);
const f64Ok = sum2Only || (/f64 failed 0(?:\n|$)/.test(f64) && /f64 dot2 cancel3 3ff0000000000000/.test(f64) && /f64 dot2 n=5316 40b4c40000000000/.test(f64) && /f64 dot2 n=5318 40b4c60000000000/.test(f64) && /f64 erfcx 3ff0000000000000 3fdb5d8780f956b2/.test(f64) && /f64 erfcx_deriv 3ff0000000000000 bfd17c4e3f17c050/.test(f64) && !f64.includes("MISMATCH"));
if (!sum2Ok || !overflowOk || !f64Ok) {
  process.exitCode = 1;
} else if (!sum2Only && !last.includes("f4_repro_sum") && !last.includes("f5_repro_sum")) {
  process.exitCode = last.includes("adapter present") || last.includes("adapter null") || last.includes("no navigator.gpu") ? 0 : 1;
}
