// One WebGPU process for rgsafemath. Stdout is raw little-endian f64.
// Exit 3 means no adapter. A host kernel is never run from this file.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

import {
  cachedPipelines,
  dispatchDot2Lanes,
  dispatchPair,
  dispatchSum2Par,
  openDevice,
} from "./webgpu_dispatch.mjs";

const absent =
  "WebGPU is absent. CUDA and HIP are not part of this WebAssembly build. " +
  "Their libraries are not loaded, and no host result is substituted.";

const spec = process.env.RGSAFEMATH_WEBGPU_MODULE || "webgpu";
let webgpu;
try {
  const href =
    spec.startsWith("/") || spec.startsWith("file:")
      ? spec.startsWith("file:")
        ? spec
        : pathToFileURL(spec).href
      : spec;
  webgpu = await import(href);
} catch (err) {
  console.error(absent);
  console.error(err && err.message ? err.message : String(err));
  process.exit(3);
}

const { create } = webgpu;
const gpu = create(["backend=vulkan"]);
globalThis.__rgsafemathWebgpu = gpu;

if (process.argv[2] === "--probe") {
  const opened = await openDevice(gpu);
  if (!opened) {
    console.error(absent);
    process.exit(3);
  }
  process.exit(0);
}

const shaderPath = process.argv[2];
const entryPoint = process.argv[3];
const inputPaths = process.argv.slice(4);
if (!shaderPath || !entryPoint || inputPaths.length === 0) {
  console.error("usage: webgpu_run.mjs <shader.wgsl> <entry> <input.bin> [more.bin]");
  process.exit(2);
}
const code = readFileSync(shaderPath, "utf8");
const inputs = inputPaths.map((inputPath) => {
  const input = readFileSync(inputPath);
  if (input.byteLength === 0 || input.byteLength % 8 !== 0) {
    console.error(`input ${inputPath} is not a non-empty multiple of 8 bytes`);
    process.exit(2);
  }
  return input;
});

const opened = await openDevice(gpu);
if (!opened) {
  console.error(absent);
  process.exit(3);
}
const { device } = opened;
const programEntries = new Set(["dot2", "dot2_lanes", "erfcx", "erfcx_deriv"]);
const outBytes = programEntries.has(entryPoint) ? 12 : 8;

try {
  const parts = [];
  let pipeline = null;
  if (entryPoint !== "sum2_par") {
    const pipes = await cachedPipelines(device, code, [entryPoint]);
    pipeline = pipes[0];
  }
  for (const input of inputs) {
    const raw =
      entryPoint === "sum2_par"
        ? await dispatchSum2Par(device, code, input)
        : entryPoint === "dot2_lanes"
          ? await dispatchDot2Lanes(device, code, input)
          : await dispatchPair(device, pipeline, input, outBytes, 1);
    if (outBytes === 12 && raw.length >= 12) {
      const status = new DataView(raw.buffer, raw.byteOffset, raw.byteLength).getUint32(8, true);
      if (status !== 0) {
        console.error("WebGPU program status " + status);
        process.exit(1);
      }
    }
    parts.push(Buffer.from(raw));
  }
  const output = Buffer.concat(parts);
  if (!process.stdout.write(output)) {
    await new Promise((resolve) => process.stdout.once("drain", resolve));
  }
} catch (err) {
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
}
