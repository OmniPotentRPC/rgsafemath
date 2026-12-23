// One WebGPU process for rgsafemath. Stdout is raw little-endian f64.
// Exit 3 means no adapter. A host kernel is never run from this file.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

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

const { create, globals } = webgpu;
const { GPUBufferUsage, GPUMapMode } = globals;

if (process.argv[2] === "--probe") {
  const probe = create(["backend=vulkan"]);
  globalThis.__rgsafemathWebgpu = probe;
  const found = await probe.requestAdapter();
  if (!found) {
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

// Read inputs before creating the device. A gap after requestAdapter
// lets Dawn drop the process before requestDevice resolves.
const gpu = create(["backend=vulkan"]);
globalThis.__rgsafemathWebgpu = gpu;
const adapter = await gpu.requestAdapter();
if (!adapter) {
  console.error(absent);
  process.exit(3);
}
const device = await adapter.requestDevice();
try {
  const module = device.createShaderModule({ code });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === "error");
  if (errors.length) {
    console.error(errors.map((message) => `${message.lineNum}: ${message.message}`).join("\n"));
    process.exit(2);
  }
  const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint },
  });
  const parts = [];
  for (const input of inputs) {
    const inBuf = device.createBuffer({
      size: input.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const outBuf = device.createBuffer({
      size: 8,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = device.createBuffer({
      size: 8,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(inBuf, 0, input);
    const bind = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, 8);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readBuf.mapAsync(GPUMapMode.READ);
    // Copy before unmap. The mapped range is detached by unmap.
    parts.push(Buffer.from(new Uint8Array(readBuf.getMappedRange())));
    readBuf.unmap();
  }
  const output = Buffer.concat(parts);
  if (!process.stdout.write(output)) {
    await new Promise((resolve) => process.stdout.once("drain", resolve));
  }
} catch (err) {
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
}
