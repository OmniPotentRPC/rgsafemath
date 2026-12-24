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
  const parallel = entryPoint === "sum2_par";
  const entryNames = parallel ? ["sum2_par_fill", "sum2_par_merge", "sum2_par_tail"] : [entryPoint];
  const pipelines = entryNames.map((name) =>
    device.createComputePipeline({
      layout: "auto",
      compute: { module, entryPoint: name },
    }),
  );
  const pipeline = pipelines[0];
  const outBytes =
    entryPoint === "dot2" || entryPoint === "erfcx" || entryPoint === "erfcx_deriv" ? 12 : 8;
  const parts = [];
  for (const input of inputs) {
    if (parallel) {
      const stateBytes = 320;
      const partialBuf = device.createBuffer({
        size: stateBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      const inBuf = device.createBuffer({
        size: input.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(partialBuf, 0, new Uint8Array(stateBytes));
      device.queue.writeBuffer(inBuf, 0, input);
      const binds = pipelines.map((pipe) =>
        device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: inBuf } },
            { binding: 1, resource: { buffer: partialBuf } },
          ],
        }),
      );
      const readBuf = device.createBuffer({
        size: 8,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const encoder = device.createCommandEncoder();
      pipelines.forEach((pipe, index) => {
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, binds[index]);
        pass.dispatchWorkgroups(entryNames[index] === "sum2_par_fill" ? 4 : 1);
        pass.end();
      });
      encoder.copyBufferToBuffer(partialBuf, 0, readBuf, 0, 8);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await readBuf.mapAsync(GPUMapMode.READ);
      parts.push(Buffer.from(new Uint8Array(readBuf.getMappedRange())));
      readBuf.unmap();
      continue;
    }
    const inBuf = device.createBuffer({
      size: input.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const outBuf = device.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = device.createBuffer({
      size: outBytes,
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
    encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readBuf.mapAsync(GPUMapMode.READ);
    // Copy before unmap. The mapped range is detached by unmap.
    const raw = Buffer.from(new Uint8Array(readBuf.getMappedRange()));
    readBuf.unmap();
    if (outBytes === 12 && raw.readUInt32LE(8) !== 0) {
      console.error("WebGPU program status " + raw.readUInt32LE(8));
      process.exit(1);
    }
    parts.push(raw);
  }
  const output = Buffer.concat(parts);
  if (!process.stdout.write(output)) {
    await new Promise((resolve) => process.stdout.once("drain", resolve));
  }
} catch (err) {
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
}
