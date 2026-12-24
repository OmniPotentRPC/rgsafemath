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
  const outBytes = entryPoint === "prog_main" ? 12 : 8;
  const parts = [];
  const sum2Cover = (n) => {
    if (n < 8) return 0;
    if (n < 16) return 8;
    const blocks = Math.floor(n / 16) * 16;
    return n - blocks >= 8 ? blocks + 8 : blocks;
  };
  const sum2FoldWords = (n) => {
    const pairs = [];
    if (n >= 16) {
      for (let lane = 0; lane < 8; lane += 1) pairs.push(lane, 8 + lane);
    }
    if (n >= 8) {
      for (let k = 0; k < 4; k += 1) pairs.push(k, k + 4);
      pairs.push(0, 2, 1, 3, 0, 1);
    }
    return new Uint32Array([pairs.length / 2, ...pairs]);
  };
  const pipelines = new Map();
  const entryPipe = async (entry) => {
    if (pipelines.has(entry)) return pipelines.get(entry);
    const made = device.createComputePipeline({
      layout: "auto",
      compute: { module, entryPoint: entry },
    });
    pipelines.set(entry, made);
    return made;
  };
  for (const input of inputs) {
    if (entryPoint === "sum2_par") {
      const n = input.byteLength / 8;
      const partial = Buffer.alloc(320);
      partial.writeUInt32LE(sum2Cover(n), 64 * 4);
      const partialBuf = device.createBuffer({
        size: partial.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      const inBuf = device.createBuffer({
        size: input.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(partialBuf, 0, partial);
      device.queue.writeBuffer(inBuf, 0, input);
      if (n >= 8) {
        const acc = await entryPipe("sum2_par");
        const accBind = device.createBindGroup({
          layout: acc.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: inBuf } },
            { binding: 1, resource: { buffer: partialBuf } },
          ],
        });
        const accEnc = device.createCommandEncoder();
        const accPass = accEnc.beginComputePass();
        accPass.setPipeline(acc);
        accPass.setBindGroup(0, accBind);
        accPass.dispatchWorkgroups(1);
        accPass.end();
        device.queue.submit([accEnc.finish()]);
        await device.queue.onSubmittedWorkDone();
        const foldWords = Buffer.from(sum2FoldWords(n).buffer);
        const foldBuf = device.createBuffer({
          size: foldWords.byteLength,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(foldBuf, 0, foldWords);
        const fold = await entryPipe("sum2_fold");
        const foldBind = device.createBindGroup({
          layout: fold.getBindGroupLayout(0),
          entries: [
            { binding: 1, resource: { buffer: partialBuf } },
            { binding: 2, resource: { buffer: foldBuf } },
          ],
        });
        const foldEnc = device.createCommandEncoder();
        const foldPass = foldEnc.beginComputePass();
        foldPass.setPipeline(fold);
        foldPass.setBindGroup(0, foldBind);
        foldPass.dispatchWorkgroups(1);
        foldPass.end();
        device.queue.submit([foldEnc.finish()]);
        await device.queue.onSubmittedWorkDone();
      }
      const fin = await entryPipe("sum2_finish");
      const finBind = device.createBindGroup({
        layout: fin.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inBuf } },
          { binding: 1, resource: { buffer: partialBuf } },
        ],
      });
      const readBuf = device.createBuffer({
        size: 8,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      const finEnc = device.createCommandEncoder();
      const finPass = finEnc.beginComputePass();
      finPass.setPipeline(fin);
      finPass.setBindGroup(0, finBind);
      finPass.dispatchWorkgroups(1);
      finPass.end();
      finEnc.copyBufferToBuffer(partialBuf, 0, readBuf, 0, 8);
      device.queue.submit([finEnc.finish()]);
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
