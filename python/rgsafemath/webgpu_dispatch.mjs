// Device acquisition, buffer setup, submission, and readback.
// The node runner, the Chrome page, and the Python package import this file.
// A host kernel is never computed here.

const STORAGE = 0x80;
const COPY_SRC = 0x4;
const COPY_DST = 0x8;
const MAP_READ = 0x1;
const MAP_READ_MODE = 0x1;
const COMPUTE = 0x4;

const pipelineCache = new WeakMap();
const openedDevices = new WeakMap();

export async function openDevice(gpu) {
  if (!gpu) return null;
  const cached = openedDevices.get(gpu);
  if (cached) return cached;
  const adapter = await gpu.requestAdapter();
  if (!adapter) return null;
  const device = await adapter.requestDevice();
  const opened = { adapter, device };
  openedDevices.set(gpu, opened);
  return opened;
}

export async function shaderError(module) {
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === "error");
  if (!errors.length) return "";
  return errors.map((message) => `${message.lineNum}: ${message.message}`).join("\n");
}

async function cached(device, key, build) {
  let table = pipelineCache.get(device);
  if (!table) {
    table = new Map();
    pipelineCache.set(device, table);
  }
  if (table.has(key)) return table.get(key);
  const made = await build();
  table.set(key, made);
  return made;
}

function withTimeout(work, timeoutMs, label) {
  if (!timeoutMs) return work;
  return Promise.race([
    work,
    new Promise((_resolve, reject) => {
      setTimeout(() => reject(new Error(label + " timeout")), timeoutMs);
    }),
  ]);
}

async function compilePipeline(device, module, entryPoint, layout, timeoutMs) {
  const desc = { layout, compute: { module, entryPoint } };
  if (device.createComputePipelineAsync) {
    return withTimeout(
      device.createComputePipelineAsync(desc),
      timeoutMs,
      entryPoint + " pipeline",
    );
  }
  return device.createComputePipeline(desc);
}

export async function cachedPipelines(device, code, entries, timeoutMs = 120000) {
  const key = `auto\n${entries.join("\n")}\n${code}`;
  return cached(device, key, async () => {
    const module = device.createShaderModule({ code });
    const failed = await withTimeout(shaderError(module), timeoutMs, entries[0] + " module");
    if (failed) throw new Error(failed);
    const pipes = [];
    for (const entryPoint of entries) {
      pipes.push(await compilePipeline(device, module, entryPoint, "auto", timeoutMs));
    }
    return pipes;
  });
}

function storage(device, size, extra) {
  return device.createBuffer({
    size,
    usage: STORAGE | extra,
  });
}

async function mapCopy(device, encoder, source, size, timeoutMs) {
  const read = device.createBuffer({
    size,
    usage: MAP_READ | COPY_DST,
  });
  encoder.copyBufferToBuffer(source, 0, read, 0, size);
  device.queue.submit([encoder.finish()]);
  await withTimeout(device.queue.onSubmittedWorkDone(), timeoutMs, "submit");
  await withTimeout(read.mapAsync(MAP_READ_MODE), timeoutMs, "map");
  const raw = new Uint8Array(read.getMappedRange()).slice();
  read.unmap();
  read.destroy();
  return raw;
}

// One storage input, one storage output, one compute pass.
// The input size is the byte length. Sum2's parallel path has its own sizes.
export async function dispatchPair(device, pipeline, input, outBytes, workgroups) {
  const inBuf = storage(device, input.byteLength, COPY_DST);
  const outBuf = storage(device, outBytes, COPY_SRC);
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
  pass.dispatchWorkgroups(workgroups);
  pass.end();
  const raw = await mapCopy(device, encoder, outBuf, outBytes, 120000);
  inBuf.destroy();
  outBuf.destroy();
  return raw;
}

const SUM2_PAR = ["sum2_par_fill", "sum2_par_merge", "sum2_par_tail"];

// Fill uses four workgroups. Merge and tail use one. The input buffer is at least 16 bytes.
export async function dispatchSum2Par(device, code, input) {
  const pipes = await cachedPipelines(device, code, SUM2_PAR);
  const partial = storage(device, 320, COPY_DST | COPY_SRC);
  const inBuf = storage(device, Math.max(input.byteLength, 16), COPY_DST);
  device.queue.writeBuffer(partial, 0, new Uint8Array(320));
  device.queue.writeBuffer(inBuf, 0, input);
  const binds = pipes.map((pipe) =>
    device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: partial } },
      ],
    }),
  );
  const encoder = device.createCommandEncoder();
  pipes.forEach((pipe, index) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, binds[index]);
    pass.dispatchWorkgroups(SUM2_PAR[index] === "sum2_par_fill" ? 4 : 1);
    pass.end();
  });
  const raw = await mapCopy(device, encoder, partial, 8, 120000);
  inBuf.destroy();
  partial.destroy();
  return raw;
}

function reproPipelines(device, code, timeoutMs) {
  const key = `repro\n${code}`;
  return cached(device, key, async () => {
    const module = device.createShaderModule({ code });
    const failed = await withTimeout(shaderError(module), timeoutMs, "repro module");
    if (failed) throw new Error(failed);
    const layout = device.createBindGroupLayout({
      entries: [0, 1, 2, 3, 4].map((binding) => ({
        binding,
        visibility: COMPUTE,
        buffer: {
          type: binding === 2 || binding === 3 ? "storage" : "read-only-storage",
        },
      })),
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [layout],
    });
    return {
      layout,
      accum: await compilePipeline(device, module, "accum", pipelineLayout, timeoutMs),
      finish: await compilePipeline(device, module, "main", pipelineLayout, timeoutMs),
    };
  });
}

// ``accum``, then ``main``. The parameter word is three u32 values in a 16-byte buffer.
// Inputs are at least 8 bytes. The partial buffer is one 67-limb record per thread.
export async function dispatchRepro(device, code, count, mode, xs, ys) {
  const nthreads = count >= 64 ? 64 : Math.max(count, 1);
  const pipes = await reproPipelines(device, code, 120000);
  const own = [];
  const xPacked = xs && xs.byteLength ? xs : new Uint8Array(8);
  const yPacked = ys && ys.byteLength ? ys : new Uint8Array(8);
  const bx = storage(device, Math.max(xPacked.byteLength, 8), COPY_DST);
  const by = storage(device, Math.max(yPacked.byteLength, 8), COPY_DST);
  const params = new Uint32Array([count, nthreads, mode]);
  const bp = storage(device, 16, COPY_DST);
  const partial = storage(device, nthreads * (67 * 8 + 8), COPY_SRC);
  const bout = storage(device, 16, COPY_SRC);
  own.push(bx, by, bp, partial, bout);
  device.queue.writeBuffer(bx, 0, xPacked);
  device.queue.writeBuffer(by, 0, yPacked);
  device.queue.writeBuffer(bp, 0, params);
  const bind = device.createBindGroup({
    layout: pipes.layout,
    entries: [
      { binding: 0, resource: { buffer: bx } },
      { binding: 1, resource: { buffer: bp } },
      { binding: 2, resource: { buffer: partial } },
      { binding: 3, resource: { buffer: bout } },
      { binding: 4, resource: { buffer: by } },
    ],
  });
  const encoder = device.createCommandEncoder();
  const first = encoder.beginComputePass();
  first.setPipeline(pipes.accum);
  first.setBindGroup(0, bind);
  first.dispatchWorkgroups(Math.ceil(nthreads / 64), 1, 1);
  first.end();
  const second = encoder.beginComputePass();
  second.setPipeline(pipes.finish);
  second.setBindGroup(0, bind);
  second.dispatchWorkgroups(1, 1, 1);
  second.end();
  const raw = await mapCopy(device, encoder, bout, 16, 120000);
  for (const buf of own) buf.destroy();
  return raw;
}
