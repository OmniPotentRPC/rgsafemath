"""Two-rank gloo check that a sharded reduction is the full certified sum.

World size 1 cannot tell a local sum from an allgather. This process forks
before importing torch. Each rank reports the local shard size, the full
``repro_sum`` (the oracle is 3), and the elementwise placement.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import socket
import sys
import traceback
from datetime import timedelta


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _worker(rank: int, world: int, port: int, queue) -> None:
    try:
        import os

        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        import torch
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor

        from rgsafemath import torch_ops

        dist.init_process_group(
            "gloo", rank=rank, world_size=world, timeout=timedelta(seconds=60)
        )
        mesh = init_device_mesh("cpu", (world,))
        values = torch.tensor([1.0e16, 1.0, -1.0e16, 2.0], dtype=torch.float64)
        sharded = distribute_tensor(values, mesh, [Shard(0)])
        local = sharded.to_local()
        shard_sum = torch_ops.repro_sum(local).item()
        reduced = torch_ops.repro_sum(sharded)
        ones = torch.ones_like(values)
        dotted = torch_ops.repro_dot(
            sharded, distribute_tensor(ones, mesh, [Shard(0)])
        )
        element = torch.tensor([-1.0, -0.25, 0.25, 1.0], dtype=torch.float64)
        element_dt = distribute_tensor(element, mesh, [Shard(0)])
        erfcx_dt = torch_ops.erfcx(element_dt)
        erfcx_ref = torch_ops.erfcx(element).reshape(world, -1)[rank]
        block = torch.tensor([0.0, 1.0, -1.0, 0.5], dtype=torch.float64)
        lse_dt = torch_ops.log_sum_exp(distribute_tensor(block, mesh, [Shard(0)]))
        lse_ref = torch_ops.log_sum_exp(block)
        # K-dimension shards. Local products are 1e16 and -1e16. Their float
        # sum is 0. The full residual is -1 and the Ozaki point value is 0.
        factors = torch.tensor([[1.0e16, 1.0, -1.0e16, 0.0]], dtype=torch.float64)
        column = torch.ones(4, 1, dtype=torch.float64)
        zero_c = torch.zeros(1, 1, dtype=torch.float64)
        oz = torch_ops.ozaki2_matmul(
            distribute_tensor(factors, mesh, [Shard(1)]),
            distribute_tensor(column, mesh, [Shard(0)]),
        )
        residual = torch_ops.gemm_exact_residual(
            distribute_tensor(factors, mesh, [Shard(1)]),
            distribute_tensor(column, mesh, [Shard(0)]),
            distribute_tensor(zero_c, mesh, [Replicate()]),
        )
        # Partial("sum") redistributes with PyTorch's sum before the kernel.
        # The logical tensor sums to 0. The four stored partials sum to 1.
        if rank == 0:
            partial_local = torch.tensor([1.0e16, -1.0e16], dtype=torch.float64)
        else:
            partial_local = torch.tensor([1.0, 0.0], dtype=torch.float64)
        partial = DTensor.from_local(partial_local, mesh, [Partial()], run_check=False)
        reduced_partial = torch_ops.repro_sum(partial)
        partial_full_sum = torch_ops.repro_sum(partial.full_tensor()).item()
        gathered = [torch.empty_like(partial_local) for _ in range(world)]
        dist.all_gather(gathered, partial_local)
        partial_stored_sum = torch_ops.repro_sum(torch.cat(gathered)).item()
        queue.put(
            {
                "rank": rank,
                "local_numel": int(local.numel()),
                "local_sum": shard_sum,
                "repro_sum": reduced.to_local().item(),
                "repro_sum_placement": str(tuple(reduced.placements)),
                "repro_dot": dotted.to_local().item(),
                "repro_dot_placement": str(tuple(dotted.placements)),
                "erfcx_equal": bool(torch.equal(erfcx_dt.to_local(), erfcx_ref)),
                "erfcx_placement": str(tuple(erfcx_dt.placements)),
                "lse_equal": bool(torch.equal(lse_dt.to_local(), lse_ref)),
                "lse_placement": str(tuple(lse_dt.placements)),
                "ozaki": oz.to_local().reshape(-1)[0].item(),
                "ozaki_placement": str(tuple(oz.placements)),
                "residual": residual.to_local().reshape(-1)[0].item(),
                "residual_placement": str(tuple(residual.placements)),
                "partial_sum": reduced_partial.to_local().item(),
                "partial_placement": str(tuple(reduced_partial.placements)),
                "partial_full_sum": partial_full_sum,
                "partial_stored_sum": partial_stored_sum,
            }
        )
        dist.destroy_process_group()
    except Exception:
        queue.put({"rank": rank, "error": traceback.format_exc()})


def main() -> int:
    mp.set_start_method("fork")
    world = 2
    queue: mp.Queue = mp.Queue()
    port = _port()
    procs = [
        mp.Process(target=_worker, args=(rank, world, port, queue))
        for rank in range(world)
    ]
    for proc in procs:
        proc.start()
    reports = []
    for _ in range(world):
        try:
            reports.append(queue.get(timeout=90))
        except Exception as exc:  # noqa: BLE001 - the parent must not hang
            reports.append({"error": f"queue: {exc}"})
    for proc in procs:
        proc.join(timeout=30)
        if proc.is_alive():
            proc.terminate()
            reports.append({"error": "rank timed out"})
    reports.sort(key=lambda item: item.get("rank", -1))
    print(json.dumps(reports))
    bad_exit = [proc.exitcode for proc in procs if proc.exitcode not in (0, None)]
    if bad_exit or any("error" in item for item in reports):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
