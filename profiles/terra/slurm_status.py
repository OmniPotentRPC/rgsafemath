#!/usr/bin/env python3
"""Snakemake cluster-generic Slurm status helper for rg.terra.

Queries squeue first and falls back to the atomic exit-code sidecar under
.snakemake/slurm_status/<jobid>.rc when slurmctld purges finished jobs after
MinJobAge=30s.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ACTIVE_STATES = {
    "PENDING",
    "CONFIGURING",
    "RUNNING",
    "COMPLETING",
    "STAGE_OUT",
    "SUSPENDED",
    "SIGNALING",
    "RESIZING",
    "REQUEUED",
    "SPECIAL_EXIT",
}

FAIL_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "CANCELLED+",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


def read_rc(status_dir: Path, jobid: str) -> str | None:
    rc_file = status_dir / f"{jobid}.rc"
    if not rc_file.is_file():
        return None
    text = rc_file.read_text(encoding="utf-8").strip()
    if text == "0":
        return "success"
    return "failed"


def job_age_seconds(status_dir: Path, jobid: str) -> float:
    sub_file = status_dir / f"{jobid}.submitted"
    if not sub_file.is_file():
        return 9999.0
    try:
        return max(0.0, time.time() - float(sub_file.read_text(encoding="utf-8").strip()))
    except ValueError:
        return 9999.0


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("usage: slurm_status.py <jobid>\n")
        return 2

    jobid = sys.argv[1].strip()
    status_dir = Path.cwd().resolve() / ".snakemake" / "slurm_status"

    try:
        proc = subprocess.run(
            ["squeue", "-h", "-j", jobid, "-o", "%T", "--states=all"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        print("running")
        return 0

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode == 0 and lines:
        state = lines[0].split()[0].upper()
        if state == "COMPLETED":
            rc_verdict = read_rc(status_dir, jobid)
            print(rc_verdict or "success")
            return 0
        if state in FAIL_STATES or state.startswith("CANCELLED"):
            print("failed")
            return 0
        if state in ACTIVE_STATES:
            print("running")
            return 0

    if proc.returncode != 0 and "invalid job id" not in (proc.stderr or "").lower():
        print("running")
        return 0

    rc_verdict = read_rc(status_dir, jobid)
    if rc_verdict is not None:
        print(rc_verdict)
        return 0

    if job_age_seconds(status_dir, jobid) < 20.0:
        print("running")
        return 0

    print("failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
