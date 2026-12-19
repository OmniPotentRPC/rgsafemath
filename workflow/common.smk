# Shared stackhands helpers. Included after tools.smk.
# arch_guard_snippet never uses a bare eval of eessi-arch-guard: the status
# check keeps exit 78 (EX_CONFIG). eb_dev_snippet is the pure EESSI environment.
import json
import os
import re
import shlex
import shutil
import subprocess
from hashlib import file_digest, sha256
from pathlib import Path

from snakemake.exceptions import WorkflowError


def arch_guard_snippet(guard_bin):
    """Status-checked `eessi-arch-guard --shell --strict` for a Snakemake shell job.

    The exit status is the guard's status. A bare
    `eval "$(eessi-arch-guard --shell --strict)"` would swallow exit 78.
    """
    quoted = shlex.quote(str(guard_bin))
    return (
        f'if delta="$({quoted} --shell --strict)"; then\n'
        '    eval "$delta"\n'
        "else\n"
        '    exit "$?"\n'
        "fi"
    )


def eb_dev_snippet(eb_local_bin, modules):
    """Pure EESSI environment: eb-local dev --pure --strict, then pkg-config and CMake isolation."""
    quoted_mods = " ".join(shlex.quote(str(m)) for m in modules)
    quoted_bin = shlex.quote(str(eb_local_bin))
    return (
        'export FPATH="${FPATH:-}"\n'
        f'eval "$({quoted_bin} dev --pure --strict {quoted_mods})"\n'
        'export PKG_CONFIG_LIBDIR="${PKG_CONFIG_PATH:-}"\n'
        'export CMAKE_IGNORE_PREFIX_PATH="/usr:/usr/local"'
    )


def _sha256_file(path_str: str) -> str:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Required workflow input does not exist: {path_str}")
    with path.open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


def tool_env():
    env = dict(os.environ)
    env["PATH"] = f"{tools_dir}:{env.get('PATH', '')}"
    return env


def check_eb_local():
    """Refuse an eb-local other than the version config/hpc.yaml pins."""
    verify_pinned_tools(["eb-local", "eb-keep-logs"])
    want = str(config["eb_local_version"])
    exe = shutil.which("eb-local", path=tool_env()["PATH"])
    if exe is None:
        raise WorkflowError("eb-local is not on PATH; run python3 scripts/fetch_stackhands_tools.py.")
    line = subprocess.run([exe, "--version"], capture_output=True, text=True, check=True).stdout.split()
    if line[:1] != ["eb-local"] or line[1:2] != [want]:
        raise WorkflowError(f"Expected eb-local {want}; {exe} is {' '.join(line[:2]) or 'unknown'}.")


def _verify_input_hashes(expected_hashes):
    if not expected_hashes:
        return
    for path_str, expected in sorted(expected_hashes.items()):
        actual = _sha256_file(path_str)
        if actual != expected:
            raise WorkflowError(
                f"Input {path_str} changed since planning: SHA-256 {actual}, expected {expected}"
            )


def _format_robot_arg(robot_dirs):
    resolved = []
    for robot in robot_dirs:
        rp = str(Path(robot).resolve())
        if ":" in rp:
            raise WorkflowError(f"Resolved robot path contains ':': {rp}")
        resolved.append(rp)
    return "--robot=" + ":".join(resolved)


def _require_target() -> str:
    target = str(config.get("target") or "").strip()
    if not target:
        raise ValueError(
            "Set target in config/hpc.yaml, config.local.yaml, or --config target=x86_64/amd/zen5"
        )
    if any(ch.isspace() for ch in target) or ".." in Path(target).parts or target.startswith("/"):
        raise ValueError(f"Invalid target value: {target!r}")
    return target


def eb_local_build(*, prefix, recipe, name, logdir, robot, options, log, expected_hashes=None):
    """Build recipe into prefix for the target under eb-keep-logs run.

    eb-local builds natively on a node of the target and behind a CPU mask
    elsewhere, and audits what it installed. eb-keep-logs keeps the output in
    logdir/<name>.stdout.log and, when the build fails, its EasyBuild logs.
    """
    check_eb_local()
    _verify_input_hashes(expected_hashes)
    target = _require_target()
    workstation = bool(config.get("workstation", False))
    audit_allow = str(config.get("audit_allow") or "")
    source_dir = Path(config["source_dir"]).resolve()
    threads = int(config.get("threads") or 4)
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    build = (["--workstation"] if workstation else []) + ["--cpu-target", target]
    if audit_allow:
        build += ["--audit-allow", str(Path(audit_allow).resolve())]
    build += [str(recipe), f"--sourcepath={source_dir}", f"--max-parallel={threads}"]
    if robot:
        build.append(_format_robot_arg(robot))
    env = tool_env()
    env["EB_LOCAL_PREFIX"] = str(prefix)
    cmd = [
        "eb-keep-logs",
        "run",
        "--name",
        str(name),
        "--log-dir",
        str(logdir),
        "--tmp-logdir",
        f"{prefix}/.eb-local/logs",
        "--",
        "eb-local",
        *build,
        *options,
    ]
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as out:
        subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)


def smoke_check(*, prefix, mod_name, command, expected, regex=False, log):
    """Run command in mod_name's environment; return its output.

    eb-local dev --json gives the environment the module loads in. The
    command must resolve inside prefix, and its output must equal expected,
    or with regex, contain a match for it.
    """
    verify_pinned_tools(["eb-local"])
    env = tool_env()
    env["EB_LOCAL_PREFIX"] = str(prefix)
    with open(log, "w") as out:
        change = subprocess.run(
            ["eb-local", "dev", "--json", mod_name],
            env=env,
            capture_output=True,
            text=True,
        )
        out.write(change.stderr)
        if change.returncode:
            raise WorkflowError(f"eb-local dev {mod_name} failed; see {log}")
        doc = json.loads(change.stdout)
        for var in doc["set"]:
            env[var["name"]] = var["value"]
        for name in doc["unset"]:
            env.pop(name, None)
        exe = shutil.which(command[0], path=env.get("PATH", ""))
        if exe is None:
            raise WorkflowError(f"{command[0]} is not on PATH after loading {mod_name}")
        if not Path(exe).resolve().is_relative_to(Path(prefix)):
            raise WorkflowError(f"{exe} is outside the owned prefix {prefix}")
        ran = subprocess.run(
            [str(Path(exe).resolve()), *command[1:]],
            env=env,
            capture_output=True,
            text=True,
        )
        out.write(ran.stdout + ran.stderr)
    got = ran.stdout.rstrip("\n")
    ok = re.search(expected, got) is not None if regex else got == expected
    if ran.returncode or not ok:
        how = "does not match" if regex else "is not"
        raise WorkflowError(f"Smoke-test output (status {ran.returncode}) {how} {expected!r}:\n{got}")
    return got


def compute_prefix_identity():
    """Content-address the owned prefix. Requires config target.

    verify, repro_proof, exact_gemm_bench, xsum_parity, and stackhands_native_ab
    do not call this, so they run with target left empty.
    """
    target = _require_target()
    recipe = str(config["recipe"])
    source_dir = Path(config["source_dir"]).resolve()
    mod_name = str(config["module"])
    eb_local_version = str(config["eb_local_version"])
    install_root = Path(config["install_root"]).expanduser().resolve()
    robot_paths = config.get("robot_paths") or []
    if not isinstance(robot_paths, list) or not all(isinstance(r, str) and r for r in robot_paths):
        raise ValueError("robot_paths must be a list of directories.")
    resolved_robot_paths = []
    for robot in robot_paths:
        rp = Path(robot).resolve()
        if not rp.is_dir():
            raise ValueError(f"robot_paths entry is not a directory: {robot}")
        if ":" in robot or ":" in str(rp):
            raise ValueError(f"robot_paths entries (and resolved paths) must not contain ':': {robot} -> {rp}")
        resolved_robot_paths.append(str(rp))
    robot_files = sorted(
        str(f)
        for robot in robot_paths
        for f in Path(robot).rglob("*")
        if f.is_file() and f.suffix in {".eb", ".patch"}
    )
    smoke_command = config["smoke_command"]
    if (
        not isinstance(smoke_command, list)
        or not smoke_command
        or not all(isinstance(c, str) and c for c in smoke_command)
    ):
        raise ValueError("smoke_command must be a non-empty list of command arguments.")
    eb_options = config.get("eb_options") or []
    if not isinstance(eb_options, list) or not all(isinstance(o, str) and o for o in eb_options):
        raise ValueError("eb_options must be a list of EasyBuild options.")
    publish = config.get("publish") or {}
    if not isinstance(publish, dict) or set(publish) - {"project", "ledger_config"}:
        raise ValueError("publish must be a mapping with project and, optionally, ledger_config.")
    ledger = config.get("ledger") or {}
    if not isinstance(ledger, dict) or set(ledger) - {"log", "key", "public_key", "actor", "stack"}:
        raise ValueError(
            "ledger must be a mapping with log, key, public_key, actor and, optionally, stack."
        )
    audit_allow = str(config.get("audit_allow") or "")
    if audit_allow and not Path(audit_allow).is_file():
        raise ValueError(f"audit_allow is not a file: {audit_allow}")
    workstation = bool(config.get("workstation", False))
    procedure = "eb-local --cpu-target, eb-keep-logs run"
    settings = {
        "target": target,
        "eb_local_version": eb_local_version,
        "source_dir": str(source_dir),
        "module": mod_name,
        "procedure": procedure,
    }
    if robot_paths:
        settings["robot_paths"] = list(robot_paths)
    if eb_options:
        settings["eb_options"] = list(eb_options)
    if workstation:
        settings["workstation"] = True
    if audit_allow:
        settings["audit_allow"] = audit_allow
    settings["tools_yaml_sha256"] = _tools_manifest_sha256()
    names = sorted({recipe, *robot_files, *([audit_allow] if audit_allow else [])})
    file_hashes = {Path(name).as_posix(): _sha256_file(name) for name in names}
    settings["files"] = file_hashes
    identity = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:20]
    prefix = install_root / identity
    work = f".work/{identity}"
    closure_output = config.get("closure_output") or f"{work}/closure.tar.zst"
    return {
        "enabled": True,
        "target": target,
        "identity": identity,
        "prefix": prefix,
        "installed": str(prefix / ".workflow-installed"),
        "work": work,
        "closure_output": str(closure_output),
        "closure_sign_key": str(config.get("closure_sign_key") or ""),
        "recipe": recipe,
        "robot_files": robot_files,
        "robot_paths": resolved_robot_paths,
        "source_dir": source_dir,
        "module": mod_name,
        "smoke_command": list(smoke_command),
        "single_input_hashes": dict(file_hashes),
        "eb_options": list(eb_options),
        "publish": publish,
        "ledger": ledger,
    }
