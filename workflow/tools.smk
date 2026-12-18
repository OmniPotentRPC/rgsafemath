# Local rule to materialize pinned stackhands static binaries (eb-local,
# eessi-arch-guard, eb-keep-logs, eb-staged-rebuild, eb-stack) into .tools/bin
# with SHA-256 verification. Follows stackhands/easybuild-workflow-template.
from hashlib import file_digest
import os
import shutil
import subprocess
from pathlib import Path

from snakemake.exceptions import WorkflowError

REPO_ROOT = Path(workflow.basedir).parent.resolve()
STACKHANDS_TOOLS_DIR = Path(
    os.environ.get("WORKFLOW_TOOLS") or (REPO_ROOT / ".tools" / "bin")
).resolve()
STACKHANDS_TOOLS_STAMP = str(STACKHANDS_TOOLS_DIR / ".pinned")
EB_LOCAL = str(STACKHANDS_TOOLS_DIR / "eb-local")


localrules:
    stackhands_tools,


rule stackhands_tools:
    input:
        str(REPO_ROOT / "config" / "stackhands-tools.yaml"),
    output:
        STACKHANDS_TOOLS_STAMP,
    run:
        import platform
        import tarfile
        import tempfile
        import urllib.request
        import yaml

        pins = yaml.safe_load(Path(input[0]).read_text())
        arch = platform.machine()
        STACKHANDS_TOOLS_DIR.mkdir(parents=True, exist_ok=True)
        installed = []
        for pin in pins["tools"]:
            if pin["arch"] != arch:
                continue
            url = f"{pins['base']}/{pin['asset']}"
            with tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp) / Path(pin["asset"]).name
                with urllib.request.urlopen(url) as got, open(file, "wb") as out:
                    shutil.copyfileobj(got, out)
                with open(file, "rb") as fh:
                    digest = file_digest(fh, "sha256").hexdigest()
                if digest != pin["sha256"]:
                    raise WorkflowError(
                        f"{url}: SHA-256 {digest}, expected {pin['sha256']}"
                    )
                if file.name.endswith(".tar.xz"):
                    with tarfile.open(file) as tar:
                        tar.extractall(tmp, filter="data")
                    exes = [
                        p
                        for p in Path(tmp).glob("*/*")
                        if p.is_file() and os.access(p, os.X_OK)
                    ]
                else:
                    exes = [file.rename(Path(tmp) / pin["tool"])]
                for exe in exes:
                    dest = STACKHANDS_TOOLS_DIR / exe.name
                    shutil.copyfile(exe, f"{dest}.new")
                    os.chmod(f"{dest}.new", 0o755)
                    os.replace(f"{dest}.new", dest)
                    installed.append(exe.name)
        if not installed:
            raise WorkflowError(f"config/stackhands-tools.yaml pins no tool for {arch}")
        for name in sorted(installed):
            ran = subprocess.run(
                [str(STACKHANDS_TOOLS_DIR / name), "--version"],
                capture_output=True,
                text=True,
            )
            line = (ran.stdout.strip().splitlines() or [""])[0]
            print(line if line.startswith(f"{name} ") else f"{name} {line}".rstrip())
        print(f"stackhands tools: {STACKHANDS_TOOLS_DIR}")
        Path(output[0]).write_text("".join(f"{name}\n" for name in sorted(installed)))
