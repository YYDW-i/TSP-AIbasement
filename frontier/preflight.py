"""Read-only DEITSP environment/artifact preflight; never runs model inference.

Usage: python frontier/preflight.py --output frontier/preflight-current.json
Optional --repo, --checkpoint, --data inspect an independently prepared setup.
Exit 0 means the listed checks passed, NOT that paper results were reproduced.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

OFFICIAL_COMMIT = "d6f128b6d94835f6da8eec2a4d55a540af32aeb2"
PINNED = {
    "torch": "1.12.1+cu113",
    "numpy": "1.21.6",
    "scipy": "1.7.3",
    "pytorch_lightning": "1.7.7",
    "Cython": "0.29.33",
    "wandb": "0.13.11",
}


def probe(command, timeout=45):
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except subprocess.TimeoutExpired:
        return {"returncode": None, "error": f"Timed out after {timeout} seconds"}
    except OSError as exc:
        return {"returncode": None, "error": str(exc)}


def inspect_file(path):
    if path is None:
        return {"provided": False, "exists": False}
    p = Path(path).resolve()
    result = {"provided": True, "path": str(p), "exists": p.is_file()}
    if p.is_file():
        h = hashlib.sha256()
        with p.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        result.update(bytes=p.stat().st_size, sha256=h.hexdigest())
    return result


def run(args):
    versions = {}
    blockers = []
    for package, expected in PINNED.items():
        try:
            installed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        versions[package] = {"installed": installed, "official": expected}
        if installed is None:
            blockers.append(f"Missing package: {package}")
        elif installed != expected:
            blockers.append(f"Version differs from official setup: {package} {installed} != {expected}")
    if platform.python_version() != "3.7.16":
        blockers.append(f"Python differs from official 3.7.16: {platform.python_version()}")
    torch_probe = probe([
        sys.executable, "-c",
        "import json,torch; print(json.dumps(dict(version=torch.__version__,"
        "cuda_available=torch.cuda.is_available(),cuda_build=torch.version.cuda,"
        "device_count=torch.cuda.device_count(),cpu_tensor_sum=torch.ones(2).sum().item())))",
    ])
    if torch_probe.get("returncode") != 0:
        blockers.append("PyTorch import/tensor probe failed or timed out")
    gpu_tool = shutil.which("nvidia-smi")
    gpu = probe([gpu_tool, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], 10) if gpu_tool else {"error": "nvidia-smi not on PATH"}
    artifacts = {"checkpoint": inspect_file(args.checkpoint), "test_data": inspect_file(args.data)}
    for name, item in artifacts.items():
        if not item["exists"]:
            blockers.append(f"Required artifact not supplied or missing: {name}")
    repo = None
    if args.repo:
        directory = Path(args.repo).resolve()
        required = ["train.py", "tsp_model.py", "tsp_net.py", "tsp_data.py", "utils/cython_merge/setup.py"]
        missing = [p for p in required if not (directory / p).is_file()]
        extensions = [str(p.relative_to(directory)) for pattern in ("**/cython_merge*.pyd", "**/cython_merge*.so") for p in directory.glob(pattern)]
        repo = {"path": str(directory), "missing_source_files": missing, "native_extensions_found": extensions}
        if missing:
            blockers.append("Official source checkout is incomplete")
        if not extensions:
            blockers.append("No built cython_merge extension found; build in the target interpreter first")
    else:
        blockers.append("Official runnable source checkout not supplied (--repo)")
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "executable": sys.executable,
        "platform": platform.platform(), "official_commit": OFFICIAL_COMMIT,
        "packages": versions, "torch_probe": torch_probe, "hardware_gpu_probe": gpu,
        "tools_on_path": {name: shutil.which(name) for name in ("conda", "cl", "gcc")},
        "artifacts": artifacts, "repo": repo, "blockers": blockers,
        "model_inference_executed": False,
        "status": "preflight_blocked" if blockers else "preflight_passed_inference_not_run",
        "limits": "Version/file checks do not prove import compatibility, extension ABI compatibility, or paper reproduction.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo")
    parser.add_argument("--checkpoint")
    parser.add_argument("--data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args)
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    print(output)
    sys.exit(2 if result["blockers"] else 0)
