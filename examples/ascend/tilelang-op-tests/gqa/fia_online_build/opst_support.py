"""Shared metadata and environment checks; importing this file needs no NPU packages."""

import hashlib
import importlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def git(repo, *arguments):
    top = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode or Path(top.stdout.strip()).resolve() != Path(repo).resolve():
        return None  # An enclosing demo repository is not the operator source repository.
    result = subprocess.run(["git", "-C", str(repo), *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def build_failure_summary(log_path):
    """Show a build's first useful diagnostic without mistaking pip notices for it."""
    path = Path(log_path)
    lines = path.read_text(errors="replace").splitlines()
    error = re.compile(r"CMake Error|fatal error:|\berror:|\bERROR:|status_code:\s*60\b", re.I)
    first = next((index for index, line in enumerate(lines)
                  if error.search(line) and "pip's dependency resolver" not in line), None)
    result = [f"构建失败；完整日志: {path}"]
    if first is not None:
        result.append("首个关键错误及上下文:")
        result.extend(f"{index + 1}: {lines[index]}"
                      for index in range(max(0, first - 2), min(len(lines), first + 13)))
    else:
        result.append("未识别到明确的编译错误，日志末尾:")
        result.extend(lines[-20:])
    certificate_error = re.compile(
        r"status_code:\s*60\b|SSL certificate problem|CERTIFICATE_VERIFY_FAILED|"
        r"self.signed certificate", re.I)
    if any(certificate_error.search(line) for line in lines):
        setting = os.environ.get("CMAKE_TLS_VERIFY", "未设置")
        result.append(f"检测到证书校验错误；本次 CMAKE_TLS_VERIFY={setting}。")
        if setting.lower() not in ("0", "off", "false", "no"):
            result.append("若沿用已选择的 CMake 证书跳过方式，请在原构建命令前加 CMAKE_TLS_VERIFY=0；仅作用于该次命令。")
        else:
            result.append("本次已要求 CMake 跳过证书校验；请检查报错下载器是否为 pip/Git，或上游是否显式覆盖了 TLS_VERIFY。")
    return "\n".join(result)


def cann_root(argument=None):
    value = argument or os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    if not value:
        raise RuntimeError("Source the CANN 9.3 set_env.sh, or provide --cann-root")
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise RuntimeError(f"CANN root does not exist: {root}")
    return root


def compiler_path(root):
    for relative in ("bin/bisheng", "tools/bisheng_compiler/bin/bisheng", "tools/ccec_compiler/bin/bisheng"):
        path = root / relative
        if path.is_file() and os.access(path, os.X_OK):
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise RuntimeError(f"Compiler symlink points outside selected CANN: {path} -> {resolved}")
            return resolved
    raise RuntimeError(f"No bisheng compiler found inside {root}")


def package_identity(root):
    paths = [root / "ascend_toolkit_install.info", *sorted(root.glob("*-linux/ascend_toolkit_install.info"))]
    for path in paths:
        if path.is_file():
            pairs = dict(line.strip().split("=", 1) for line in path.read_text().splitlines() if "=" in line)
            if pairs.get("package_name") == "Ascend-cann-toolkit":
                return {"metadata": str(path), **pairs}
    return {"version": "unknown"}


def loaded_cann_libraries():
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        return []
    names = {"libascendcl.so", "libacl_rt.so", "libruntime.so", "libplatform.so", "libregister.so"}
    return sorted({str(Path(line.split()[-1]).resolve()) for line in maps.read_text().splitlines()
                   if line.split() and Path(line.split()[-1]).name in names})


def check_loaded_cann(root):
    paths = loaded_cann_libraries()
    outside = [p for p in paths if not Path(p).is_relative_to(root)]
    if outside:
        raise RuntimeError(f"Loaded CANN libraries from another installation: {outside}. Use run.sh in a fresh shell.")
    return paths


def environment(root, device=None):
    modules = []
    for name in ("torch", "torch_npu"):
        try:
            modules.append(importlib.import_module(name))
        except (ImportError, OSError, RuntimeError) as exc:
            detail = f"{type(exc).__name__}: {exc}"
            if exc.__cause__ is not None:
                detail += f"; caused by {type(exc.__cause__).__name__}: {exc.__cause__}"
            raise RuntimeError(
                f"Python {sys.executable} cannot import {name}: {detail}. "
                "Select the existing server Python, for example: "
                "bash demo.sh probe --python /path/to/python3 --cann-root /path/to/cann. "
                "No packages were installed or changed."
            ) from exc
    torch, torch_npu = modules
    package = package_identity(root)
    if not str(package["version"]).startswith("9.3.0"):
        raise RuntimeError(f"Expected CANN toolkit 9.3.0; installer metadata: {package}")
    result = {
        "python": sys.version, "python_executable": str(Path(sys.executable).resolve()),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "torch_path": str(Path(torch.__file__).resolve()),
        "torch_npu_path": str(Path(torch_npu.__file__).resolve()),
        "cxx11_abi": bool(torch._C._GLIBCXX_USE_CXX11_ABI),
        "cann_root": str(root), "cann_package": package,
        "visibility": {k: os.environ.get(k) for k in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")},
    }
    versions = {}
    query = getattr(getattr(torch_npu, "utils", None), "get_cann_version", None)
    if callable(query):
        for key in ("CANN", "RUNTIME", "OPP", "OPP_KERNEL"):
            try:
                versions[key] = str(query(key))
            except Exception as exc:
                versions[key] = f"query failed: {exc}"
    result["component_versions"] = versions  # Weekly installer and component versions may differ.
    if device is not None:
        if not torch.npu.is_available() or not 0 <= device < torch.npu.device_count():
            raise RuntimeError(f"NPU logical device {device} is unavailable; preserve the Docker visibility mapping")
        torch.npu.set_device(device)
        properties = torch.npu.get_device_properties(device)
        result["device"] = {k: getattr(properties, k, None) for k in
                            ("name", "cube_core_num", "vector_core_num", "total_memory")}
        if "950" not in str(result["device"]["name"]):
            raise RuntimeError(f"This build targets dav-3510 / Ascend 950, got {result['device']}")
    result["loaded_cann_libraries"] = check_loaded_cann(root)
    return result


