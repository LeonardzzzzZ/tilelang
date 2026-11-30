"""Shared FIA build validation and OPP runtime setup."""

import ctypes
import json
import os
from pathlib import Path
import platform
import re
import subprocess

if __package__:
    from .opst_support import HERE, WORKSPACE, git, sha256
else:
    from opst_support import HERE, WORKSPACE, git, sha256

FIA = Path("attention/fused_infer_attention_score")
SYMBOLS = ("aclnnFusedInferAttentionScoreV5GetWorkspaceSize", "aclnnFusedInferAttentionScoreV5")


def tree_hashes(root):
    root = Path(root).resolve()
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            if not path.resolve().is_relative_to(root):
                raise RuntimeError(f"Artifact escapes its source-built vendor: {path}")
            result[str(path.relative_to(root))] = sha256(path)
    return result


def source_identity(root):
    root = Path(root).resolve()
    header = root / FIA / "op_api/aclnn_fused_infer_attention_score_v5.h"
    if not header.is_file():
        raise RuntimeError(f"Missing FIA V5 source: {header}")
    declaration = re.search(r"aclnnFusedInferAttentionScoreV5GetWorkspaceSize\s*\((.*?)\);",
                            header.read_text(), re.S)
    if not declaration or len(declaration.group(1).split(",")) != 50:
        raise RuntimeError("Unsupported FIA V5 ABI; expected the 50-argument interface")
    return {"root": str(root), "commit": git(root, "rev-parse", "HEAD"),
            "branch": git(root, "branch", "--show-current"), "changes": git(root, "status", "--porcelain"),
            "v5_header_sha256": sha256(header)}


def package_extraction_command(package, destination):
    # CANN's patched Makeself header uses --extract=, not upstream --target.
    return ["bash", str(package), "--noexec", f"--extract={destination}"]


def inspect_vendor(root, check_symbols=True):
    root = Path(root).resolve()
    api = root / "op_api/lib/libcust_opapi.so"
    if not api.is_file():
        raise RuntimeError(f"Missing source-built public API library: {api}")
    if check_symbols:
        output = subprocess.check_output(["nm", "-D", str(api)], text=True)
        entries = [line.split() for line in output.splitlines() if len(line.split()) >= 2]
        symbols = {parts[-1].split("@")[0] for parts in entries if parts[-2].upper() != "U"}
        if not set(SYMBOLS) <= symbols:
            raise RuntimeError("Source-built vendor does not export both FIA V5 symbols; no installed-CANN fallback")
        if any(parts[-2].upper() == "U" and parts[-1].startswith("aclnnInnerFusedInferAttentionScore")
               for parts in entries):
            raise RuntimeError("FIA API depends on an external FIA inner implementation instead of its own build")
    files = tree_hashes(root)
    tiling = [p for p in files if Path(p).name.endswith(".so") and
              ("tiling" in Path(p).name or "opmaster" in Path(p).name)]
    kernels = [p for p in files if Path(p).suffix in (".o", ".bin") and
               "fusedinferattentionscore" in re.sub("[^a-z0-9]", "", p.lower())]
    configs = [p for p in files if p.endswith(".json") and "ascend950" in p.lower()
               and "fusedinferattentionscore" in re.sub("[^a-z0-9]", "", (p + (root / p).read_text()).lower())]
    if not tiling or not kernels or not configs:
        raise RuntimeError("Incomplete FIA vendor: source-built tiling, FIA device binaries and Ascend950 configs required")
    return {"vendor_root": str(root), "api_library": str(api), "files": files,
            "tiling_libraries": tiling, "fia_kernel_binaries": kernels, "ascend950_configs": configs}


def load_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != 1 or manifest.get("status") != "built" or manifest.get("operator") != "fia_v5":
        raise RuntimeError(f"Not a successful source FIA build: {path}")
    artifact = dict(manifest["artifact"])
    root = Path(artifact["vendor_root"])
    root = (path.parent / root).resolve() if not root.is_absolute() else root.resolve()
    if not root.is_relative_to(path.parent):
        raise RuntimeError("Vendor must be inside its recorded build directory")
    api = Path(artifact["api_library"])
    api = root / api if not api.is_absolute() else api
    api = api.parent.resolve() / api.name
    artifact.update(vendor_root=str(root), api_library=str(api))
    if inspect_vendor(root) != artifact:
        raise RuntimeError("Source-built vendor contents changed after build; rebuild instead of mixing artifacts")
    manifest["artifact"] = artifact
    return manifest


def link_directory_entries(source, destination, excluded=()):
    """Populate a private directory without writing through an SDK symlink."""
    destination.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        for entry in source.iterdir():
            if entry.name not in excluded:
                (destination / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())


def isolated_opp(cann, artifact, destination, vendor_name="gqa_source_fia"):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", vendor_name):
        raise RuntimeError(f"Invalid private OPP vendor name: {vendor_name}")
    destination = Path(destination)
    destination.mkdir()
    base = Path(cann) / "opp"
    if not base.is_dir():
        raise RuntimeError(f"CANN OPP directory is missing: {base}")
    for entry in base.iterdir():
        if entry.name not in ("vendors", "op_impl", "op_proto"):
            (destination / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    vendors = destination / "vendors"
    vendors.mkdir()
    (vendors / vendor_name).symlink_to(artifact["vendor_root"], target_is_directory=True)
    (vendors / "config.ini").write_text(f"load_priority={vendor_name}\n")
    # This weekly SDK's GE loader falls back to the legacy custom paths even
    # though NNOP discovers binary_info_config.json through vendors/config.ini.
    # Expose the SAME source vendor to both loaders. SDK custom entries must
    # stay hidden in the legacy layout as well as in the modern layout.
    vendor = Path(artifact["vendor_root"])
    for name in ("op_impl", "op_proto"):
        legacy = destination / name
        link_directory_entries(base / name, legacy, excluded=("custom", "built-in"))
        if (vendor / name).is_dir():
            (legacy / "custom").symlink_to((vendor / name).resolve(), target_is_directory=True)
        builtin_source = base / "built-in" / name
        if not builtin_source.is_dir():
            builtin_source = base / name / "built-in"
        if builtin_source.is_dir():
            builtin = legacy / "built-in"
            link_directory_entries(builtin_source, builtin, excluded=(name,))
            # Older managers look directly below built-in; this SDK's package
            # loader additionally appends op_impl/op_proto to that same root.
            (builtin / name).symlink_to(builtin_source.resolve(), target_is_directory=True)
    return destination.resolve()


def is_host_library_path(relative):
    """Exclude device tiling and another host architecture from dlopen/search paths."""
    parts = Path(relative).parts
    # Upstream pack_tiling_sink() installs libcust_opmaster.so here. It is
    # consumed by the device runtime, rather than by the host's dynamic loader.
    if "op_master_device" in parts or "op_tiling_device" in parts:
        return False
    aliases = {"arm64": "aarch64", "AMD64": "x86_64"}
    machine = platform.machine()
    machine = aliases.get(machine, machine)
    for index, part in enumerate(parts[:-1]):
        architecture = aliases.get(parts[index + 1], parts[index + 1])
        if part == "linux" and architecture in ("x86_64", "aarch64") and architecture != machine:
            return False
    return True


def runtime_environment(cann, artifact, overlay):
    result = dict(os.environ)
    vendor = Path(artifact["vendor_root"])
    directories = sorted({str((vendor / p).parent) for p in artifact["files"]
                          if ".so" in Path(p).name and is_host_library_path(p)})
    for base in (cann, cann / (platform.machine() + "-linux")):
        directories.extend(str(p) for p in (base / "lib64", base / "opp/built-in/op_api/lib") if p.is_dir())
    directories.extend(p for p in result.get("LD_LIBRARY_PATH", "").split(os.pathsep)
                       if p and is_host_library_path(p))
    result.update(ASCEND_HOME_PATH=str(cann), ASCEND_TOOLKIT_HOME=str(cann),
                  ASCEND_OPP_PATH=str(overlay), ASCEND_CUSTOM_OPP_PATH=str(vendor),
                  OP_API_LIB_PATH=str(Path(artifact["api_library"]).parent), TASK_QUEUE_ENABLE="0")
    result["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(directories))
    return result


def mapped_libraries():
    path = Path("/proc/self/maps")
    if not path.is_file():
        raise RuntimeError("Linux /proc/self/maps is required for provenance checks")
    result = set()
    for line in path.read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].startswith("/") and ".so" in parts[5]:
            result.add(str(Path(parts[5].removesuffix(" (deleted)")).resolve()))
    return sorted(result)


def verify_tiling_loaded(artifact):
    mapped = mapped_libraries()
    expected = {str((Path(artifact["vendor_root"]) / p).resolve()) for p in artifact["tiling_libraries"]}
    selected = sorted(expected.intersection(mapped))
    if not selected:
        raise RuntimeError("Source-built tiling library was not observed after FIA execution; refusing performance results")
    for name in selected:
        relative = str(Path(name).relative_to(Path(artifact["vendor_root"]).resolve()))
        if sha256(name) != artifact["files"].get(relative):
            raise RuntimeError(f"Loaded source tiling differs from the published manifest: {name}")
    return {"source_tiling_libraries_loaded": selected, "mapped_libraries": mapped,
            "device_binary_hash_attested_by_profiler": False}


def symbol_origin(function):
    class DlInfo(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes, dladdr.restype = [ctypes.c_void_p, ctypes.POINTER(DlInfo)], ctypes.c_int
    info = DlInfo()
    if not dladdr(ctypes.cast(function, ctypes.c_void_p), ctypes.byref(info)) or not info.filename:
        raise RuntimeError("Cannot resolve FIA API symbol owner")
    return Path(os.fsdecode(info.filename)).resolve()


