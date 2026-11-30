"""Direct calls to an installed, source-built FIA V5 through Torch NPU tensors.

Enter FIA before the first NPU operation. The Python module needs no JIT build;
the actual computation uses the selected vendor's libcust_opapi.so.
"""

import ctypes
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace

if __package__:
    from .ascendc_op import SourceFiaV5
    from .fia_support import SYMBOLS, is_host_library_path, isolated_opp, runtime_environment
    from .opst_support import cann_root, check_loaded_cann, sha256
else:
    from ascendc_op import SourceFiaV5
    from fia_support import SYMBOLS, is_host_library_path, isolated_opp, runtime_environment
    from opst_support import cann_root, check_loaded_cann, sha256

_ACTIVE_RUNTIME = None
_LOADED_RUNTIME = None
_PINNED_LIBRARIES = []  # Native registries retain pointers into these libraries.
_ENVIRONMENT_KEYS = (
    "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH",
    "ASCEND_CUSTOM_OPP_PATH", "OP_API_LIB_PATH", "TASK_QUEUE_ENABLE",
    "LD_LIBRARY_PATH", "ASCEND_NPU_ARCH",
)


def installed_artifact(vendor):
    vendor = Path(vendor).expanduser().resolve()
    api = vendor / "op_api/lib/libcust_opapi.so"
    if not api.is_file():
        raise RuntimeError(f"Missing installed FIA API library: {api}; install the .run package first")
    include = vendor / "op_api/include"
    name = "aclnn_fused_infer_attention_score_v5.h"
    candidates = (include / "aclnnop" / name, include / name)
    header = next((path for path in candidates if path.is_file()), None)
    if header is None:
        raise RuntimeError("Missing installed FIA V5 header; searched: " + ", ".join(map(str, candidates)))
    declaration = re.search(r"\b" + SYMBOLS[0] + r"\s*\((.*?)\)\s*;", header.read_text(), re.S)
    if not declaration or len(declaration.group(1).split(",")) != 50:
        raise RuntimeError(f"Installed FIA V5 header {header} is incompatible with this binding's 50-argument ABI")
    files = {}
    for path in sorted(vendor.rglob("*")):
        relative = path.relative_to(vendor)
        if path.is_file() and ".so" in path.name and is_host_library_path(relative):
            target = path.resolve()
            if not target.is_relative_to(vendor):
                raise RuntimeError(f"Installed FIA library points outside this vendor: {path}")
            if not is_host_library_path(target.relative_to(vendor)):
                continue
            files[str(relative)] = sha256(path)
    tiling = [p for p in files if "op_tiling" in Path(p).parts
              and ("tiling" in Path(p).name or "opmaster" in Path(p).name)]
    if not tiling:
        raise RuntimeError(f"Missing installed host FIA Tiling library under {vendor}/op_impl/ai_core/tbe/op_tiling")
    return {"vendor_root": str(vendor), "api_library": str(api), "files": files,
            "tiling_libraries": tiling}


class FIA:
    """Synchronous, inference-only BF16 attention with BSND, B=1, KV heads=1.

    with FIA("./vendors/custom_transformer") as op:
        # Initialize NPU and create q/k/v only after entering this context.
        output = op(q, k, v)

    Q is (1, S1, G, D); K and V are (1, S2, 1, D). K and V may differ.
    The output has Q's shape. One vendor/CANN pair is used per process.
    """

    def __init__(self, vendor_root=None, cann=None):
        global _ACTIVE_RUNTIME
        if _ACTIVE_RUNTIME is not None:
            raise RuntimeError("Another FIA context is active; close it before creating another")
        npu = getattr(sys.modules.get("torch"), "npu", None)
        initialized = getattr(npu, "is_initialized", None)
        if callable(initialized) and initialized():
            raise RuntimeError("Create FIA before the first NPU operation; run in a fresh Python process")
        self.cann = cann_root(cann)
        self.vendor = Path(vendor_root if vendor_root is not None else
                           Path(__file__).resolve().parent.parent / "vendors/custom_transformer").expanduser().resolve()
        self._identity = (str(self.cann), str(self.vendor))
        if _LOADED_RUNTIME is not None and _LOADED_RUNTIME != self._identity:
            raise RuntimeError("A different FIA vendor or CANN was already loaded; use a fresh Python process")
        check_loaded_cann(self.cann)
        self.artifact = installed_artifact(self.vendor)
        self._api = None
        self._closed = False
        self._saved_environment = {}
        self._temporary = tempfile.TemporaryDirectory(prefix="fia-opp-")
        try:
            opp = isolated_opp(self.cann, self.artifact, Path(self._temporary.name) / "opp")
            environment = runtime_environment(self.cann, self.artifact, opp)
            environment["ASCEND_NPU_ARCH"] = "dav-3510"
            for key in _ENVIRONMENT_KEYS:
                self._saved_environment[key] = os.environ.get(key)
                os.environ[key] = environment[key]
            _ACTIVE_RUNTIME = self
        except BaseException:
            self.close()
            raise

    @property
    def info(self):
        return dict(self._api.info if self._api else {}, vendor_root=str(self.vendor),
                    api_library=self.artifact["api_library"], initialized=self._api is not None,
                    host_tiling_libraries=[str(self.vendor / p) for p in self.artifact["tiling_libraries"]])

    def _load_api(self):
        global _LOADED_RUNTIME
        check_loaded_cann(self.cann)
        _LOADED_RUNTIME = self._identity
        mode = os.RTLD_NOW | getattr(os, "RTLD_DEEPBIND", 0)
        for relative in self.artifact["tiling_libraries"]:
            library = ctypes.CDLL(str(self.vendor / relative), mode=os.RTLD_GLOBAL | mode)
            _PINNED_LIBRARIES.append(library)
        # Pin the public API even if binding a required symbol fails afterwards.
        library = ctypes.CDLL(self.artifact["api_library"], mode=os.RTLD_LOCAL | mode)
        _PINNED_LIBRARIES.append(library)
        self._api = SourceFiaV5(self.cann, self.artifact)
        _PINNED_LIBRARIES.extend(self._api.sdk_libraries)

    def __call__(self, q, k, v, *, scale=None):
        if self._closed:
            raise RuntimeError("FIA runtime is closed")
        import torch
        import torch_npu  # noqa: F401

        if any(not isinstance(tensor, torch.Tensor) for tensor in (q, k, v)):
            raise TypeError("q, k and v must be Torch tensors")
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("Expected BSND q=(1,S1,G,D), k/v=(1,S2,1,D)")
        if (q.shape[0] != 1 or k.shape[0] != 1 or k.shape[2] != 1 or
                k.shape != v.shape or q.shape[-1] != k.shape[-1] or
                any(d <= 0 for tensor in (q, k) for d in tensor.shape)):
            raise ValueError("Expected nonempty BSND q=(1,S1,G,D), k/v=(1,S2,1,D)")
        if q.device.type != "npu" or k.device != q.device or v.device != q.device:
            raise ValueError("q, k and v must be on the same NPU device")
        if any(tensor.dtype != torch.bfloat16 for tensor in (q, k, v)):
            raise ValueError("This FIA binding requires bfloat16 q, k and v")
        if any(tensor.requires_grad for tensor in (q, k, v)):
            raise ValueError("FIA is inference-only; detach inputs that require gradients")
        s1, heads, dimension = q.shape[1:]
        scale = dimension ** -0.5 if scale is None else float(scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        spec = SimpleNamespace(s1=s1, s2=k.shape[1], g=heads, d=dimension, scale=scale)
        if self._api is None:
            self._load_api()
        with torch.npu.device(q.device):
            call = self._api.make_call(
                torch, q.contiguous().view(s1 * heads, dimension),
                k.contiguous().view(spec.s2, dimension), v.contiguous().view(spec.s2, dimension), spec,
            )
            try:
                return call().view(*q.shape)
            finally:
                call.close()  # Synchronizes before releasing descriptors and workspace.

    def close(self):
        global _ACTIVE_RUNTIME
        if self._closed:
            return
        self._closed = True
        try:
            for key, value in self._saved_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            self._temporary.cleanup()
        finally:
            if _ACTIVE_RUNTIME is self:
                _ACTIVE_RUNTIME = None

    def __enter__(self):
        if self._closed:
            raise RuntimeError("FIA runtime is closed")
        return self

    def __exit__(self, *exc):
        self.close()
