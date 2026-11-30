"""Thin ACLNN bridge for FIA published in a fixed directory.

The build verifies the complete vendor. Runtime reads the selected manifest,
checks the API hash, and calls that API directly. No discovery or relocation.
"""

import ctypes
import json
import os
from pathlib import Path
import platform

if __package__:
    from .fia_support import SYMBOLS, symbol_origin
    from .opst_support import sha256
else:
    from fia_support import SYMBOLS, symbol_origin
    from opst_support import sha256

DEFAULT_MANIFEST = Path(__file__).resolve().parent.parent / "fia_artifact/manifest.json"


def load_artifact(path=DEFAULT_MANIFEST):
    path = Path(path).expanduser().resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != 1 or manifest.get("status") != "built" or manifest.get("operator") != "fia_v5":
        raise RuntimeError(f"Not a successful FIA build manifest: {path}")
    recorded = manifest["artifact"]
    vendor = (path.parent / recorded["vendor_root"]).resolve()
    api = vendor / "op_api/lib/libcust_opapi.so"
    if (vendor / recorded["api_library"]).resolve() != api.resolve():
        raise RuntimeError("Manifest API must be vendor/op_api/lib/libcust_opapi.so")
    expected = recorded["files"].get("op_api/lib/libcust_opapi.so")
    if not expected or sha256(api) != expected:
        raise RuntimeError(f"FIA API differs from the published manifest: {api}")
    manifest["artifact"] = dict(recorded, vendor_root=str(vendor), api_library=str(api))
    manifest["provenance_level"] = "build_manifest_and_runtime_api_hash"
    manifest["source_manifest"] = {"path": str(path), "sha256": sha256(path)}
    return manifest


def fia_workspace_types():
    """The 50-argument FIA V5 ABI, as declared by ops-transformer."""
    pointer, integer = ctypes.c_void_p, ctypes.c_int64
    return ([pointer] * 31 + [integer, ctypes.c_double, integer, integer, ctypes.c_char_p]
            + [integer] * 5 + [ctypes.c_bool] + [integer] * 4
            + [pointer, pointer, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(pointer)])


class SourceFiaV5:
    """Load the selected vendor directly; never fall back to the SDK FIA API."""

    API_SYMBOLS = SYMBOLS
    workspace_argument_types = staticmethod(fia_workspace_types)

    def __init__(self, cann, artifact):
        self.api_path = Path(artifact["api_library"]).resolve()
        self.info = {"binary_source": "ops_transformer_source_build", "source_api_library": str(self.api_path),
                     "loaded_libraries": [], "symbol_libraries": {}, "workspace_abi_arguments": 50,
                     "input_layout": "BSND", "inner_precise": 0}
        mode = os.RTLD_LOCAL | os.RTLD_NOW | getattr(os, "RTLD_DEEPBIND", 0)
        self.source_library = ctypes.CDLL(str(self.api_path), mode=mode)
        self.info["loaded_libraries"].append(str(self.api_path))
        self.sdk_libraries = []
        for name in ("libnnopbase.so", "libascendcl.so"):
            candidates = [cann / "lib64" / name, cann / (platform.machine() + "-linux") / "lib64" / name,
                          cann / "runtime/lib64" / name]
            path = next((p for p in candidates if p.is_file()), None)
            if path is None:
                raise RuntimeError(f"Cannot find {name} in the selected CANN toolkit {cann}.")
            library = ctypes.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
            self.sdk_libraries.append(library)
            self.info["loaded_libraries"].append(str(path.resolve()))
        p, i, u = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
        self.create_tensor = self.bind("aclCreateTensor", p,
                                       [ctypes.POINTER(i), u, ctypes.c_int, ctypes.POINTER(i), i,
                                        ctypes.c_int, ctypes.POINTER(i), u, p])
        self.create_list = self.bind("aclCreateTensorList", p, [ctypes.POINTER(p), u])
        self.destroy_tensor = self.bind("aclDestroyTensor", ctypes.c_int, [p])
        self.destroy_list = self.bind("aclDestroyTensorList", ctypes.c_int, [p])
        self.recent_error = self.bind("aclGetRecentErrMsg", ctypes.c_char_p, [], required=False)
        self.workspace = self.bind(self.API_SYMBOLS[0], ctypes.c_int, self.workspace_argument_types())
        self.execute = self.bind(self.API_SYMBOLS[1], ctypes.c_int, [p, u, p, p])

    def bind(self, name, result_type, argument_types, required=True):
        libraries = [self.source_library] if name in self.API_SYMBOLS else self.sdk_libraries
        for library in libraries:
            function = getattr(library, name, None)
            if function is None:
                continue
            origin = symbol_origin(function)
            if name in self.API_SYMBOLS and origin != self.api_path:
                raise RuntimeError(f"{name} resolved to {origin}, outside the selected source-built API.")
            function.restype, function.argtypes = result_type, argument_types
            self.info["symbol_libraries"][name] = str(origin)
            return function
        if required:
            raise RuntimeError(f"Required native symbol is missing: {name}")
        return None

    def check(self, code, operation):
        if code:
            detail = self.recent_error() if self.recent_error else None
            message = detail.decode(errors="replace") if detail else "No CANN error detail"
            raise RuntimeError(f"{operation} failed ({code}): {message}")

    def tensor(self, tensor, dtype=27):
        dims = (ctypes.c_int64 * tensor.ndim)(*tensor.shape)
        strides = (ctypes.c_int64 * tensor.ndim)(*tensor.stride())
        # ACL_BF16=27, ACL_FORMAT_ND=2. All inputs are contiguous views.
        result = self.create_tensor(dims, tensor.ndim, dtype, strides, 0, 2, dims, tensor.ndim, tensor.data_ptr())
        if not result:
            raise RuntimeError("aclCreateTensor returned null.")
        return result

    def make_call(self, torch, q, k, v, spec):
        return FiaCall(self, torch, q, k, v, spec)


class FiaCall:
    def __init__(self, api, torch, q, k, v, spec):
        self.api, self.torch, self.spec = api, torch, spec
        self.handles, self.lists, self.list_buffers = [], [], []
        self.closed = False
        self.workspace_buffer = None
        self.q = q.view(1, spec.s1, spec.g, spec.d)
        self.k, self.v = (x.view(1, spec.s2, 1, spec.d) for x in (k, v))
        self.output = torch.empty_like(q)
        try:
            self.query = self._tensor(self.q)
            self.key = self._list(self.k)
            self.value = self._list(self.v)
            self.out = self._tensor(self.output.view(1, spec.s1, spec.g, spec.d))
        except Exception:
            self.close()
            raise

    def _tensor(self, tensor):
        handle = self.api.tensor(tensor)
        self.handles.append(handle)
        return handle

    def _list(self, tensor):
        handle = self._tensor(tensor)
        buffer = (ctypes.c_void_p * 1)(handle)
        result = self.api.create_list(buffer, 1)
        if not result:
            raise RuntimeError("aclCreateTensorList returned null.")
        self.list_buffers.append(buffer)
        self.lists.append(result)
        # aclTensorList owns its tensors; destroy them only through the list.
        # https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/API/aolapi/operatorlist_00028.html
        self.handles.remove(handle)
        return result

    def __call__(self):
        if self.closed:
            raise RuntimeError("FIA call is closed.")
        size, executor = ctypes.c_uint64(), ctypes.c_void_p()
        spec = self.spec
        arguments = [self.query, self.key, self.value] + [None] * 28
        arguments += [spec.g, spec.scale, 2147483647, 2147483647, b"BSND",
                      1, 0, 0, 0, 0, False, 0, 0, 0, 0,
                      self.out, None, ctypes.byref(size), ctypes.byref(executor)]
        self.api.check(self.api.workspace(*arguments), SYMBOLS[0])
        if not executor.value:
            raise RuntimeError("FIA GetWorkspaceSize returned a null executor.")
        if size.value and (self.workspace_buffer is None or self.workspace_buffer.numel() < size.value):
            # Keep the same workspace during steady-state profiling. Synchronize
            # before replacing it so a previous launch cannot outlive its buffer.
            self.torch.npu.synchronize()
            self.workspace_buffer = self.torch.empty(size.value, dtype=self.torch.uint8, device=self.q.device)
        address = self.workspace_buffer.data_ptr() if size.value else None
        stream = self.torch.npu.current_stream(self.q.device).npu_stream
        self.api.check(self.api.execute(address, size.value, executor, stream), SYMBOLS[1])
        return self.output

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.torch.npu.synchronize()
        finally:
            for handle in self.lists:
                self.api.destroy_list(handle)
            for handle in self.handles:
                self.api.destroy_tensor(handle)
            self.lists.clear()
            self.handles.clear()
            self.workspace_buffer = None
