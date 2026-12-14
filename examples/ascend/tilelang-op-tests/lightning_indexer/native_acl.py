"""Thin ACLNN V2 binding using the installed CANN ABI. Tensors stay on device."""
import ctypes as C
from functools import lru_cache
import os

import torch

P = C.c_void_p
I = C.c_int64
U = C.c_uint64
S = C.c_char_p
PP, PU = C.POINTER(P), C.POINTER(U)
DT = {torch.float8_e4m3fn:36, torch.float32:0, torch.int32:3, torch.bfloat16:27}

@lru_cache(maxsize=1)
def load_api():
    library = os.environ.get("INDEXER_ACL_LIB", "libopapi_transformer.so")
    ops = C.CDLL(library)
    base = C.CDLL("libnnopbase.so")
    for suffix in ("", "Metadata"):
        name = "aclnnQuantLightningIndexerV2" + suffix
        getattr(ops, name)
        getattr(ops, name + "GetWorkspaceSize")
    base.aclCreateTensor.restype = P
    base.aclCreateTensor.argtypes = [
        C.POINTER(I), U, C.c_int, C.POINTER(I), I, C.c_int, C.POINTER(I), U, P
    ]
    base.aclDestroyTensor.argtypes = [P]
    return ops, base

def descriptor(t, base):
    n = t.dim()
    dims = (I*n)(*t.shape)
    strides = (I*n)(*t.stride())
    p = base.aclCreateTensor(dims,n,DT[t.dtype],strides,0,2,dims,n,t.data_ptr())
    if not p:
        raise RuntimeError("aclCreateTensor failed")
    return p


def summarize_metadata(words):
    """Read the Ascend 950 CANN 9.3 LI/LD enable flags and LD split counts."""
    entries = 8
    li_slots, ld_slots = 36, 72
    if len(words) != 1024:
        return {"status": "unrecognized"}
    li = [words[i * entries] for i in range(li_slots)]
    ld = [
        words[(li_slots + i) * entries : (li_slots + i + 1) * entries]
        for i in range(ld_slots)
    ]
    ld_flags = [fields[0] for fields in ld]
    workspace_counts = [fields[4] for fields in ld if fields[0] == 1]
    if any(flag not in (0, 1) for flag in li + ld_flags) or any(
        not 2 <= count <= li_slots for count in workspace_counts
    ):
        return {"status": "unrecognized"}
    return {
        "status": "decoded", "layout": "ascend950-cann-9.3-qli-v2",
        "li_cores": sum(li), "ld_aiv": sum(ld_flags),
        "ld_workspace_counts": workspace_counts,
    }

class Baseline:
    def __init__(self,q,k,qs,ks,w,rows,keys,topk,ratio=1,residual=0,batch=1):
        self.ops, self.base = load_api()
        self.stream = torch.npu.current_stream().npu_stream
        self.out = torch.empty((batch,rows,1,topk),device="npu",dtype=torch.int32)
        self.meta = torch.zeros(1024,device="npu",dtype=torch.int32)
        self.val = torch.empty(0,device="npu",dtype=torch.bfloat16)
        self.res = torch.tensor([residual]*batch,dtype=torch.int32,device="npu")
        tensors=[q.view(batch,rows,32,128),k.view(batch,keys,1,128),w.view(batch,rows,32),
                 qs.view(batch,rows,32),ks.view(batch,keys,1),self.meta,self.out,self.val,self.res]
        self.tensors=tensors
        self.desc=[]
        try:
            for tensor in tensors:
                self.desc.append(descriptor(tensor, self.base))
            Q,K,W,QS,KS,M,O,V,R=self.desc
            self.scratch={}
            R = R if ratio!=1 else None
            self.launch("Metadata",[None,None,None,None,R,32,1,128,topk,1,batch,rows,keys,b"BSND",b"BSND",3,ratio,M],
                        [P]*5+[I]*8+[S,S,I,I,P])
            torch.npu.synchronize()
        except Exception:
            self.close()
            raise
        self.args=[Q,K,W,QS,KS,None,None,None,None,R,None,None,M,topk,1,-1,b"BSND",b"BSND",3,ratio,0,O,V]
        self.types=[P]*13+[I]*3+[S,S]+[I]*3+[P,P]

    def launch(self, suffix, args, types):
        name="aclnnQuantLightningIndexerV2"+suffix
        get=getattr(self.ops,name+"GetWorkspaceSize")
        get.argtypes=types+[PU,PP]
        run=getattr(self.ops,name)
        run.argtypes=[P,U,P,P]
        size,exe=U(),P()
        rc=get(*args,C.byref(size),C.byref(exe))
        if rc: raise RuntimeError(f"{name} workspace status {rc}")
        if size.value and (suffix not in self.scratch or self.scratch[suffix].numel()<size.value):
            self.scratch[suffix]=torch.empty(size.value,dtype=torch.uint8,device="npu")
        buf=self.scratch[suffix].data_ptr() if size.value else None
        rc=run(buf,size,exe,self.stream)
        if rc: raise RuntimeError(f"{name} launch status {rc}")

    def __call__(self):
        self.launch("",self.args,self.types)
        return self.out

    def schedule_summary(self):
        return summarize_metadata(self.meta.cpu().tolist())

    def close(self):
        try:
            torch.npu.synchronize()
        finally:
            for pointer in self.desc:
                self.base.aclDestroyTensor(pointer)
            self.desc.clear()
