"""CPU accelerator for the four frozen Pulse estimators. No retraining."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import sys
import numpy as np

DIGEST='9412f4a65639c2bf99af872ae7a290853f278b2c2a8100eabd9ef54e73934794'
I=ct.c_int
P=ct.c_void_p
NODE=np.dtype([('value','f8'),('feature','i4'),('left','i4'),('right','i4'),('missing','i4')],align=True)

@lru_cache(maxsize=1)
def library():
    if sys.platform!='win32' or ct.sizeof(P)!=8 or os.getenv('ECHOBAT_PURE')=='1':
        return None
    path=Path(__file__).resolve().with_name('fast.dll')
    try:
        if sha256(path.read_bytes()).hexdigest()!=DIGEST:return None
        dll=ct.CDLL(str(path))
        for name in ('forest_i8','forest_f64'):
            fn=getattr(dll,name)
            fn.argtypes=[I,I,I,I,P,P,P,P]
            fn.restype=None
        dll.correlations.argtypes=[I,I,I,I,ct.c_double,P,P,P]
        dll.correlations.restype=None
        return dll
    except (OSError,AttributeError):
        return None

WORKERS=min(6,max(1,(os.cpu_count() or 2)//2))
pool=ThreadPoolExecutor(WORKERS,thread_name_prefix='echo-cpu')

def parallel(fn,n,grain):
    """Always wait for all work before releasing any input arrays."""
    parts=min(WORKERS,max(1,n//grain))
    if parts==1:
        fn(0,n)
        return
    size=(n+parts-1)//parts
    futures=[pool.submit(fn,i,min(n,i+size)) for i in range(size,n,size)]
    try:fn(0,size)
    finally:
        for job in futures:job.result()

@lru_cache(maxsize=4)
def compile_forest(model):
    trees=[tree.nodes for stage in model._predictors for tree in stage]
    roots=np.cumsum([0]+list(map(len,trees)),dtype=np.int32)
    nodes=np.empty(roots[-1],NODE)
    for j,tree in enumerate(trees):
        a=nodes[roots[j]:roots[j+1]]
        leaf=tree['is_leaf'].astype(bool)
        if tree['is_categorical'].any() or tree['feature_idx'].max()>=model.n_features_in_:
            return None
        a['feature']=np.where(leaf,-1,tree['feature_idx'].astype(np.int32))
        a['value']=np.where(leaf,tree['value'],tree['num_threshold'])
        a['missing']=tree['missing_go_to_left']
        for key in ('left','right'):
            dest=tree[key].astype(np.int32)
            if np.any(~leaf & ((dest<=np.arange(len(tree))) | (dest>=len(tree)))):return None
            a[key]=roots[j]+dest
    return roots[:-1],nodes

def predict(model,x):
    dll=library()
    if dll is None:return model.predict_proba(x)
    packed=compile_forest(model)
    if packed is None:return model.predict_proba(x)
    roots,nodes=packed
    x=np.ascontiguousarray(x,dtype=np.int8 if x.dtype==np.int8 else np.float64)
    n,d=x.shape
    out=np.broadcast_to(model._baseline_prediction,(n,model._baseline_prediction.size)).copy(order='C')
    width=out.shape[1]
    if d!=model.n_features_in_ or len(roots)%width:raise ValueError('Unexpected feature layout')
    kernel=dll.forest_i8 if x.dtype==np.int8 else dll.forest_f64
    def evaluate(lo,hi):
        kernel(hi-lo,d,width,len(roots),nodes.ctypes.data,roots.ctypes.data,
               x.ctypes.data+lo*x.strides[0],out.ctypes.data+lo*out.strides[0])
    parallel(evaluate,n,160)
    return model._loss.predict_proba(out)

def correlations(samples,refs,pad,floor):
    samples=np.ascontiguousarray(samples,dtype='f8')
    refs=np.ascontiguousarray(refs,dtype='f8')
    n,width=samples.shape
    span=refs.shape[1]
    if refs.shape!=(n,span) or not 0<=pad<span<=width:raise ValueError('Invalid correlation dimensions')
    out=np.empty((n,width-span+1+2*pad),'f8')
    def evaluate(lo,hi):
        library().correlations(hi-lo,width,span,pad,floor,samples.ctypes.data+lo*samples.strides[0],
            refs.ctypes.data+lo*refs.strides[0],out.ctypes.data+lo*out.strides[0])
    parallel(evaluate,n,10)
    return out

