"""Vectorized counterpart of rank.stack for equal-length beam grids."""
import numpy as np
from scipy.special import softmax
from .frontend import CM
from .rank import stack

def take(a, idx):
    return np.take_along_axis(a,idx,axis=1)

def masses(k,p,t1,t2):
    a,b,c=np.log(p.clip(1.e-7,1)).transpose(2,0,1)
    left=np.array([np.searchsorted(row,row-14) for row in k])
    right=np.array([np.searchsorted(row,row+14,side='right') for row in k])
    def prefix(x):
        return np.concatenate([np.zeros((len(k),1),dtype=x.dtype),np.cumsum(x,axis=1)],axis=1)
    pc=prefix(c)
    pb=prefix(b)
    position=take(prefix(a),left)+(pc[:,-1:]-take(pc,right))
    strength=(take(pb,right)-take(pb,left))/(right-left)
    return [softmax(position*t+.7*strength+.6*b,axis=1) for t in (t1,t2)]

def top(k,u,rank):
    # Peak suppression is still performed separately for each direction.
    selected=[]
    for times,w,r in zip(k,np.argsort(u,axis=1)[:,::-1],np.argsort(rank,axis=1)[:,::-1]):
        ids=[]
        positions=[]
        for candidates,n,margin in ((w,2,18),(r,7,20)):
            for i in candidates:
                value=int(times[i])
                if all(abs(value-other)>=margin for other in positions):
                    ids.append(i)
                    positions.append(value)
                    if len(ids)==n:break
        if len(ids)!=7:return None
        selected.append(ids)
    return np.array(selected)

def stack_equal(items,a_scores,weak_scores,phase_scores):
    n=len(items)
    k=np.stack([r[0][0] for r in items])
    h=np.stack([r[1][0] for r in items])
    p=a_scores.reshape(n,k.shape[1],-1)
    w=weak_scores.reshape(n,k.shape[1],-1)
    phase=phase_scores.reshape(n,h.shape[1],-1)
    a,b,c=p.transpose(2,0,1)
    u=w[:,:,1]
    early=softmax(np.log(np.maximum(1.e-9,b))*.9+
                  np.cumsum(np.log(np.maximum(a+b,.0001)),axis=1)*.35,axis=1)
    variants=[early,*masses(k,p,.08,.3)]
    conv=[]
    for v in variants:
        vv=v.astype(float)
        z=vv.copy()
        z[:,1:]+=vv[:,:-1]*.5
        z[:,:-1]+=vv[:,1:]*.5
        conv.append(z)
    rank=np.maximum.reduce(conv)+.25*b
    ids=top(k,u,rank)
    if ids is None:
        return [stack(f,s,t,v,q) for (f,v),s,t,q in zip(items,p,w,phase)]
    loc=take(k,ids)
    d=k[:,None,:]-loc[:,:,None]
    def mx(mask,val):
        return np.max(np.where(mask,val[:,None,:],0),axis=-1)
    def dot(mask,val):
        return (mask@val[:,:,None])[:,:,0]
    before,after=d<-16,d>16
    values=[take(v,ids) for v in [a,b,c,rank]]
    values.extend([np.broadcast_to(b.max(axis=1,keepdims=True),ids.shape),mx(before,b),mx(after,b)])
    masks=[abs(d)<=14,d<-14,d>14,d<-80,d>80,d<-140,d>140]
    distance=np.minimum(abs(d)*CM,100)**2
    for v in variants:
        values.extend([take(v,ids),*[dot(m,v) for m in masks],np.sqrt(dot(distance,v))])
    masks=[before,after,after&(d<100),before&(d>-100)]
    x=np.stack([r[0][1] for r in items])
    for v in [u,b,rank,*[x[:,:,j].astype(float)/18 for j in (0,3,4)]]:
        values.extend([take(v,ids),*[mx(m,v) for m in masks]])
    values.extend([np.sum(mask&(u[:,None,:]>.4),axis=-1) for mask in (before,after)])
    idx=np.arange(n)[:,None]
    extra=[]
    d=h[:,None,:]-loc[:,:,None]
    masks=[abs(d)<=14,d<-14,d>14,d<-140,d>140]
    for v in [*masses(h,phase,.15,.05),phase[:,:,1]]:
        extra.extend(dot(m,v) for m in masks)
        extra.extend(mx(m,v) for m in masks[:3])
    nearest=np.argmin(abs(d),axis=-1)
    z=np.stack([r[1][1] for r in items])
    features=np.concatenate([np.stack(values,axis=-1),x[idx,ids].astype(float)/18,
                            np.stack(extra,axis=-1),z[idx,nearest].astype(float)/18],axis=-1)
    return list(zip(loc,features))

