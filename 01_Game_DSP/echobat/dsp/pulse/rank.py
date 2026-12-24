import numpy as np
from .frontend import CM
from scipy.special import softmax

def summaries(k,probs,temperature=.2):
    a,b,c=np.log(probs.clip(1e-7,1)).T
    left=np.searchsorted(k,k-14);right=np.searchsorted(k,k+14,side='right')
    prefix=lambda x:np.r_[0,np.cumsum(x)]
    pre=prefix(a)[left]
    post=prefix(c)[-1]-prefix(c)[right]
    strength=(prefix(b)[right]-prefix(b)[left])/(right-left)
    # Penalize impossible sequences of preceding and following packets.
    logits=(pre+post)*temperature+.7*strength+.6*b
    mass=softmax(logits)
    return mass

def inputs(f,p,w):
    k,x=f
    fast=summaries(k,p,.08)
    slow=summaries(k,p,.3)
    a,b,c=p.T
    # Local peak probability and order likelihood provide complementary votes.
    early=softmax(np.log(np.maximum(1e-9,b))*.9+np.cumsum(np.log(np.maximum(a+b,.0001)))*.35)
    masses=[early,fast,slow]
    pp=np.stack([np.convolve(v,[.5,1,.5],mode='same') for v in masses])
    rank=np.max(pp,0)+.25*b
    peaks=list(np.argsort(rank)[::-1])
    sel=[]
    # Keep the best two physically distinct weak-onset alternatives even
    # if there is a very confident later propagation path.
    u=w[:,1]
    for i in np.argsort(u)[::-1]:
        if not sel or np.min(np.abs(k[i]-k[sel]))>=18:sel.append(i)
        if len(sel)==2:break

    for i in peaks:
        if not sel or np.min(np.abs(k[i]-k[sel]))>=20:sel.append(i)
        if len(sel)==7:break
    ids=np.array(sel)
    loc=k[ids]
    z=k[None,:]-loc[:,None]
    near=abs(z)<=14
    fields=[a[ids],b[ids],c[ids],rank[ids],b.max()*np.ones(len(ids)),
            np.max(np.where(z<-16,b,0),axis=1),np.max(np.where(z>16,b,0),axis=1)]
    for v in masses:
        fields.extend([v[ids],near@v,(z<-14)@v,(z>14)@v,(z<-80)@v,(z>80)@v,
         (z<-140)@v,(z>140)@v,np.sqrt((np.minimum(abs(z)*CM,100)**2)@v)])
    # Local, competing and held-back packet strengths.
    for v in [u,b,rank,x[:,0].astype(float)/18,x[:,3].astype(float)/18,x[:,4].astype(float)/18]:
        fields.append(v[ids])
        for mask in [z<-16,z>16,(z>16)&(z<100),(z<-16)&(z>-100)]:
            fields.append(np.max(np.where(mask,v,0),axis=1))
    fields.extend([np.sum((z<-16)&(u>.4),axis=1),np.sum((z>16)&(u>.4),axis=1)])
    features=np.column_stack([*fields,x[ids].astype(float)/18])
    return loc,features

def stack(f,pp,w,u,p):
    if f is None or u is None:return None
    k,x=inputs(f,pp,w)
    h,z=u
    mass=summaries(h,p,.15)
    strong=summaries(h,p,.05)
    d=h[None,:]-k[:,None]
    features=[]
    for v in (mass,strong,p[:,1]):
        features.extend([(abs(d)<=14)@v,(d<-14)@v,(d>14)@v,(d<-140)@v,(d>140)@v,
          np.max(np.where(abs(d)<=14,v,0),axis=1),np.max(np.where(d<-14,v,0),axis=1),
          np.max(np.where(d>14,v,0),axis=1)])
    # Add local phase features and measure competing evidence around other packets
    chosen=np.argmin(abs(d),axis=1)
    return k,np.column_stack([x,*features,z[chosen].astype(float)/18])

def pick(r,limit=.23):
    if r is None:return None
    k,p=r
    q=p[:,0]-.35*p[:,3]-.08*p[:,2]
    i=np.argmax(q)
    if p[i,3]>limit or p[i,0]<.10:return None
    return k[i]

