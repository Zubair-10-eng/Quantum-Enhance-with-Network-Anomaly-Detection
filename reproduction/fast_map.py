from train_esa import N,signs,perm,readout,feature_map
import numpy as np
from time import perf_counter

zz_signs=np.asarray(signs*np.roll(signs,-1,axis=1),dtype=float)

def locals_for_layer(x,p):
    if p is None:
        rz,ry,rx=x,x,np.zeros_like(x)
    else:
        rz=x*p[:8]
        ry=x*p[8:24:2]+p[9:24:2]
        rx=np.broadcast_to(p[24:32],x.shape)
    phase=np.exp(-.5j*rz)
    c,s=np.cos(ry*.5),np.sin(ry*.5)
    d,e=np.cos(rx*.5),-1j*np.sin(rx*.5)
    row1=phase*c
    row2=phase.conj()*s
    row3=phase*s
    row4=phase.conj()*c
    return [(d*(row1-row2)+e*(row3+row4)),(d*(row1+row2)+e*(row3-row4)),
            (e*(row1-row2)+d*(row3+row4)),(e*(row1+row2)+d*(row3-row4))]

def fast_map(x,p=None):
    gl=locals_for_layer(x,None if p is None else p[:64])
    state=np.ones((len(x),1),dtype=complex)
    for j in range(N):
        state=(state[:,:,None]*np.stack((gl[0][:,j],gl[2][:,j]),axis=1)[:,None,:]).reshape(len(x),-1)
    y=np.roll(x,-1,axis=1)
    if p is None:
        phases=x*y
    else:
        phases=p[32:64:4]*x*y+p[33:64:4]*x+p[34:64:4]*y+p[35:64:4]
    state=state*np.exp(-.5j*(phases@zz_signs.T))
    gl=locals_for_layer(x,None if p is None else p[64:])
    for i in range(N):
        diagonal=np.where(signs[:,i]>0,gl[0][:,i:i+1],gl[3][:,i:i+1])
        opposite=np.where(signs[:,i]>0,gl[1][:,i:i+1],gl[2][:,i:i+1])
        state=state*diagonal+state[:,perm[i]]*opposite
    return ((state.real**2+state.imag**2)@readout)/65536

def fast_embeddings(x,p):
    return np.concatenate([fast_map(x[i:i+768],p) for i in range(0,len(x),768)])

if __name__=="__main__":
    rng=np.random.default_rng(123)
    x=rng.uniform(0,2*np.pi,(1500,8))
    for p in (None,rng.uniform(-.75,.75,128)):
        t=perf_counter()
        base=np.concatenate([feature_map(x[i:i+256],p) for i in range(0,len(x),256)])
        slow=perf_counter()-t
        t=perf_counter()
        test=fast_embeddings(x,p)
        fast=perf_counter()-t
        diff=np.abs(test-base).max()
        print(slow,fast,diff,flush=True)
        assert diff<1e-12
