from fast_map import locals_for_layer
from train_esa import N,feature_map
import numpy as np
from time import perf_counter

basis=np.array([1.,-1.])
environment_signs=np.outer(basis,basis)
root2=np.sqrt(2)

def projected_map(x,p=None):
    u0=locals_for_layer(x,None if p is None else p[:64])
    u1=locals_for_layer(x,None if p is None else p[64:])
    a=np.stack((u0[0],u0[2]),axis=-1)/root2
    u=np.stack(u1,axis=-1).reshape(len(x),N,2,2)/root2
    prob=a.real*a.real+a.imag*a.imag
    y=np.roll(x,-1,axis=1)
    if p is None:
        angles=x*y
    else:
        angles=p[32:64:4]*x*y+p[33:64:4]*x+p[34:64:4]*y+p[35:64:4]
    out=np.empty((len(x),16))
    for j in range(N):
        i,k,ell=(j-1)%N,(j+1)%N,(j+2)%N
        left=angles[:,i,None,None]*basis[None,:,None]
        right=angles[:,j,None,None]*basis[None,None,:]
        neighbor_prob=prob[:,i,:,None]*prob[:,k,None,:]
        phi=np.exp(-.5j*(left+right))
        conditional=np.stack((a[:,j,0,None,None]*phi,a[:,j,1,None,None]*phi.conj()),axis=-1)
        obs=np.einsum("not,nlrt->nlro",u[:,j],conditional,optimize=False)
        out[:,j]=np.sum(neighbor_prob*(np.abs(obs[...,0])**2-np.abs(obs[...,1])**2),axis=(1,2))
        right=angles[:,k,None,None]*basis[None,None,:]
        neighbor_prob=prob[:,i,:,None]*prob[:,ell,None,:]
        phase_pair=left[...,None,None]*basis[None,None,None,:,None]
        phase_pair=phase_pair+right[...,None,None]*basis[None,None,None,None,:]
        phase_pair=phase_pair+angles[:,j,None,None,None,None]*environment_signs[None,None,None,:,:]
        local=a[:,j,:,None]*a[:,k,None,:]
        phi=np.exp(-.5j*phase_pair)*local[:,None,None,:,:]
        first=np.einsum("not,nlrts->nlros",u[:,j],phi,optimize=False)
        second=np.einsum("nps,nlros->nlrop",u[:,k],first,optimize=False)
        moment=np.sum(np.abs(second)**2*environment_signs,axis=(3,4))
        out[:,N+j]=np.sum(neighbor_prob*moment,axis=(1,2))
    return out

def projected_embeddings(x,p):
    return np.concatenate([projected_map(x[i:i+3072],p) for i in range(0,len(x),3072)])

if __name__=="__main__":
    rng=np.random.default_rng(123)
    x=rng.uniform(0,2*np.pi,(4096,8))
    for p in (None,rng.uniform(-.75,.75,128)):
        t=perf_counter()
        reference=np.concatenate([feature_map(x[i:i+256],p) for i in range(0,len(x),256)])
        slow=perf_counter()-t
        t=perf_counter()
        test=projected_embeddings(x,p)
        fast=perf_counter()-t
        diff=np.abs(test-reference).max()
        print(slow,fast,diff,flush=True)
        assert diff<1e-12
