"""Reconstruct the condensed contact mesh. Coordinates are in metres."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from nipcloth import lib
from hand_tool import cells
lib.elements.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
lib.elements.restype=None

@lru_cache(512)
def topology(rows,opened,n):
    start=max(0,rows-5,56 if opened else 0)
    count=rows-start
    F,_=cells(start,opened)
    v0=(rows+1)*11
    width=n*10+1
    ii,jj=np.indices((count*n+1,width))
    orig=(ii%n==0)&(jj%n==0)
    grid=np.empty_like(ii)
    grid[orig]=(start+ii[orig]//n)*11+jj[orig]//n
    grid[~orig]=np.arange(v0,v0+int((~orig).sum()))
    k=np.arange(0,count*n)[:,None]*width+np.arange(10*n)
    ix=k.ravel()[:,None]+np.array([0,width,1,1,width,width+1])
    F=np.concatenate((F,grid.ravel()[ix].reshape(-1,3)))
    i,j=ii[~orig],jj[~orig]
    r=np.minimum(count-1,i//n)
    c=np.minimum(9,j//n)
    u,w=j/n-c,i/n-r
    s=np.maximum(0.,u+w-1)
    B=np.ascontiguousarray(np.column_stack([1-u-w+s,u-s,w-s,s]))
    idx=(((start+r)*11+c)[:,None]+np.array([0,1,11,12])).astype('i')
    last=(r==count-1).astype('i')
    return F,idx,B,last

def surface(z,k):
    rows=int(z['rows'][k])
    opened=int(z['logkey'][5*k,2])
    n=int(z.get('refine',3))
    return frame(z['web'][k],rows,opened,z['x'][k*5],z['axis'][k*5],n)

def frame(web,rows,opened,x,a,n):
    v=web[:rows+1].reshape(-1,3).astype('d')
    if not n or (opened and rows<=56):
        return v,cells(rows,opened)[0]
    F,idx,B,last=topology(rows,opened,n)
    r=v[-6]-x
    basis=np.ascontiguousarray([x,a,r/np.linalg.norm(r)],dtype='d')
    V=np.empty((len(v)+len(B),3))
    V[:len(v)]=v
    lib.elements(n,len(B),V[len(v):].ctypes.data,v.ctypes.data,idx.ctypes.data,
                 B.ctypes.data,last.ctypes.data,basis.ctypes.data)
    return V,F

@lru_cache(512)
def material_ids(rows,opened,n):
    start=max(0,rows-5,56 if opened else 0)
    _,coarse=cells(start,opened)
    i,j=np.indices(((rows-start)*n,10*n))
    base=(start+i//n)*20+2*(j//n)
    tri=(i%n+j%n)
    codes=base[...,None]+(tri[...,None]+np.array([0,1])>=n)
    return np.concatenate((coarse,codes.ravel()))

def material_mesh(z,k):
    rows=int(z['rows'][k])
    opened=int(z['logkey'][5*k,2])
    n=int(z['refine'])
    v,f=surface(z,k)
    ids=material_ids(rows,opened,n) if n and not (opened and rows<=56) else cells(rows,opened)[1]
    assert len(ids)==len(f)
    return v,f,ids

def patch(z,k):
    """Structured tail skin with the same order and diagonals as the FE mesh."""
    r=int(z['rows'][k])
    n=int(z['refine'])
    start=max(0,r-5,56 if z['logkey'][k*5,2] else 0)
    i,j=np.indices(((r-start)*n+1,n*10+1))
    orig=(i%n==0)&(j%n==0)
    V,F=surface(z,k)
    X=np.empty((*i.shape,3))
    X[orig]=V[(start+i[orig]//n)*11+j[orig]//n]
    X[~orig]=V[(r+1)*11:]
    return start,X

