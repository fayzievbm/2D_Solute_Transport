"""Explicit raw-state and arithmetic diagnostics for the NEW ADI prototype.

This is a bounded one-step verification prototype, not an authorized PDE
producer. Negative aqueous values are never written back or clipped. Decimal
diagnostics read IEEE bits, avoiding DAZ/FTZ loss of stored subnormal artifacts.
"""
from decimal import Decimal,localcontext
from functools import lru_cache
import numpy as np
from numba import njit
from .base.storage_transport import _finish as frozen_finish
from .reaction_stable import negative_nonzero

RAW_LOWER_BOUND=-1e-12
ARTIFACT_CAP=Decimal('1e-11')
SIGNIFICANCE_FLOOR=Decimal(4096)*Decimal.from_float(np.finfo(np.float64).eps)
SIGN=0x8000000000000000
MAG=0x7fffffffffffffff
EXP=0x7ff0000000000000
FRAC=0x000fffffffffffff

@njit(cache=True)
def kinetic_argument(raw):
    # Mathematical c<0 implemented by bits under DAZ; -0 is preserved.
    return 0. if negative_nonzero(raw) else raw

@njit(cache=True)
def require_nonnegative_boundary(value):
    """Same serial bit-safe guard for prescribed and reconstructed matched BC."""
    if not np.isfinite(value) or negative_nonzero(value):
        raise ValueError('Negative or nonfinite prescribed/reconstructed boundary concentration')

@njit(cache=True)
def verify_domain(c,a,b,r,stage,start,delta,evaluation_time,info,capture):
    """Serial check OUTSIDE prange; caller has already checked all shapes."""
    code=0;ii=-1;jj=-1;phase=-1
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            values=(c[i,j],a[i,j],b[i,j])
            for p in range(3):
                value=values[p]
                bad=not np.isfinite(value)
                if p==0:bad=bad or value<RAW_LOWER_BOUND
                else:bad=bad or negative_nonzero(value) or value>r[2 if p==1 else 3]
                if bad and code==0:
                    code=1;ii=i;jj=j;phase=p
    if code:
        info[stage-1,0]=1.;info[stage-1,1]=stage;info[stage-1,2]=start
        info[stage-1,3]=delta;info[stage-1,4]=ii;info[stage-1,5]=jj;info[stage-1,6]=phase
        info[stage-1,7]=c[ii,jj] if phase==0 else a[ii,jj] if phase==1 else b[ii,jj]
        info[stage-1,11]=evaluation_time
        capture[0,:,:]=c;capture[1,:,:]=a;capture[2,:,:]=b
        raise ValueError('ADI prototype raw lower bound/finite/exact retained-stock domain rejection')

@njit(cache=True)
def require_status_and_completion(status_rows,flags,slot,c,a,b,stage,start,delta,info,capture,completion):
    row=completion[slot];row[:]=np.nan;row[0]=len(flags)
    badstatus=0;badrow=-1;completed=0
    for k in range(len(flags)):
        row[k+1]=flags[k]
        if flags[k]==1:completed+=1
        if status_rows[k,0]!=0 and badstatus==0:badstatus=int(status_rows[k,0]);badrow=k
    if badstatus or completed!=len(flags):
        info[stage-1,0]=2. if badstatus else 3.;info[stage-1,1]=stage;info[stage-1,2]=start
        info[stage-1,3]=delta;info[stage-1,8]=badstatus;info[stage-1,9]=completed;info[stage-1,10]=len(flags)
        info[stage-1,11]=start+stage*delta
        if badrow>=0:
            info[stage-1,4]=status_rows[badrow,1];info[stage-1,5]=status_rows[badrow,2]
        capture[0,:,:]=c;capture[1,:,:]=a;capture[2,:,:]=b
        if badstatus:raise ValueError('ADI prototype explicit scalar callback failure status; partial stage rejected')
        raise ValueError('ADI prototype incomplete parallel work; partial stage rejected before response/metrics')

@njit(cache=True)
def require_affine_completion(flags,slot,c,a,b,stage,start,delta,info,capture,completion):
    # Affine application has no callback, but its complete work is still checked.
    statuses=np.zeros((len(flags),3))
    require_status_and_completion(statuses,flags,slot,c,a,b,stage,start,delta,info,capture,completion)

@njit(cache=True)
def finish_checked(m,rows,old_inventory,boundary_c,wx,Dx,hx,vx,vy,f,
        inlet,outlet,theta,delta,input_time,actual_c,a,b,r,stage,start,info,capture):
    verify_domain(actual_c,a,b,r,stage,start,delta,start+stage*delta,info,capture)
    frozen_finish(m,rows,old_inventory,boundary_c,wx,Dx,hx,vx,vy,f,
        inlet,outlet,theta,delta,input_time)
