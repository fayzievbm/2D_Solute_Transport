"""NEW ADI kinetic-extension and stable-transfer one-step prototype.

The original delta(Xmid+Ystart), delta(Xmid+Yend) spatial operators are
retained. Kinetics uses an explicitly declared effective nonnegative input,
the dissolved transfer uses new branch integrals, and raw aqueous states,
fluxes and implicit signed mobile loss remain unchanged by diagnostics.
No exact raw aqueous positivity or old-result certification is claimed.
"""
import numpy as np
from numba import njit,prange
from .base import storage_transport as _base
from .base.storage_transport import METRIC_NAMES,_xcoef,_ycoef,_record_cell,_finish
from .reaction_stable import reaction_stable
from .guard_support import (kinetic_argument,negative_nonzero,verify_domain,require_nonnegative_boundary,
    require_status_and_completion,require_affine_completion,finish_checked)
from .fast_artifacts import step_bounds,exact,Interval,record_tree
from .execution_gate import require_call


EVENT_NAMES=(
    'active_threshold_capture_count','active_threshold_release_count',
    'active_threshold_crossing_count','active_sticking_endpoint_count',
    'active_sticking_endpoint_volume','active_capacity_endpoint_count',
    'passive_capacity_endpoint_count','passive_gross_desorption_amount')


@njit(cache=True)
def _observe(e,c,a,b,an,bn,r,volume,delta):
    ar=r[4]
    if a != ar and an == ar:e[0]+=1
    if a == ar and an != ar:e[1]+=1
    if (a-ar)*(an-ar)<0:e[2]+=1
    left=r[6]*c-r[11]*ar
    right=r[7]*c-(r[8]+r[11])*ar
    if an == ar and left>=0 and right<=0:
        e[3]+=1
        e[4]+=volume
    if an == r[2]:e[5]+=1
    if bn == r[3]:e[6]+=1
    if len(r)>13:e[7]+=delta*volume*r[13]*b


@njit(cache=True)
def _sum_events(first,second):
    result=np.zeros((2,8))
    for i in range(first.shape[0]):
        for k in range(8):result[0,k]+=first[i,k]
    for i in range(second.shape[0]):
        for k in range(8):result[1,k]+=second[i,k]
    return result


@njit(cache=True)
def _gross_boundaries(left_c,right_c,wx,Dx,hx,vy,f,inlet,outlet,theta,delta):
    result=np.zeros((2,4))
    for j in range(len(vy)):
        la=max(wx[0,j],0.)*inlet+min(wx[0,j],0.)*left_c[j]
        ld=theta*Dx[0,j]/hx[0]*f[j]*(inlet-left_c[j])
        ra=max(wx[-1,j],0.)*right_c[j]+min(wx[-1,j],0.)*outlet
        rd=theta*Dx[-1,j]/hx[-1]*(right_c[j]-outlet)
        incoming=delta*vy[j]*(la+ld)
        outgoing=delta*vy[j]*(ra+rd)
        result[0,0]+=max(incoming,0.)
        result[0,1]-=min(incoming,0.)
        result[0,2]+=max(outgoing,0.)
        result[0,3]-=min(outgoing,0.)
    # The production ADI method reuses its intermediate X flux in both stages.
    result[1,:]=result[0,:]
    return result


@njit(cache=True, parallel=True)
def _fixed_stages(c,a,b,wx,wy0,wy1,Dx,Dy,hx,hy,vx,vy,fractions,
            delta,inlet,r,B0,Bh,B1,reaction,start_time,outlet,info,capture,completion,erfield,pivots):
    nx,ny=c.shape
    theta,lc=r[0],r[10]
    cs,up=np.empty_like(c),np.empty_like(c)
    nblocks=(ny+15)//16
    status_first=np.zeros((nblocks,3))
    status_second=np.zeros((nx,3))
    done_first=np.zeros(nblocks,np.uint8)
    done_second=np.zeros(nx,np.uint8)
    lines0=np.zeros((nblocks,28))
    lines1=np.zeros((nx,28))
    metrics=np.zeros((2,len(METRIC_NAMES)))
    events0=np.zeros((nblocks,8))
    events1=np.zeros((nx,8))
    extended_events0=np.zeros_like(events0)
    extended_events1=np.zeros_like(events1)
    for block in prange(nblocks):
        j0,j1=block*16,min(block*16+16,ny)
        row=lines0[block]
        row[19],row[20]=np.inf,-np.inf
        for i in range(nx):
            if status_first[block,0]!=0:break
            for j in range(j0,j1):
                co,ao,bo=c[i,j],a[i,j],b[i,j]
                ce=kinetic_argument(co)
                an,bn,da,dp,nclip,Ta,Tp,er,status=reaction(ce,ao,bo,delta,r)
                if status!=0:
                    status_first[block,0]=status;status_first[block,1]=i;status_first[block,2]=j
                    break
                erfield[0,i,j]=er
                _observe(events0[block],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
                if negative_nonzero(co):_observe(extended_events0[block],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
                a[i,j],b[i,j]=an,bn
                volume=vx[i]*vy[j]
                row[8] += volume*da
                row[9] += volume*dp
                row[18] += nclip
                row[23] += volume*an
                row[24] += volume*bn
                row[26] += volume*(B0[i,j]*co+ao+bo)
                transfer=Ta+Tp
                al,bl=_xcoef(i,j,wx,Dx,hx,fractions,theta)
                ar,br=_xcoef(i+1,j,wx,Dx,hx,fractions,theta)
                ab,bb=_ycoef(i,j,wy0,Dy,hy,theta)
                at,bt=_ycoef(i,j+1,wy0,Dy,hy,theta)
                bottom=0. if j == 0 else ab*c[i,j-1]+bb*co
                top=0. if j == ny-1 else at*co+bt*c[i,j+1]
                rhs=B0[i,j]*co-delta*(top-bottom)/vy[j]-transfer
                if i == 0:rhs += delta*al*inlet/vx[i]
                if i == nx-1:rhs -= delta*br*outlet/vx[i]
                lo=-delta*al/vx[i]
                diag=Bh[i,j]*(1+delta*lc)-delta*(bl-ar)/vx[i]
                uu=delta*br/vx[i]
                if i:
                    diag -= lo*up[i-1,j]
                    rhs -= lo*cs[i-1,j]
                if not np.isfinite(diag) or diag<=0.:
                    status_first[block,0]=10;status_first[block,1]=i;status_first[block,2]=j
                    break
                pivots[0,i,j]=diag
                up[i,j]=uu/diag
                cs[i,j]=rhs/diag
        if status_first[block,0]!=0:continue
        for i in range(nx-1,-1,-1):
            for j in range(j0,j1):
                if i < nx-1:cs[i,j] -= up[i,j]*cs[i+1,j]
                _record_cell(row,i,j,cs[i,j],a[i,j],b[i,j],B0,Bh,wx,wy0,vx,vy,delta,lc)
        done_first[block]=1
    require_status_and_completion(status_first,done_first,0,cs,a,b,1,start_time,delta,info,capture,completion)
    finish_checked(metrics[0],lines0,-1.,cs,wx,Dx,hx,vx,vy,fractions,
            inlet,outlet,theta,delta,start_time+delta,cs,a,b,r,1,start_time,info,capture)
    aX,bX=a.copy(),b.copy()
    intermediate=metrics[0,0]
    for i in prange(nx):
        row=lines1[i]
        row[19],row[20]=np.inf,-np.inf
        for j in range(ny):
            co,ao,bo=cs[i,j],a[i,j],b[i,j]
            ce=kinetic_argument(co)
            an,bn,da,dp,nclip,Ta,Tp,er,status=reaction(ce,ao,bo,delta,r)
            if status!=0:
                status_second[i,0]=status;status_second[i,1]=i;status_second[i,2]=j
                break
            erfield[1,i,j]=er
            _observe(events1[i],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
            if negative_nonzero(co):_observe(extended_events1[i],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
            a[i,j],b[i,j]=an,bn
            volume=vx[i]*vy[j]
            row[8] += volume*da
            row[9] += volume*dp
            row[18] += nclip
            row[23] += volume*an
            row[24] += volume*bn
            transfer=Ta+Tp
            al,bl=_xcoef(i,j,wx,Dx,hx,fractions,theta)
            ar,br=_xcoef(i+1,j,wx,Dx,hx,fractions,theta)
            left=al*(inlet if i == 0 else cs[i-1,j])+bl*co
            right=ar*co+br*(outlet if i == nx-1 else cs[i+1,j])
            rhs=Bh[i,j]*co-delta*(right-left)/vx[i]-transfer
            ab,bb=_ycoef(i,j,wy1,Dy,hy,theta)
            at,bt=_ycoef(i,j+1,wy1,Dy,hy,theta)
            lo=-delta*ab/vy[j]
            diag=B1[i,j]*(1+delta*lc)-delta*(bb-at)/vy[j]
            uu=delta*bt/vy[j]
            if j:
                diag -= lo*up[i,j-1]
                rhs -= lo*c[i,j-1]
            if not np.isfinite(diag) or diag<=0.:
                status_second[i,0]=10;status_second[i,1]=i;status_second[i,2]=j
                break
            pivots[1,i,j]=diag
            up[i,j]=uu/diag
            c[i,j]=rhs/diag
        if status_second[i,0]!=0:continue
        for j in range(ny-1,-1,-1):
            if j < ny-1:c[i,j] -= up[i,j]*c[i,j+1]
            _record_cell(row,i,j,c[i,j],a[i,j],b[i,j],Bh,B1,wx,wy1,vx,vy,delta,lc)
        done_second[i]=1
    require_status_and_completion(status_second,done_second,2,c,a,b,2,start_time,delta,info,capture,completion)
    finish_checked(metrics[1],lines1,intermediate,cs,wx,Dx,hx,vx,vy,fractions,
            inlet,outlet,theta,delta,start_time+delta,c,a,b,r,2,start_time,info,capture)
    return metrics,cs[0,:].copy(),cs[-1,:].copy(),_sum_events(events0,events1),cs,_sum_events(extended_events0,extended_events1),aX,bX

@njit(cache=True, parallel=True)
def _matched_stages(c,a,b,wx,wy0,wy1,Dx,Dy,hx,hy,vx,vy,fractions,
                    delta,target,r,B0,Bh,B1,reaction,start_time,outlet,info,capture,completion,erfield,pivots):
    nx,ny=c.shape
    theta,lc=r[0],r[10]
    cs,up,unit=np.empty_like(c),np.empty_like(c),np.empty_like(c)
    nblocks=(ny+15)//16
    status_first=np.zeros((nblocks,3))
    status_second=np.zeros((nx,3))
    done_first=np.zeros(nblocks,np.uint8)
    done_second=np.zeros(nx,np.uint8)
    done_applied=np.zeros(nblocks,np.uint8)
    lines0=np.zeros((nblocks,28))
    lines1=np.zeros((nx,28))
    metrics=np.zeros((2,len(METRIC_NAMES)))
    events0=np.zeros((nblocks,8))
    events1=np.zeros((nx,8))
    extended_events0=np.zeros_like(events0)
    extended_events1=np.zeros_like(events1)
    for block in prange(nblocks):
        j0,j1=block*16,min(block*16+16,ny)
        row=lines0[block]
        row[19],row[20]=np.inf,-np.inf
        for i in range(nx):
            if status_first[block,0]!=0:break
            for j in range(j0,j1):
                co,ao,bo=c[i,j],a[i,j],b[i,j]
                ce=kinetic_argument(co)
                an,bn,da,dp,nclip,Ta,Tp,er,status=reaction(ce,ao,bo,delta,r)
                if status!=0:
                    status_first[block,0]=status;status_first[block,1]=i;status_first[block,2]=j
                    break
                erfield[0,i,j]=er
                _observe(events0[block],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
                if negative_nonzero(co):_observe(extended_events0[block],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
                a[i,j],b[i,j]=an,bn
                volume=vx[i]*vy[j]
                row[8]+=volume*da
                row[9]+=volume*dp
                row[18]+=nclip
                row[23]+=volume*an
                row[24]+=volume*bn
                row[26]+=volume*(B0[i,j]*co+ao+bo)
                transfer=Ta+Tp
                al,bl=_xcoef(i,j,wx,Dx,hx,fractions,theta)
                ar,br=_xcoef(i+1,j,wx,Dx,hx,fractions,theta)
                ab,bb=_ycoef(i,j,wy0,Dy,hy,theta)
                at,bt=_ycoef(i,j+1,wy0,Dy,hy,theta)
                bottom=0. if j == 0 else ab*c[i,j-1]+bb*co
                top=0. if j == ny-1 else at*co+bt*c[i,j+1]
                rhs=B0[i,j]*co-delta*(top-bottom)/vy[j]-transfer
                response=delta*al/vx[i] if i == 0 else 0.
                if i == nx-1:rhs-=delta*br*outlet/vx[i]
                lo=-delta*al/vx[i]
                diag=Bh[i,j]*(1+delta*lc)-delta*(bl-ar)/vx[i]
                uu=delta*br/vx[i]
                if i:
                    diag-=lo*up[i-1,j]
                    rhs-=lo*cs[i-1,j]
                    response-=lo*unit[i-1,j]
                if not np.isfinite(diag) or diag<=0.:
                    status_first[block,0]=10;status_first[block,1]=i;status_first[block,2]=j
                    break
                pivots[0,i,j]=diag
                up[i,j]=uu/diag
                cs[i,j]=rhs/diag
                unit[i,j]=response/diag
        if status_first[block,0]!=0:continue
        for i in range(nx-1,-1,-1):
            for j in range(j0,j1):
                if i < nx-1:
                    cs[i,j]-=up[i,j]*cs[i+1,j]
                    unit[i,j]-=up[i,j]*unit[i+1,j]
        done_first[block]=1
    require_status_and_completion(status_first,done_first,0,cs,a,b,1,start_time,delta,info,capture,completion)
    J0,J1=0.,0.
    for j in range(ny):
        al,bl=_xcoef(0,j,wx,Dx,hx,fractions,theta)
        J0+=vy[j]*bl*cs[0,j]
        J1+=vy[j]*(al+bl*unit[0,j])
    if not np.isfinite(J0+J1) or J1 <= 0.:
        raise ValueError('Matched inlet requires a finite positive response')
    inlet=(target-J0)/J1
    require_nonnegative_boundary(inlet)
    for block in prange(nblocks):
        j0,j1=block*16,min(block*16+16,ny)
        row=lines0[block]
        for i in range(nx-1,-1,-1):
            for j in range(j0,j1):
                cs[i,j]+=inlet*unit[i,j]
                _record_cell(row,i,j,cs[i,j],a[i,j],b[i,j],B0,Bh,wx,wy0,vx,vy,delta,lc)
        done_applied[block]=1
    require_affine_completion(done_applied,1,cs,a,b,1,start_time,delta,info,capture,completion)
    finish_checked(metrics[0],lines0,-1.,cs,wx,Dx,hx,vx,vy,fractions,
            inlet,outlet,theta,delta,start_time+delta,cs,a,b,r,1,start_time,info,capture)
    aX,bX=a.copy(),b.copy()
    intermediate=metrics[0,0]
    for i in prange(nx):
        row=lines1[i]
        row[19],row[20]=np.inf,-np.inf
        for j in range(ny):
            co,ao,bo=cs[i,j],a[i,j],b[i,j]
            ce=kinetic_argument(co)
            an,bn,da,dp,nclip,Ta,Tp,er,status=reaction(ce,ao,bo,delta,r)
            if status!=0:
                status_second[i,0]=status;status_second[i,1]=i;status_second[i,2]=j
                break
            erfield[1,i,j]=er
            _observe(events1[i],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
            if negative_nonzero(co):_observe(extended_events1[i],ce,ao,bo,an,bn,r,vx[i]*vy[j],delta)
            a[i,j],b[i,j]=an,bn
            volume=vx[i]*vy[j]
            row[8] += volume*da
            row[9] += volume*dp
            row[18] += nclip
            row[23] += volume*an
            row[24] += volume*bn
            transfer=Ta+Tp
            al,bl=_xcoef(i,j,wx,Dx,hx,fractions,theta)
            ar,br=_xcoef(i+1,j,wx,Dx,hx,fractions,theta)
            left=al*(inlet if i == 0 else cs[i-1,j])+bl*co
            right=ar*co+br*(outlet if i == nx-1 else cs[i+1,j])
            rhs=Bh[i,j]*co-delta*(right-left)/vx[i]-transfer
            ab,bb=_ycoef(i,j,wy1,Dy,hy,theta)
            at,bt=_ycoef(i,j+1,wy1,Dy,hy,theta)
            lo=-delta*ab/vy[j]
            diag=B1[i,j]*(1+delta*lc)-delta*(bb-at)/vy[j]
            uu=delta*bt/vy[j]
            if j:
                diag -= lo*up[i,j-1]
                rhs -= lo*c[i,j-1]
            if not np.isfinite(diag) or diag<=0.:
                status_second[i,0]=10;status_second[i,1]=i;status_second[i,2]=j
                break
            pivots[1,i,j]=diag
            up[i,j]=uu/diag
            c[i,j]=rhs/diag
        if status_second[i,0]!=0:continue
        for j in range(ny-1,-1,-1):
            if j < ny-1:c[i,j] -= up[i,j]*c[i,j+1]
            _record_cell(row,i,j,c[i,j],a[i,j],b[i,j],Bh,B1,wx,wy1,vx,vy,delta,lc)
        done_second[i]=1
    require_status_and_completion(status_second,done_second,2,c,a,b,2,start_time,delta,info,capture,completion)
    finish_checked(metrics[1],lines1,intermediate,cs,wx,Dx,hx,vx,vy,fractions,
            inlet,outlet,theta,delta,start_time+delta,c,a,b,r,2,start_time,info,capture)
    return metrics,cs[0,:].copy(),cs[-1,:].copy(),_sum_events(events0,events1),inlet,J0,J1,cs,_sum_events(extended_events0,extended_events1),aX,bX




class StepRejected(ValueError):
    """No accepted result. Arrays retain their explicitly stated failure scope."""
    def __init__(self,cause,info,capture,completion,initial,working,half_fields,core_completed):
        super().__init__(str(cause));self.original_exception_type=type(cause).__name__
        self.observation=info.copy();self.parallel_completion=completion.copy()
        self.captured_state=capture;self.initial_state=initial;self.working_state=working
        self.raw_half_fields=half_fields;self.core_completed=core_completed;self.step_accepted=False
        self.captured_state_observed=bool(np.any(info[:,1]));self.partial_work=not core_completed
        self.captured_state_role='Observed rejected stage; partial/uninitialized cells possible if completion failed' if self.captured_state_observed else 'Before-call fallback only; do not infer an unobserved intermediate'

CANDIDATE_CLOCK={'profile':'candidate160','initial_startup_s':800.,'initial_first_argument':'1e-4*(dt/4)',
    'post_switch_time_s':18000.,'post_switch_startup_s':160.,'restart_first_argument':'0.25*1e-4*(dt/4)',
    'source_jump_smoothed':False,'all_cases_require_new_method_same_clock_forcing':True}

def _contains_negative_nonzero(array):
    u=array.view(np.uint64)
    return bool(np.any(((u&np.uint64(0x8000000000000000))!=0)&((u&np.uint64(0x7fffffffffffffff))!=0)))

def _full_hydraulic_report(B0,B1,wx,wy0,wy1,vx,vy,delta):
    h=2*delta;vol=vx[:,None]*vy[None,:]
    dx=(wx[1:]-wx[:-1])/vx[:,None]
    dy0=(wy0[:,1:]-wy0[:,:-1])/vy[None,:];dy1=(wy1[:,1:]-wy1[:,:-1])/vy[None,:]
    rate=(B1-B0)/h+dx+.5*(dy0+dy1)
    change=float(np.sum(vol*(B1-B0)))
    water=h*float(np.dot(vy,wx[0]-wx[-1]))+delta*float(np.dot(vx,wy0[:,0]-wy0[:,-1]+wy1[:,0]-wy1[:,-1]))
    report=dict(clock='hXmid+delta*(Ystart+Yend)',max_rate=float(np.max(abs(rate))),
        L1_amount=h*float(np.sum(vol*abs(rate))),signed_amount=h*float(np.sum(vol*rate)),
        content_change=change,actual_boundary_water_input=water,content_change_minus_boundary_input=change-water,
        defect_is_physical_source=False)
    if not all(np.isfinite(v) for v in report.values() if isinstance(v,float)):raise ValueError('Nonfinite full-step hydraulic diagnostic')
    return report

def advance_control(c,a,b,wx_mid,wy_start,wy_end,Dx_faces,Dy_faces,hx,hy,vx,vy,inlet_fraction,
        delta,inlet_c,parameters,B_start,B_half,B_end,reaction_kernel=reaction_stable,
        start_time=0.,outlet_c=0.,*,target_inlet_rate=None,hydraulic_metrics=None,execution=None):
    """Permit-gated production-capable operator; preparation alone grants no run.

    Physical kernels are the exact approved ADIv3 bodies. The caller MUST use
    trial state/ledgers and commit only after this entire call and postchecks.
    Errors anywhere, including diagnostics, carry observed/partial scope.
    """
    if not isinstance(c,np.ndarray) or c.ndim!=2:raise ValueError('Two-dimensional aqueous array required')
    nx,ny=c.shape
    require_call(execution,(nx,ny),reaction_kernel is reaction_stable)
    arrays=((c,(nx,ny),'c'),(a,(nx,ny),'a'),(b,(nx,ny),'b'),
        (B_start,(nx,ny),'B_start'),(B_half,(nx,ny),'B_half'),(B_end,(nx,ny),'B_end'),
        (wx_mid,(nx+1,ny),'wx'),(wy_start,(nx,ny+1),'wy_start'),(wy_end,(nx,ny+1),'wy_end'),
        (Dx_faces,(nx+1,ny),'Dx'),(Dy_faces,(nx,ny+1),'Dy'),
        (hx,(nx+1,),'hx'),(hy,(ny+1,),'hy'),(vx,(nx,),'vx'),(vy,(ny,),'vy'),
        (inlet_fraction,(ny,),'inlet_fraction'),(parameters,(14,),'parameters'))
    for value,shape,name in arrays:
        if not isinstance(value,np.ndarray) or value.shape!=shape or value.dtype!=np.float64 or not value.flags.c_contiguous:
            raise ValueError('Expected contiguous float64 '+name+' with shape '+str(shape))
        if not np.isfinite(value).all():raise ValueError('Nonfinite '+name)
    for state in (c,a,b):
        if not state.flags.writeable:raise ValueError('In-place states must be writable')
    for i,state in enumerate((c,a,b)):
        if any(np.shares_memory(state,v) for v in (c,a,b)[i+1:]) or any(np.shares_memory(state,v) for v,_,_ in arrays[3:]):
            raise ValueError('State aliases another state or fixed input')
    delta=float(delta);start_time=float(start_time);inlet_c=float(inlet_c);outlet_c=float(outlet_c)
    if not np.isfinite(delta) or not(0.<delta<=2.):raise ValueError('Declared half-step requires0<delta<=2s')
    if not np.isfinite(start_time) or start_time<0.:raise ValueError('Finite nonnegative start time required')
    require_nonnegative_boundary(inlet_c);require_nonnegative_boundary(outlet_c)
    if min(B_start.min(),B_half.min(),B_end.min(),hx.min(),hy.min(),vx.min(),vy.min())<=0.:raise ValueError('Positive content/distances/volumes required')
    if any(_contains_negative_nonzero(q) for q in (Dx_faces,Dy_faces,inlet_fraction,parameters)) or parameters[0]<=0.:
        raise ValueError('Negative coefficient/fraction or nonpositive theta')
    if np.any(inlet_fraction>1.) or not(0.<parameters[4]<parameters[2] and 0.<parameters[5]<=parameters[3]):raise ValueError('Invalid fractions/thresholds/capacities')
    for field in (wy_start,wy_end):
        wall=np.concatenate((field[:,0],field[:,-1])).view(np.uint64)
        if np.any((wall&np.uint64(0x7fffffffffffffff))!=0):raise ValueError('Exactly impermeable Y walls required')
    hyd0=_base.hydraulic_content_metrics(B_start,B_half,B_end,wx_mid,wy_start,wy_end,vx,vy,delta)
    if not np.isfinite(hyd0).all():raise ValueError('Nonfinite actual ADI hydraulic metrics')
    if hydraulic_metrics is None:hyd=hyd0
    else:
        if not isinstance(hydraulic_metrics,np.ndarray) or hydraulic_metrics.shape!=(2,4) or hydraulic_metrics.dtype!=np.float64:
            raise ValueError('Shared hydraulic metrics require float64 shape2x4')
        if not np.isfinite(hydraulic_metrics).all() or not np.array_equal(hydraulic_metrics,hyd0):raise ValueError('Shared hydraulic metrics differ from actual ADI clock')
        hyd=hydraulic_metrics
    target=None if target_inlet_rate is None else float(target_inlet_rate)
    if target is not None and not np.isfinite(target):raise ValueError('Finite target rate required')
    info=np.zeros((2,12));capture=np.stack((c.copy(),a.copy(),b.copy()))
    initial=np.stack((c.copy(),a.copy(),b.copy()));completion=np.full((3,max(nx,(ny+15)//16)+1),np.nan)
    erfield=np.zeros((2,nx,ny));pivots=np.full((2,nx,ny),np.nan)
    core_completed=False;half_fields=None
    args=(c,a,b,wx_mid,wy_start,wy_end,Dx_faces,Dy_faces,hx,hy,vx,vy,inlet_fraction,delta)
    tail=(parameters,B_start,B_half,B_end,reaction_kernel,start_time,outlet_c,info,capture,completion,erfield,pivots)
    try:
        verify_domain(c,a,b,parameters,1,start_time,delta,start_time,info,capture)
        if target is None:
            actual=inlet_c;metrics,left,right,events,cX,extension_events,aX,bX=_fixed_stages(*args,actual,*tail)
            core_completed=True;half_fields=(cX,aX,bX)
            J0,J1=np.nan,np.nan;residual=0.;scale=0.
        else:
            metrics,left,right,events,actual,J0,J1,cX,extension_events,aX,bX=_matched_stages(*args,target,*tail)
            core_completed=True;half_fields=(cX,aX,bX)
            rate=float((metrics[0,4]+metrics[0,5])/delta);residual=rate-target
            scale=abs(J0)+abs(actual*J1)+abs(target)+1e-300
            if abs(residual)>max(4096*np.finfo(float).eps*scale,1e-30):raise ArithmeticError('Applied inlet rate misses the target')
        if not np.isfinite(metrics).all():raise ValueError('Nonfinite returned metrics')
        metrics[:,14:18]=hyd
        gross=_gross_boundaries(left,right,wx_mid,Dx_faces,hx,vy,inlet_fraction,actual,outlet_c,parameters[0],delta)
        if not np.isfinite(gross).all():raise ValueError('Nonfinite gross boundary amounts')
        signed=gross[:,0]-gross[:,1]-gross[:,2]+gross[:,3]
        for stage in range(2):
            tolerance=4096*np.finfo(float).eps*max(float(np.sum(abs(gross[stage]))),1e-300)
            if abs(signed[stage]-metrics[stage,1])>max(tolerance,1e-30):raise ArithmeticError('Gross/net boundary reconciliation failed')
        volume=vx[:,None]*vy[None,:]
        initial_inventory=float(np.sum(volume*(B_start*initial[0]+initial[1]+initial[2])))
        inventory=float(np.sum(volume*(B_end*c+a+b)))
        loss=float(metrics[:,8:11].sum());R=inventory-initial_inventory-float(metrics[:,1].sum())+loss
        if not np.isfinite(initial_inventory+inventory+loss+R):raise ValueError('Nonfinite physical inventory/loss/residual')
        bounds=step_bounds(initial[0],cX,c,B_start,B_half,B_end,vx,vy,delta,parameters,erfield,metrics,
            wx_mid,Dx_faces,hx,inlet_fraction)
        leftbits=left.view(np.uint64);rightbits=right.view(np.uint64)
        ln=((leftbits&np.uint64(0x8000000000000000))!=0)&((leftbits&np.uint64(0x7fffffffffffffff))!=0)
        rn=((rightbits&np.uint64(0x8000000000000000))!=0)&((rightbits&np.uint64(0x7fffffffffffffff))!=0)
        plusgross=_gross_boundaries(np.where(ln,0.,left),np.where(rn,0.,right),wx_mid,Dx_faces,hx,vy,
            inlet_fraction,actual,outlet_c,parameters[0],delta)
        if not np.isfinite(plusgross).all():raise ValueError('Nonfinite diagnostic cplus boundary flux')
        E=bounds['grouped_E_signed_interval'];ER=Interval(exact(R)-E.upper,exact(R)-E.lower)
        positive_input=float(np.sum(gross[:,0]+gross[:,3]))
        gc=bounds['Gc_native_estimates'];gc_pos=sum(q['positive_native_estimate'] for q in gc);gc_neg=sum(q['negative_native_estimate'] for q in gc)
        extras=dict(stage_gross_boundary=gross,inlet_net_rate=float(np.sum(metrics[:,4:6])/(2*delta)),
            target_inlet_rate_residual=float(residual),target_inlet_rate_residual_scale=float(scale),affine_J0=float(J0),affine_J1=float(J1),
            stage_events=events,event_names=EVENT_NAMES,extension_involved_event_support=extension_events,
            raw_intermediate_c=cX.copy(),raw_intermediate_ca=aX,raw_intermediate_cp=bX,
            grouped_e_r=erfield.copy(),thomas_pivots=pivots.copy(),parallel_completion=completion.copy(),
            scalar_status_and_complete_work_verified=True,fast_artifact_bounds=bounds,
            initial_inventory=initial_inventory,inventory=inventory,raw_physical_mass_residual=R,
            step_only_mass_scale_S=initial_inventory+positive_input,
            grouped_E_native_estimate=bounds['grouped_E_native_estimate'],R_minus_E_interval=ER,
            R_minus_E_native_estimate=R-bounds['grouped_E_native_estimate'],physical_R_uncorrected=True,
            signed_Gc_metric=float(metrics[:,10].sum()),positive_Gc_native_estimate=gc_pos,negative_Gc_native_estimate=gc_neg,
            native_Gc_reconstruction_discrepancy=gc_pos-gc_neg-float(metrics[:,10].sum()),
            boundary_cplus_gross_diagnostic=plusgross,boundary_cplus_flux_applied=False,
            native_positive_input_difference_from_cplus=positive_input-float(np.sum(plusgross[:,0]+plusgross[:,3])),
            physical_full_step_hydraulic_defect=_full_hydraulic_report(B_start,B_end,wx_mid,wy_start,wy_end,vx,vy,delta),
            raw_state_clipped=False,exact_raw_aqueous_positivity_claimed=False,candidate_clock=dict(CANDIDATE_CLOCK),
            execution_role=execution.role,source_manifest_sha256=execution.manifest_sha256)
        return metrics,float(actual),extras
    except BaseException as exc:
        raise StepRejected(exc,info,capture,completion,initial,(c,a,b),half_fields,core_completed) from exc
