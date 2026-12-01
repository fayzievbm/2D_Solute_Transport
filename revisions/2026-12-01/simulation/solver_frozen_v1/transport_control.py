"""Conservative ADI controls with exact stage-wise net inlet matching.

The prescribed-concentration state arithmetic is copied unchanged from the
isolated corrected Step 2 base. The matched control solves the X-implicit
system's zero/unit inlet response, then applies its actual concentration
before evaluating stage diagnostics or the second reaction interval.
No original files are imported or modified. See TRANSPORT_API.txt.
"""
import numpy as np
from numba import njit,prange
from base import storage_transport as _base
from base.storage_transport import METRIC_NAMES,_xcoef,_ycoef,_record_cell,_finish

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
            delta,inlet,r,B0,Bh,B1,reaction,start_time,outlet):
    nx,ny=c.shape
    theta,lc=r[0],r[10]
    cs,up=np.empty_like(c),np.empty_like(c)
    nblocks=(ny+15)//16
    lines0=np.zeros((nblocks,28))
    lines1=np.zeros((nx,28))
    metrics=np.zeros((2,len(METRIC_NAMES)))
    events0=np.zeros((nblocks,8))
    events1=np.zeros((nx,8))
    for block in prange(nblocks):
        j0,j1=block*16,min(block*16+16,ny)
        row=lines0[block]
        row[19],row[20]=np.inf,-np.inf
        for i in range(nx):
            for j in range(j0,j1):
                co,ao,bo=c[i,j],a[i,j],b[i,j]
                an,bn,da,dp,nclip=reaction(co,ao,bo,delta,r)
                _observe(events0[block],co,ao,bo,an,bn,r,vx[i]*vy[j],delta)
                a[i,j],b[i,j]=an,bn
                volume=vx[i]*vy[j]
                row[8] += volume*da
                row[9] += volume*dp
                row[18] += nclip
                row[23] += volume*an
                row[24] += volume*bn
                row[26] += volume*(B0[i,j]*co+ao+bo)
                transfer=an-ao+bn-bo+da+dp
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
                up[i,j]=uu/diag
                cs[i,j]=rhs/diag
        for i in range(nx-1,-1,-1):
            for j in range(j0,j1):
                if i < nx-1:cs[i,j] -= up[i,j]*cs[i+1,j]
                _record_cell(row,i,j,cs[i,j],a[i,j],b[i,j],B0,Bh,wx,wy0,vx,vy,delta,lc)
    _finish(metrics[0],lines0,-1.,cs,wx,Dx,hx,vx,vy,fractions,
            inlet,outlet,theta,delta,start_time+delta)
    intermediate=metrics[0,0]
    for i in prange(nx):
        row=lines1[i]
        row[19],row[20]=np.inf,-np.inf
        for j in range(ny):
            co,ao,bo=cs[i,j],a[i,j],b[i,j]
            an,bn,da,dp,nclip=reaction(co,ao,bo,delta,r)
            _observe(events1[i],co,ao,bo,an,bn,r,vx[i]*vy[j],delta)
            a[i,j],b[i,j]=an,bn
            volume=vx[i]*vy[j]
            row[8] += volume*da
            row[9] += volume*dp
            row[18] += nclip
            row[23] += volume*an
            row[24] += volume*bn
            transfer=an-ao+bn-bo+da+dp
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
            up[i,j]=uu/diag
            c[i,j]=rhs/diag
        for j in range(ny-1,-1,-1):
            if j < ny-1:c[i,j] -= up[i,j]*c[i,j+1]
            _record_cell(row,i,j,c[i,j],a[i,j],b[i,j],Bh,B1,wx,wy1,vx,vy,delta,lc)
    _finish(metrics[1],lines1,intermediate,cs,wx,Dx,hx,vx,vy,fractions,
            inlet,outlet,theta,delta,start_time+delta)
    return metrics,cs[0,:].copy(),cs[-1,:].copy(),_sum_events(events0,events1)

@njit(cache=True, parallel=True)
def _matched_stages(c,a,b,wx,wy0,wy1,Dx,Dy,hx,hy,vx,vy,fractions,
                    delta,target,r,B0,Bh,B1,reaction,start_time,outlet):
    nx,ny=c.shape
    theta,lc=r[0],r[10]
    cs,up,unit=np.empty_like(c),np.empty_like(c),np.empty_like(c)
    nblocks=(ny+15)//16
    lines0=np.zeros((nblocks,28))
    lines1=np.zeros((nx,28))
    metrics=np.zeros((2,len(METRIC_NAMES)))
    events0=np.zeros((nblocks,8))
    events1=np.zeros((nx,8))
    for block in prange(nblocks):
        j0,j1=block*16,min(block*16+16,ny)
        row=lines0[block]
        row[19],row[20]=np.inf,-np.inf
        for i in range(nx):
            for j in range(j0,j1):
                co,ao,bo=c[i,j],a[i,j],b[i,j]
                an,bn,da,dp,nclip=reaction(co,ao,bo,delta,r)
                _observe(events0[block],co,ao,bo,an,bn,r,vx[i]*vy[j],delta)
                a[i,j],b[i,j]=an,bn
                volume=vx[i]*vy[j]
                row[8]+=volume*da
                row[9]+=volume*dp
                row[18]+=nclip
                row[23]+=volume*an
                row[24]+=volume*bn
                row[26]+=volume*(B0[i,j]*co+ao+bo)
                transfer=an-ao+bn-bo+da+dp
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
                up[i,j]=uu/diag
                cs[i,j]=rhs/diag
                unit[i,j]=response/diag
        for i in range(nx-1,-1,-1):
            for j in range(j0,j1):
                if i < nx-1:
                    cs[i,j]-=up[i,j]*cs[i+1,j]
                    unit[i,j]-=up[i,j]*unit[i+1,j]
    J0,J1=0.,0.
    for j in range(ny):
        al,bl=_xcoef(0,j,wx,Dx,hx,fractions,theta)
        J0+=vy[j]*bl*cs[0,j]
        J1+=vy[j]*(al+bl*unit[0,j])
    if not np.isfinite(J0+J1) or J1 <= 0.:
        raise ValueError('Matched inlet requires a finite positive response')
    inlet=(target-J0)/J1
    if not np.isfinite(inlet) or inlet < 0.:
        raise ValueError('Target inlet flux is infeasible for nonnegative concentration')
    for block in prange(nblocks):
        j0,j1=block*16,min(block*16+16,ny)
        row=lines0[block]
        for i in range(nx-1,-1,-1):
            for j in range(j0,j1):
                cs[i,j]+=inlet*unit[i,j]
                _record_cell(row,i,j,cs[i,j],a[i,j],b[i,j],B0,Bh,wx,wy0,vx,vy,delta,lc)
    _finish(metrics[0],lines0,-1.,cs,wx,Dx,hx,vx,vy,fractions,
            inlet,outlet,theta,delta,start_time+delta)
    intermediate=metrics[0,0]
    for i in prange(nx):
        row=lines1[i]
        row[19],row[20]=np.inf,-np.inf
        for j in range(ny):
            co,ao,bo=cs[i,j],a[i,j],b[i,j]
            an,bn,da,dp,nclip=reaction(co,ao,bo,delta,r)
            _observe(events1[i],co,ao,bo,an,bn,r,vx[i]*vy[j],delta)
            a[i,j],b[i,j]=an,bn
            volume=vx[i]*vy[j]
            row[8] += volume*da
            row[9] += volume*dp
            row[18] += nclip
            row[23] += volume*an
            row[24] += volume*bn
            transfer=an-ao+bn-bo+da+dp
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
            up[i,j]=uu/diag
            c[i,j]=rhs/diag
        for j in range(ny-1,-1,-1):
            if j < ny-1:c[i,j] -= up[i,j]*c[i,j+1]
            _record_cell(row,i,j,c[i,j],a[i,j],b[i,j],Bh,B1,wx,wy1,vx,vy,delta,lc)
    _finish(metrics[1],lines1,intermediate,cs,wx,Dx,hx,vx,vy,fractions,
            inlet,outlet,theta,delta,start_time+delta)
    return metrics,cs[0,:].copy(),cs[-1,:].copy(),_sum_events(events0,events1),inlet,J0,J1


def advance_control(c,a,b,wx_mid,wy_start,wy_end,Dx_faces,Dy_faces,
                    hx,hy,vx,vy,inlet_fraction,delta,inlet_c,parameters,
                    B_start,B_half,B_end,reaction_kernel=_base.explicit_reaction,
                    start_time=0.,outlet_c=0.,*,target_inlet_rate=None,
                    hydraulic_metrics=None):
    """Advance an unmodified-clock conservative step and return its controls.

    A target matches SIGNED inlet rate, not gross input. No inlet-value clamp,
    state clipping, mass rescaling, or reaction-parameter change is applied.
    """
    nx,ny=c.shape
    expected=((a,c.shape),(b,c.shape),(B_start,c.shape),(B_half,c.shape),
        (B_end,c.shape),(wx_mid,(nx+1,ny)),(wy_start,(nx,ny+1)),
        (wy_end,(nx,ny+1)),(Dx_faces,(nx+1,ny)),(Dy_faces,(nx,ny+1)),
        (hx,(nx+1,)),(hy,(ny+1,)),(vx,(nx,)),(vy,(ny,)),(inlet_fraction,(ny,)))
    for value,shape in expected:
        if value.shape != shape:raise ValueError(f'Expected {shape}, got {value.shape}')
    if len(parameters)<13:raise ValueError('At least 13 kinetic parameters required')
    if delta<=0 or min(B_start.min(),B_half.min(),B_end.min())<=0:
        raise ValueError('Positive half-stage duration and contents required')
    if min(hx.min(),hy.min(),vx.min(),vy.min())<=0:
        raise ValueError('Positive face distances and control-volume widths required')
    if max(abs(wy_start[:,0]).max(),abs(wy_start[:,-1]).max(),
           abs(wy_end[:,0]).max(),abs(wy_end[:,-1]).max())>1e-15:
        raise ValueError('Impermeable transverse walls are required')
    args=(c,a,b,wx_mid,wy_start,wy_end,Dx_faces,Dy_faces,hx,hy,vx,vy,
          inlet_fraction,float(delta))
    tail=(parameters,B_start,B_half,B_end,reaction_kernel,float(start_time),float(outlet_c))
    if target_inlet_rate is None:
        actual=float(inlet_c)
        if not np.isfinite(actual) or actual<0:raise ValueError('Nonnegative inlet concentration required')
        metrics,left,right,events=_fixed_stages(*args,actual,*tail)
        J0,J1=np.nan,np.nan
        residual,scale=0.,0.
    else:
        target=float(target_inlet_rate)
        if not np.isfinite(target):raise ValueError('Finite target rate required')
        metrics,left,right,events,actual,J0,J1=_matched_stages(*args,target,*tail)
        actual_rate=float((metrics[0,4]+metrics[0,5])/delta)
        residual=actual_rate-target
        scale=abs(J0)+abs(actual*J1)+abs(target)+1e-300
        if abs(residual)>max(4096*np.finfo(float).eps*scale,1e-30):
            raise ArithmeticError('Applied stage inlet rate does not match target')
    if hydraulic_metrics is None:
        hyd=_base.hydraulic_content_metrics(B_start,B_half,B_end,
                    wx_mid,wy_start,wy_end,vx,vy,delta)
    else:
        hyd=np.asarray(hydraulic_metrics)
        if hyd.shape!=(2,4) or not np.isfinite(hyd).all():
            raise ValueError('Shared hydraulic metrics must be finite 2 by 4')
    metrics[:,14:18]=hyd
    gross=_gross_boundaries(left,right,wx_mid,Dx_faces,hx,vy,
                           inlet_fraction,actual,outlet_c,parameters[0],delta)
    # Independent component reconciliation from the returned intermediate faces.
    signed=gross[:,0]-gross[:,1]-gross[:,2]+gross[:,3]
    for s in range(2):
        tolerance=4096*np.finfo(float).eps*max(float(np.sum(abs(gross[s]))),1e-300)
        if abs(signed[s]-metrics[s,1])>max(tolerance,1e-30):
            raise ArithmeticError('Gross boundary decomposition disagrees with actual ledger')
    extras=dict(stage_gross_boundary=gross,
        inlet_gross_input=float(gross[:,0].sum()),inlet_gross_output=float(gross[:,1].sum()),
        outlet_gross_output=float(gross[:,2].sum()),outlet_gross_input=float(gross[:,3].sum()),
        inlet_net_rate=float(np.sum(metrics[:,4:6])/(2*delta)),
        target_inlet_rate_residual=float(residual),target_inlet_rate_residual_scale=float(scale),
        affine_J0=float(J0),affine_J1=float(J1),stage_events=events,event_names=EVENT_NAMES)
    return metrics,float(actual),extras
