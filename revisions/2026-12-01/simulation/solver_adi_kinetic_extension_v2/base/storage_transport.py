"""Fused physical-flux ADI transport with independent hydraulic diagnostics.

Diagnostic correction: hydraulic columns 14--17 are now evaluated separately
with NumPy after the unchanged solute-state kernel. See DIAGNOSTIC_CORRECTION.txt.
The frozen solver_fused source and raw results remain preserved for provenance.

No original project modules are imported. Physical flux is w*c-theta0*D*grad(c).
delta is a HALF-step. B_start, B_half, B_end are effective content arrays on
interior control volumes. Supplied Darcy velocities follow the reviewed ADI
clock: longitudinal midpoint, transverse start/end of the full step.

Scalar compiled reaction(c,a,b,delta,r) returns
    (a_new, b_new, active_degraded_increment, passive_degraded_increment,
     projection_count).
Degraded increments and accepted adsorbed changes are per reference bulk
volume. The dissolved transfer is their sum, independently of B or theta0.
"""
import numpy as np
from numba import njit, prange


METRIC_NAMES = (
    'inventory', 'signed_boundary_input', 'positive_boundary_input',
    'boundary_output', 'inlet_advective_input', 'inlet_dispersive_input',
    'outlet_advective_output', 'outlet_dispersive_output',
    'active_degradation', 'passive_degradation', 'aqueous_degradation',
    'water_signed_boundary_input', 'water_positive_boundary_input',
    'water_boundary_output', 'content_compatibility_max_rate',
    'content_compatibility_L1_amount', 'content_compatibility_signed_amount',
    'aqueous_content_change', 'capacity_projection_count',
    'minimum_c', 'maximum_c', 'solute_balance_residual',
    'dissolved_inventory', 'active_inventory', 'passive_inventory',
    'solute_inlet_first_moment_increment',
)


@njit(cache=True)
def explicit_reaction(c, a, b, delta, r):
    """Original Euler/projection law, with explicit phase-loss bookkeeping."""
    theta, c0, ca0, cp0, car, cp1, bar, baa, bad, bp, lc, la, lp = r
    ra = bar*c-la*a if a <= car else baa*c-(bad+la)*a
    rp = bp*c-lp*b if b <= cp1 else bp*cp1*c/b-lp*b
    if a >= ca0:
        ra = min(ra, 0.)
    if b >= cp0:
        rp = min(rp, 0.)
    ta, tb = a+delta*ra, b+delta*rp
    an, bn = min(max(ta, 0.), ca0), min(max(tb, 0.), cp0)
    return an, bn, delta*la*a, delta*lp*b, int(ta != an)+int(tb != bn)


@njit(cache=True, inline='always')
def _xcoef(i, j, w, D, hx, fractions, theta):
    dispersion = theta*D[i, j]/hx[i]
    if i == 0:
        dispersion *= fractions[j]
    return max(w[i, j], 0.)+dispersion, min(w[i, j], 0.)-dispersion


@njit(cache=True, inline='always')
def _ycoef(i, j, w, D, hy, theta):
    if j == 0 or j == w.shape[1]-1:
        return 0., 0.
    dispersion = theta*D[i, j]/hy[j]
    return max(w[i, j], 0.)+dispersion, min(w[i, j], 0.)-dispersion


@njit(cache=True)
def inventory(c, a, b, B, vx, vy):
    result = 0.
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            result += vx[i]*vy[j]*(B[i,j]*c[i,j]+a[i,j]+b[i,j])
    return result


@njit(cache=True, inline='always')
def _validate_state(c,a,b):
    if not np.isfinite(c) or c < -1e-12:
        raise ValueError('Negative or nonfinite dissolved concentration; no clipping applied')
    if not np.isfinite(a+b) or a < -1e-14 or b < -1e-14:
        raise ValueError('Invalid adsorbed state')


@njit(cache=True, inline='always')
def _record_cell(row,i,j,cn,a,b,Bold,Bnew,wx,wy,vx,vy,delta,lc):
    # Only diagnostics: state arithmetic and reaction increments are unchanged.
    volume=vx[i]*vy[j]
    if not np.isfinite(cn) or cn < -1e-12 or not np.isfinite(a+b) or a < -1e-14 or b < -1e-14:
        row[27] += 1
    row[10] += volume*delta*Bnew[i,j]*lc*cn
    row[22] += volume*Bnew[i,j]*cn
    row[19],row[20] = min(row[19],cn),max(row[20],cn)
    # Hydraulic diagnostics are computed independently after the state kernel.


@njit(cache=True)
def _finish(m,rows,old_inventory,boundary_c,wx,Dx,hx,vx,vy,f,
            inlet,outlet,theta,delta,input_time):
    m[19],m[20]=np.inf,-np.inf
    initial=0.
    for i in range(rows.shape[0]):
        if rows[i,27]:
            raise ValueError('Negative or nonfinite state; no clipping applied')
        for k in (8,9,10,15,16,17,18,22,23,24):
            m[k] += rows[i,k]
        m[14] = max(m[14],rows[i,14])
        m[19],m[20] = min(m[19],rows[i,19]),max(m[20],rows[i,20])
        initial += rows[i,26]
    if old_inventory < 0.:old_inventory=initial
    nx,ny=boundary_c.shape
    for j in range(ny):
        left_c,right_c=boundary_c[0,j],boundary_c[-1,j]
        la=max(wx[0,j],0.)*inlet+min(wx[0,j],0.)*left_c
        ld=theta*Dx[0,j]/hx[0]*f[j]*(inlet-left_c)
        ra=max(wx[-1,j],0.)*right_c+min(wx[-1,j],0.)*outlet
        rd=theta*Dx[-1,j]/hx[-1]*(right_c-outlet)
        m[4] += delta*vy[j]*la
        m[5] += delta*vy[j]*ld
        m[6] += delta*vy[j]*ra
        m[7] += delta*vy[j]*rd
        left,right=delta*vy[j]*(la+ld),-delta*vy[j]*(ra+rd)
        m[2] += max(left,0.)+max(right,0.)
        m[3] -= min(left,0.)+min(right,0.)
        water_left,water_right=delta*vy[j]*wx[0,j],-delta*vy[j]*wx[-1,j]
        m[12] += max(water_left,0.)+max(water_right,0.)
        m[13] -= min(water_left,0.)+min(water_right,0.)
    m[0]=m[22]+m[23]+m[24]
    m[1]=m[2]-m[3]
    m[11]=m[12]-m[13]
    m[21]=m[0]-old_inventory-m[1]+m[8]+m[9]+m[10]
    m[25]=(m[4]+m[5])*input_time


@njit(cache=True, parallel=True)
def _stages(c,a,b,wx,wy0,wy1,Dx,Dy,hx,hy,vx,vy,fractions,
            delta,inlet,r,B0,Bh,B1,reaction,start_time,outlet):
    nx,ny=c.shape
    theta,lc=r[0],r[10]
    cs,up=np.empty_like(c),np.empty_like(c)
    nblocks=(ny+15)//16
    lines0=np.zeros((nblocks,28))
    lines1=np.zeros((nx,28))
    metrics=np.zeros((2,len(METRIC_NAMES)))
    for block in prange(nblocks):
        j0,j1=block*16,min(block*16+16,ny)
        row=lines0[block]
        row[19],row[20]=np.inf,-np.inf
        for i in range(nx):
            for j in range(j0,j1):
                co,ao,bo=c[i,j],a[i,j],b[i,j]
                an,bn,da,dp,nclip=reaction(co,ao,bo,delta,r)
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
    return metrics



def hydraulic_content_metrics(B_start,B_half,B_end,wx_mid,wy_start,wy_end,
                              vx,vy,delta):
    """Independent hydraulic diagnostics for the two physical half-stage clocks.

    Return columns 14--17: max compatibility rate, integrated absolute rate,
    signed integrated rate, and content-volume change. No solute state,
    dispersion, reaction, or parallel scratch is an input. All rates use
    (Bnew-Bold)/delta + div(w), with the production face/time convention.
    This separate NumPy implementation supersedes the reproducibly inaccurate
    second-stage fused accumulation retained in solver_fused for provenance.
    """
    if delta <= 0.:
        raise ValueError('Positive half-stage duration required')
    volume=vx[:,None]*vy[None,:]
    div_x=(wx_mid[1:,:]-wx_mid[:-1,:])/vx[:,None]
    result=np.empty((2,4),dtype=np.float64)
    for stage,(old,new,wy) in enumerate(((B_start,B_half,wy_start),
                                        (B_half,B_end,wy_end))):
        change=new-old
        rate=change/delta
        rate+=div_x
        rate+=(wy[:,1:]-wy[:,:-1])/vy[None,:]
        result[stage,0]=np.max(np.abs(rate))
        result[stage,1]=delta*np.sum(volume*np.abs(rate))
        result[stage,2]=delta*np.sum(volume*rate)
        result[stage,3]=np.sum(volume*change)
    return result


def advance_transport(c,a,b,wx_mid,wy_start,wy_end,Dx_faces,Dy_faces,
                      hx,hy,vx,vy,inlet_fraction,delta,inlet_c,parameters,
                      B_start,B_half,B_end,reaction_kernel=explicit_reaction,
                      start_time=0.,outlet_c=0.):
    """Advance one full ADI step in place and return a (2,26) metric array.

    Diagnostics explicitly expose B/velocity compatibility defects; state is
    never adjusted to conceal a defect. Closed transverse walls are required.
    All cumulative boundary quantities are per unit transverse thickness.
    """
    nx,ny = c.shape
    expected = ((a,c.shape),(b,c.shape),(B_start,c.shape),(B_half,c.shape),
                (B_end,c.shape),(wx_mid,(nx+1,ny)),(wy_start,(nx,ny+1)),
                (wy_end,(nx,ny+1)),(Dx_faces,(nx+1,ny)),(Dy_faces,(nx,ny+1)),
                (hx,(nx+1,)),(hy,(ny+1,)),(vx,(nx,)),(vy,(ny,)),
                (inlet_fraction,(ny,)),(parameters,(13,)))
    for value,shape in expected:
        if value.shape != shape:
            raise ValueError(f'Expected shape {shape}, received {value.shape}')
    if delta <= 0 or min(B_start.min(),B_half.min(),B_end.min()) <= 0:
        raise ValueError('Positive content and half-step duration required')
    if min(hx.min(),hy.min(),vx.min(),vy.min()) <= 0:
        raise ValueError('Positive mesh distances required')
    if max(abs(wy_start[:,0]).max(),abs(wy_start[:,-1]).max(),
           abs(wy_end[:,0]).max(),abs(wy_end[:,-1]).max()) > 1e-15:
        raise ValueError('This kernel requires impermeable transverse walls')
    metrics = _stages(c,a,b,wx_mid,wy_start,wy_end,Dx_faces,Dy_faces,
                      hx,hy,vx,vy,inlet_fraction,delta,inlet_c,parameters,
                      B_start,B_half,B_end,reaction_kernel,float(start_time),float(outlet_c))
    metrics[:,14:18] = hydraulic_content_metrics(
        B_start,B_half,B_end,wx_mid,wy_start,wy_end,vx,vy,delta)
    return metrics


def metric_dict(row):
    return {name:float(value) for name,value in zip(METRIC_NAMES,row)}
