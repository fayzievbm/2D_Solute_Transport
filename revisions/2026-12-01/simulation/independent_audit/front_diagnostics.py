"""Read-only front-resolution diagnostics for unchanged reactive B/V models.

This measures grid sensitivity of a physical reactive plume; it does not
identify all front spreading as artificial diffusion or provide an error bound.
"""
from pathlib import Path
import json
import numpy as np


LEVELS=(.9,.5,.1,.01,.001)


def downstream_crossing(x, concentration, threshold):
    """Last downstream high-to-low crossing, linearly reconstructed.

    Return None when no such crossing exists.  Multiple crossings are retained
    as metadata rather than silently assuming a monotonic profile.
    """
    candidates=[]
    for i in range(len(x)-1):
        left,right=concentration[i],concentration[i+1]
        if left>=threshold and right<threshold:
            location=x[i]+(threshold-left)*(x[i+1]-x[i])/(right-left)
            candidates.append(float(location))
    return {'position_m':candidates[-1] if candidates else None,
            'high_to_low_crossing_count':len(candidates)}


def profile_at_midline(x,y,interior,inlet_c=0.):
    """Interpolate at physical y=0.4 and use explicit water-boundary values."""
    yi=y[1:-1]
    if not yi[0]<=.4<=yi[-1]:raise ValueError('Midline lies outside interior support')
    profile=np.array([np.interp(.4,yi,row) for row in interior])
    return x,np.r_[inlet_c,profile,0.]


def front_row(x,y,c,c0,volume_x,volume_y,inlet_c):
    xx,profile=profile_at_midline(x,y,c,inlet_c)
    crossings={str(level):downstream_crossing(xx,profile,level*c0) for level in LEVELS}
    positions=[crossings[str(level)]['position_m'] for level in (.1,.9)]
    width=positions[0]-positions[1] if all(v is not None for v in positions) else None
    area=volume_x[:,None]*volume_y[None,:]
    return {'midline_fronts':crossings,'midline_transition_width_0p9_to_0p1_m':width,
            'interior_max_c_over_c0':float(np.max(c)/c0),
            'threshold_area_m2':{str(level):float(np.sum(area*(c>=level*c0))) for level in LEVELS},
            'definition':'last high-to-low centreline crossing of fixed fraction of c0; source boundary explicit, full x extent retained'}


def upwind_indicator(x,y,c,c0,wx,wy,Dx_faces,Dy_faces,theta0,cutoff=1e-4):
    """Local uniform-grid modified-equation indicator, explicitly approximate.

    |w|*h/(2*theta0*D) compares leading upwind diffusivity with physical
    reference-volume dispersion on each occupied-plume face. Nonuniformity,
    reaction and ADI error are not included in this scalar indicator.
    """
    hx,hy=np.diff(x),np.diff(y)
    cx=np.zeros_like(wx);cy=np.zeros_like(wy)
    cx[1:-1]=.5*(c[:-1]+c[1:]);cx[0]=c[0];cx[-1]=c[-1]
    cy[:,1:-1]=.5*(c[:,:-1]+c[:,1:]);cy[:,0]=c[:,0];cy[:,-1]=c[:,-1]
    result={}
    for axis,w,h,D,facec in (('x',wx,hx[:,None],Dx_faces,cx),
                             ('y',wy,hy[None,:],Dy_faces,cy)):
        mask=(facec/c0>=cutoff)&(D>0)
        ratio=np.divide(abs(w)*h,2*theta0*D,out=np.zeros_like(w),where=D>0)
        values=ratio[mask]
        result[axis]={'maximum':float(np.max(values)) if values.size else None,
                      'median':float(np.median(values)) if values.size else None,
                      'p95':float(np.quantile(values,.95)) if values.size else None,
                      'face_count':int(values.size)}
    result['scope']='Approximate locally uniform upwind/physical-dispersion ratio, not a measured artificial-diffusion coefficient or rigorous plume-error bound'
    result['plume_cutoff_c_over_c0']=cutoff
    return result


def compare_fronts(coarse,fine):
    output={}
    for key,row in fine['midline_fronts'].items():
        a=coarse['midline_fronts'][key]['position_m'];b=row['position_m']
        output[key]={'coarse_position_m':a,'fine_position_m':b,
                     'signed_change_m':b-a if a is not None and b is not None else None}
    a=coarse['midline_transition_width_0p9_to_0p1_m'];b=fine['midline_transition_width_0p9_to_0p1_m']
    return {'fronts':output,'coarse_width_m':a,'fine_width_m':b,
            'signed_width_change_m':b-a if a is not None and b is not None else None,
            'interpretation':'Observed front-width/location refinement under the same reactive PDE; no attribution of all spreading to numerical diffusion'}
