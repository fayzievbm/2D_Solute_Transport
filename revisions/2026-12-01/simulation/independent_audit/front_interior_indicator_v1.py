"""Read-only interior-face diagnostic; no boundary-closure or physical solver changes."""
import numpy as np

def upwind_indicator_interior(x,y,c,c0,wx,wy,Dx_faces,Dy_faces,theta0,cutoff=1e-4):
    """Local uniform-grid modified-equation indicator, explicitly approximate.

    |w|*h/(2*theta0*D) compares leading upwind diffusivity with physical
    reference-volume dispersion on occupied interior faces only; boundaries
    are excluded. Nonuniformity,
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
        if axis=='x':mask[0,:]=False;mask[-1,:]=False
        else:mask[:,0]=False;mask[:,-1]=False
        ratio=np.divide(abs(w)*h,2*theta0*D,out=np.zeros_like(w),where=D>0)
        values=ratio[mask]
        result[axis]={'maximum':float(np.max(values)) if values.size else None,
                      'median':float(np.median(values)) if values.size else None,
                      'p95':float(np.quantile(values,.95)) if values.size else None,
                      'face_count':int(values.size)}
    result['scope']='Occupied interior faces only: approximate locally uniform upwind/physical-dispersion ratio; inlet/outlet/walls excluded. Not an artificial-diffusion measurement or rigorous plume-error bound'
    result['excluded_face_classes']=['inlet','outlet','impermeable_y_walls']
    result['plume_cutoff_c_over_c0']=cutoff
    return result
