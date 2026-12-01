"""Immutable small synthetic inputs only; no Model, Pressure or evolution."""
from pathlib import Path
import argparse
import numpy as np

def fixture():
    nx,ny=3,4
    r=np.array([.3,.01,.004,.008,.0002,.003,3e-5,2.5e-5,3e-5,7.5e-5,1e-5,2e-5,1.5e-5,0.])
    c=np.array([[.00055,.00063,.00075,.00082],[.00072,.00065,.00061,.00073],[.00080,.00085,.00077,.00069]])
    a=np.array([[.00010,.00015,.00025,.0004],[.0001,.0002,.0005,.0003],[.00005,.00008,.00011,.00016]])
    b=np.array([[.001,.002,.004,.003],[.0005,.003,.0035,.0025],[.0045,.0015,.002,.005]])
    wx=np.array([[.0002,-.0001,0.,.00015],[.00012,.00008,-.00005,.00011],
                 [-.00007,.00009,.00013,-.00006],[.00006,-.00008,.00010,.00004]])
    wy0=np.array([[0.,.00002,-.00003,.00001,0.],[0.,-.00002,.00001,.00003,0.],[0.,.00001,.00002,-.00001,0.]])
    wy1=wy0*.7
    Dx=np.array([[2e-5,3e-5,4e-5,2.5e-5],[3e-5,4e-5,2e-5,3.5e-5],
                 [4e-5,2e-5,3e-5,2.2e-5],[2.5e-5,3.5e-5,4.5e-5,2e-5]])
    Dy=np.full((nx,ny+1),1.5e-5)
    B0=np.array([[.30,.301,.302,.303],[.304,.305,.306,.307],[.308,.309,.310,.311]])
    Bh=B0+np.array([[.0005,.0006,.0004,.0003],[.0004,.0007,.0005,.0002],[.0003,.0004,.0006,.0005]])
    B1=Bh+np.array([[.0002,.0003,.0001,.0004],[.0005,.0002,.0003,.0001],[.0004,.0005,.0002,.0003]])
    return dict(state=np.stack((c,a,b)),r=r,wx=wx,wy0=wy0,wy1=wy1,Dx=Dx,Dy=Dy,
        hx=np.array([.05,.12,.16,.08]),hy=np.array([.04,.09,.13,.11,.06]),
        vx=np.array([.13,.19,.24]),vy=np.array([.11,.14,.18,.21]),
        f=np.array([.5,1.,0.,.3]),B0=B0,Bh=Bh,B1=B1,
        delta=np.array(.2),inlet=np.array(.004),outlet=np.array(.0001))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    path=Path(a.output)
    if path.exists():raise FileExistsError(path)
    np.savez_compressed(path,**fixture())
    print('Created only3x4 synthetic input fixture; no numerical step')
