"""Restore original result presentations from supplied float64 outputs only."""
from pathlib import Path
import os,json,hashlib
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'plot_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image

FIELDS=('c','ca','cp')
SCALES={'c':.01,'ca':.004,'cp':.008}
LABELS={'c':r'$c/c_0$','ca':r'$c_a/c_{a0}$','cp':r'$c_p/c_{p0}$'}
COLORS=('#1f77b4','#e17c16','#2b8c4a','#b94355')
CAPTIONS={
10:'Pressure surfaces at 0.5 h (a) and 5 h (b), regenerated from the verified pressure solution over the 0–4 m observation window. Both panels use the same pressure range and color scale. Surface sampling is reduced only for rendering; the native pressure arrays are retained.',
11:'Longitudinal and transverse pressure sections at 0.5 h (a,b) and 5 h (c,d). Longitudinal cuts use y=0.1, 0.2 and 0.4 m; transverse cuts use x=0.05, 0.25, 1 and 4 m. Profiles are interpolated between native pressure nodes at the stated physical coordinates. All panels use the same pressure scale.',
12:'Longitudinal (left) and transverse (right) concentration sections at 15 h for the constant-anisotropic reference B. Rows show c/c₀, cₐ/cₐ₀ and cₚ/cₚ₀. Longitudinal cuts use y=0.1, 0.2 and 0.4 m; transverse cuts use x=0.05, 0.1, 0.25 and 0.5 m. Cuts interpolate between interior storage nodes. Retained-phase boundary values are not inferred.',
13:'Dissolved (a), active retained (b) and passive retained (c) fields at 15 h for the exponential concentration-ramp case E1 with φ=0.001 s⁻¹. Ratios c/c₀, cₐ/cₐ₀ and cₚ/cₚ₀ use a common 0–1 display scale over the 0–2 m window. The native interior-node fields are shown; capacity normalization is for visualization only.',
14:'Dissolved concentration sections at 2 h for exponential-ramp cases E1 with φ=0.001 s⁻¹ (a,b) and E2 with φ=0.0005 s⁻¹ (c,d). Left panels show longitudinal cuts and right panels transverse cuts at the same coordinates as Figure 12. All panels display c/c₀ on the same scale.',
15:'Dissolved concentration sections at 15 h for exponential-ramp cases E1 (a,b) and E2 (c,d). The physical cuts and normalization are identical to Figure 14, permitting comparison of the early and late profiles without changing the display scale.',
16:'Active retained concentration sections at 2 h for exponential-ramp cases E1 (a,b) and E2 (c,d). Left and right panels use the longitudinal and transverse coordinates of Figure 12, respectively. All panels display cₐ/cₐ₀ on the same scale; this normalization does not change the common concentration scale in the governing equations.',
17:'Passive retained concentration sections at 2 h for exponential-ramp cases E1 (a,b) and E2 (c,d). Left and right panels use the longitudinal and transverse coordinates of Figure 12, respectively. All panels display cₚ/cₚ₀ on the same scale. The corresponding active-phase sections are in Figure 16.',
18:'Recorded three-phase concentration histories at (x,y)=(0.05,0.4) m for the constant inlet B and the exponential ramps E1/E2. Panels show c/c₀ (a), cₐ/cₐ₀ (b) and cₚ/cₚ₀ (c) over the full 15 h period. Every saved time point is retained in the supplied data; raw signed values are not clipped. These local concentrations are distinct from domain-integrated phase inventories.',
19:'Evolution of the variable-scalar-dispersion fields V from 2 h (a–c) to 15 h (d–f) under a constant inlet concentration. Columns show c/c₀, cₐ/cₐ₀ and cₚ/cₚ₀ on the same 0–1 display scale. Exact native interior fields are shown over the 0–2 m window; the computational domain extends to 64 m.',
20:'Longitudinal (left) and transverse (right) concentration sections at 15 h for variable scalar dispersion V. Rows show c/c₀, cₐ/cₐ₀ and cₚ/cₚ₀. Coordinates and display scales match Figure 12. The B/V comparison changes dispersion magnitudes and anisotropy as well as spatial variability and does not impose equivalent solute loading.'
}

def configure():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,
        'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7.5,'pdf.fonttype':42})

def save(fig,destination,n):
    fig.savefig(destination/f'Figure_{n}.png',dpi=300)
    fig.savefig(destination/f'Figure_{n}.pdf',dpi=300)
    plt.close(fig)

def pressure(native,destination):
    with np.load(native/'pressure_and_velocity_fields.npz') as z:
        x,y=z['x'],z['y'];mask=x<=4.+1e-12
        xx=x[mask];X,Y=np.meshgrid(xx,y,indexing='ij')
        fig=plt.figure(figsize=(7.15,3.4),layout='constrained')
        axes=[fig.add_subplot(1,2,i+1,projection='3d') for i in range(2)]
        for i,(time,ax) in enumerate(zip((1800,18000),axes)):
            values=z[f'{time}_p'][mask]/1000.
            peak=np.unravel_index(np.argmax(values),values.shape)
            ix=np.unique(np.r_[np.linspace(0,len(xx)-1,90,dtype=int),peak[0]])
            iy=np.unique(np.r_[np.linspace(0,len(y)-1,45,dtype=int),peak[1],np.searchsorted(y,[.38,.4,.42])])
            surface=ax.plot_surface(X[np.ix_(ix,iy)],Y[np.ix_(ix,iy)],values[np.ix_(ix,iy)],rstride=1,cstride=1,cmap='viridis',norm=Normalize(100,500),linewidth=0,antialiased=True,rasterized=True)
            ax.set(xlabel=r'$x$ (m)',ylabel=r'$y$ (m)',zlabel='',xlim=(0,4),ylim=(0,.8),zlim=(100,500))
            ax.set_title(f'({chr(97+i)}) {time/3600:g} h',loc='left');ax.set_box_aspect((1.5,1,.85));ax.view_init(25,-128)
            ax.tick_params(labelsize=7,pad=1);ax.zaxis.labelpad=1
        fig.suptitle('Pressure (kPa)',fontsize=9)
        save(fig,destination,10)
        fig,axes=plt.subplots(2,2,figsize=(7.15,5.1),layout='constrained')
        for row,time in enumerate((1800,18000)):
            p=z[f'{time}_p']/1000.
            for col,(axis,coords) in enumerate((('x',(.1,.2,.4)),('y',(.05,.25,1.,4.)))):
                ax=axes[row,col]
                for color,coord in zip(COLORS,coords):
                    values=np.array([np.interp(coord,y,r) for r in p]) if axis=='x' else np.array([np.interp(coord,x,p[:,j]) for j in range(len(y))])
                    ax.plot(x if axis=='x' else y,values,color=color,lw=1.2,label=(r'$y$' if axis=='x' else r'$x$')+f'={coord:g} m')
                ax.set_xlim((0,4) if axis=='x' else (0,.8));ax.set_ylim(100,505)
                ax.set_xlabel('$'+axis+'$ (m)');ax.set_ylabel('Pressure (kPa)');ax.grid(alpha=.2)
                ax.set_title(f'({chr(97+2*row+col)}) {time/3600:g} h',loc='left');ax.legend(frameon=False)
        save(fig,destination,11)

def cut_axes(ax,data,case,time,field,side,title):
    coordinate='x' if side=='long' else 'y';coords=data['longitudinal_y_m' if side=='long' else 'transverse_x_m']
    curves=data[f'{case}_{time}_{field}_{side}']/SCALES[field]
    for color,value,cut in zip(COLORS,coords,curves):
        ax.plot(data[case+'_'+coordinate],cut,color=color,lw=1.2,label=('$y$' if side=='long' else '$x$')+f'={value:g} m')
    ax.set_xlim((0,2) if side=='long' else (0,.8));ax.set_ylim(-.025,1.025)
    ax.set_xlabel('$'+coordinate+'$ (m)');ax.set_ylabel(LABELS[field]);ax.set_title(title,loc='left')
    ax.grid(alpha=.2);ax.legend(frameon=False,ncols=1 if side=='long' else 2,fontsize=7.3)

def three_phase_cuts(data,destination,case,number):
    fig,axes=plt.subplots(3,2,figsize=(7.15,7.0),layout='constrained')
    for row,field in enumerate(FIELDS):
        for col,side in enumerate(('long','trans')):
            cut_axes(axes[row,col],data,case,54000,field,side,f'({chr(97+2*row+col)}) {case}: '+LABELS[field])
    save(fig,destination,number)

def ramp_cuts(data,destination,field,time,number):
    fig,axes=plt.subplots(2,2,figsize=(7.15,5.15),layout='constrained')
    for row,case in enumerate(('E1','E2')):
        for col,side in enumerate(('long','trans')):
            cut_axes(axes[row,col],data,case,time,field,side,f'({chr(97+2*row+col)}) {case}, {time/3600:g} h')
    save(fig,destination,number)

def fields(data,native,destination):
    fig,axes=plt.subplots(1,3,figsize=(7.15,2.9),layout='constrained')
    for col,field in enumerate(FIELDS):
        im=axes[col].pcolormesh(data['E1_x'],data['E1_y'],(data['E1_54000_'+field+'_field']/SCALES[field]).T,shading='nearest',cmap='viridis',norm=Normalize(0,1),rasterized=True)
        axes[col].set(xlim=(0,2),ylim=(0,.8),xlabel=r'$x$ (m)',ylabel=r'$y$ (m)')
        axes[col].set_title(f'({chr(97+col)}) E1: '+LABELS[field],loc='left')
    fig.colorbar(im,ax=axes,pad=.02,shrink=.88,label='Plotted concentration ratio')
    save(fig,destination,13)
    with np.load(native/'V_final_fields.npz') as z:
        x,y=z['x'][1:-1],z['y'][1:-1];mask=x<=2.+1e-12
        final={f:z[f][mask].copy() for f in FIELDS}
    fig,axes=plt.subplots(2,3,figsize=(7.15,4.9),layout='constrained')
    for row,time in enumerate((7200,54000)):
        for col,field in enumerate(FIELDS):
            values=data[f'V_7200_{field}_field'] if time==7200 else final[field]
            im=axes[row,col].pcolormesh(data['V_x'],data['V_y'],(values/SCALES[field]).T,shading='nearest',cmap='viridis',norm=Normalize(0,1),rasterized=True)
            axes[row,col].set(xlim=(0,2),ylim=(0,.8),xlabel=r'$x$ (m)')
            if col==0:axes[row,col].set_ylabel(r'$y$ (m)')
            axes[row,col].set_title(f'({chr(97+3*row+col)}) {time/3600:g} h: '+LABELS[field],loc='left',fontsize=8.5)
    fig.colorbar(im,ax=axes,pad=.02,shrink=.91,label='Plotted concentration ratio')
    save(fig,destination,19)

def histories(data,destination):
    fig,axes=plt.subplots(3,1,figsize=(7.15,6.3),sharex=True,layout='constrained')
    for i,field in enumerate(FIELDS):
        for color,case in zip(COLORS,('B','E1','E2')):
            axes[i].plot(data[case+'_time_s']/3600.,data[case+'_point_'+field]/SCALES[field],color=color,label=case,lw=1.25,rasterized=True)
        axes[i].set_ylabel(LABELS[field]);axes[i].set_ylim(-.025,1.025);axes[i].set_xlim(0,15)
        axes[i].set_title(f'({chr(97+i)}) '+LABELS[field],loc='left');axes[i].grid(alpha=.2);axes[i].legend(frameon=False,ncols=3)
    axes[-1].set_xlabel('Time (h)');save(fig,destination,18)

def generate(destination,native,restored):
    configure();destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    with np.load(restored) as z:data={k:z[k].copy() for k in z.files}
    pressure(Path(native),destination)
    three_phase_cuts(data,destination,'B',12);fields(data,Path(native),destination)
    for field,time,number in (('c',7200,14),('c',54000,15),('ca',7200,16),('cp',7200,17)):ramp_cuts(data,destination,field,time,number)
    histories(data,destination);three_phase_cuts(data,destination,'V',20)
    manifest={}
    for number in range(10,21):
        p=destination/f'Figure_{number}.png'
        with Image.open(p) as im:
            assert im.width>=1100 and min(im.info['dpi'])>=299.99
            manifest[str(number)]={'width':im.width,'height':im.height,'dpi':im.info['dpi'],'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'caption':CAPTIONS[number]}
    (destination/'RESTORED_FIGURE_MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=True)+'\n')
    return manifest

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--native',required=True);ap.add_argument('--restored',required=True)
    args=ap.parse_args();m=generate(args.output,args.native,args.restored)
    print(json.dumps({'passed':True,'figures':len(m),'PDE_simulations_run':False}))
