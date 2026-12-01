"""Scientific plots drawn from the checked data export without running a solver."""
from pathlib import Path
import os,json,hashlib,shutil
import numpy as np
OUT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(OUT/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize,SymLogNorm
from matplotlib.ticker import FuncFormatter

DATA=OUT/'verified_data';FIG=OUT/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,
                     'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
                     'pdf.fonttype':42,'svg.fonttype':'none'})
def save(fig,n):
    fig.savefig(FIG/f'Figure_{n}.png',dpi=300)
    fig.savefig(FIG/f'Figure_{n}.pdf',dpi=300)
    plt.close(fig)
def geometry():
    fig,ax=plt.subplots(figsize=(7.15,3.3),layout='constrained')
    ax.set_xlim(-1.1,5.6);ax.set_ylim(-.46,1.24);ax.axis('off')
    ax.add_patch(Rectangle((0,0),4.9,.8,facecolor='#F7F9FA',edgecolor='none'))
    ax.add_patch(Rectangle((0,0),4,.8,facecolor='#E8F1F7',edgecolor='#216A94',linestyle='--',linewidth=1.1))
    ax.plot([0,4.2],[0,0],color='black',lw=2);ax.plot([4.55,4.9],[0,0],color='black',lw=2)
    ax.plot([0,4.2],[.8,.8],color='black',lw=2);ax.plot([4.55,4.9],[.8,.8],color='black',lw=2)
    for yy in (0,.8):
        ax.plot([4.2,4.28,4.38,4.48,4.55],[yy,yy+.025,yy-.025,yy+.025,yy],color='black',lw=1.3)
    ax.plot([0,0],[0,.38],color='black',lw=2);ax.plot([0,0],[.42,.8],color='black',lw=2)
    ax.plot([0,0],[.38,.42],color='#216A94',lw=5,solid_capstyle='butt')
    ax.plot([4.9,4.9],[0,.8],color='#666666',lw=1.7)
    ax.annotate('',xy=(.48,.4),xytext=(-.8,.4),arrowprops={'arrowstyle':'->','color':'#216A94','lw':1.6})
    ax.annotate('Finite inlet\n'+r'$b=0.04$ m',xy=(0,.4),xytext=(-.95,.97),ha='left',va='center',
                arrowprops={'arrowstyle':'-','color':'#444444','lw':.8})
    ax.text(-.83,.16,r'$p=p_1$'+'\n'+r'$c=c_b(t)$',ha='left',va='center')
    ax.text(2,.91,'Impermeable walls',ha='center');ax.text(2,-.15,'Impermeable walls',ha='center')
    ax.text(2,.58,'Observation window',ha='center',color='#216A94')
    ax.text(2,.27,r'$0\leq x\leq4$ m',ha='center',color='#216A94')
    ax.text(5.03,.42,'Numerical outlet\n'+r'$p=p_0, c=0$',ha='left',va='center')
    ax.annotate('',xy=(0,-.33),xytext=(4.9,-.33),arrowprops={'arrowstyle':'<->','color':'#333333','lw':.8})
    ax.text(2.45,-.39,'Computational length '+r'$L=64$ m'+' (schematic break)',ha='center',va='top')
    ax.annotate('',xy=(-.22,0),xytext=(-.22,.8),arrowprops={'arrowstyle':'<->','color':'#333333','lw':.8})
    ax.text(-.34,.43,r'$h=0.8$ m',rotation=90,ha='center',va='center')
    ax.text(.03,-.05,'0',va='top');ax.text(3.97,-.05,'4 m',ha='right',va='top');ax.text(4.9,-.05,'64 m',ha='right',va='top')
    ax.annotate('',xy=(.75,1.12),xytext=(.12,1.12),arrowprops={'arrowstyle':'->','lw':.8})
    ax.text(.82,1.12,r'$x$',va='center')
    ax.annotate('',xy=(.12,1.21),xytext=(.12,.98),arrowprops={'arrowstyle':'->','lw':.8})
    ax.text(.03,1.20,r'$y$',ha='right')
    save(fig,1)

def pressure():
    with np.load(DATA/'pressure_and_velocity_fields.npz') as z:
        x,y=z['x'],z['y'];select=x<=4.+1e-12
        fig,axes=plt.subplots(3,1,figsize=(7.15,4.9),layout='constrained',sharex=True)
        for i,(time,ax) in enumerate(zip((1800,18000,54000),axes)):
            im=ax.pcolormesh(x[select],y,z[f'{time}_p'][select].T/1000.,shading='nearest',
                             cmap='viridis',norm=Normalize(100,500),rasterized=True)
            ax.set_xlim(0,4);ax.set_ylim(0,.8);ax.set_ylabel(r'$y$ (m)')
            ax.set_title(f'({chr(97+i)}) '+str(time/3600).rstrip('0').rstrip('.')+' h',loc='left')
        axes[-1].set_xlabel(r'$x$ (m)')
        cb=fig.colorbar(im,ax=axes,shrink=.96,pad=.02);cb.set_label('Pressure (kPa)')
        save(fig,2)

def concentrations():
    fig,axes=plt.subplots(2,3,figsize=(7.15,4.75),layout='constrained')
    fields=('c','ca','cp');scales=(.01,.004,.008)
    labels=(r'$c/c_0$',r'$c_a/c_{a0}$',r'$c_p/c_{p0}$')
    for row,case in enumerate(('B','V')):
        with np.load(DATA/(case+'_final_fields.npz')) as z:
            xx,yy=z['x'][1:-1],z['y'][1:-1];select=xx<=2.+1e-12
            for col,(field,scale,label) in enumerate(zip(fields,scales,labels)):
                values=z[field][select].T/scale
                im=axes[row,col].pcolormesh(xx[select],yy,values,shading='nearest',
                    cmap='viridis',norm=Normalize(0,1),rasterized=True)
                axes[row,col].set_xlim(0,2);axes[row,col].set_ylim(0,.8)
                axes[row,col].set_xlabel(r'$x$ (m)')
                axes[row,col].set_title(f'({chr(97+row*3+col)}) {case}: '+label,loc='left')
                if col==0:axes[row,col].set_ylabel(r'$y$ (m)')
    cb=fig.colorbar(im,ax=axes,pad=.02,shrink=.95)
    cb.set_label('Plotted concentration ratio')
    save(fig,4)

def velocities():
    flows=[]
    with np.load(DATA/'pressure_and_velocity_fields.npz') as z:
        for time in (1800,54000):
            flows.append({**{k:z[k].copy() for k in ('x','y')},
                          **{k:z[f'{time}_{k}'].copy() for k in ('wx','wy')}})
    with np.load(DATA/'steady_fields.npz') as z:flows.append({k:z[k].copy() for k in ('x','y','wx','wy')})
    fig,axes=plt.subplots(2,3,figsize=(7.15,3.9),layout='constrained')
    limits={}
    for row,component in enumerate(('wx','wy')):
        masks=[]
        for z in flows:
            xx=(z['x'][:-1]+z['x'][1:])/2 if component=='wx' else z['x'][1:-1]
            masks.append(xx<=2.+1e-12)
        maximum=max(float(np.max(np.abs(z[component][mask]))) for z,mask in zip(flows,masks))
        limits[component]={'maximum_absolute_m_s':maximum,'linear_threshold_m_s':maximum*1e-3}
        norm=SymLogNorm(linthresh=maximum*1e-3,vmin=-maximum,vmax=maximum,base=10)
        for col,(z,select,title) in enumerate(zip(flows,masks,('Transient at 0.5 h','Transient at 15 h','Steady reference'))):
            xx=(z['x'][:-1]+z['x'][1:])/2 if component=='wx' else z['x'][1:-1]
            yy=z['y'][1:-1] if component=='wx' else (z['y'][:-1]+z['y'][1:])/2
            im=axes[row,col].pcolormesh(xx[select],yy,z[component][select].T,shading='nearest',cmap='RdBu_r',norm=norm,rasterized=True)
            axes[row,col].set_xlim(0,2);axes[row,col].set_ylim(0,.8)
            axes[row,col].set_title(f'({chr(97+3*row+col)}) '+title,loc='left',fontsize=8.5)
            axes[row,col].set_xlabel(r'$x$ (m)')
            if col==0:axes[row,col].set_ylabel(r'$y$ (m)')
        bar=fig.colorbar(im,ax=axes[row,:],pad=.015,shrink=.88,
            ticks=[-maximum,-maximum*.01,0,maximum*.01,maximum],
            format=FuncFormatter(lambda v,pos:'0' if v==0 else f'{v:.1e}'))
        bar.ax.tick_params(labelsize=7.5)
        bar.set_label(r'$w_x$ (m/s)' if row==0 else r'$w_y$ (m/s)')
    save(fig,3)
    return limits

def main():
    if FIG.exists():raise FileExistsError(FIG)
    FIG.mkdir()
    geometry();pressure();concentrations()
    for old,new in ((19,3),(20,5),(21,6),(22,7),(23,8),(24,9)):
        for ext in ('png','pdf'):shutil.copyfile(DATA/f'Figure_{old}.{ext}',FIG/f'Figure_{new}.{ext}')
    from PIL import Image
    records={}
    for n in range(1,10):
        p=FIG/f'Figure_{n}.png'
        with Image.open(p) as im:
            assert im.width>=1100 and im.info.get('dpi',(0,0))[0]>=299
            records[str(n)]={'width':im.width,'height':im.height,'dpi':im.info['dpi'],
                              'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    (FIG/'figure_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps({'passed':True,'figures':9,'minimum_width':min(r['width'] for r in records.values()),'new_simulations':False}))

if __name__=='__main__':main()
