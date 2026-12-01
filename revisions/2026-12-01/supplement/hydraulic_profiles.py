"""Plot verified hydraulic concentration profiles from exported float64 data."""
from pathlib import Path
import argparse,os,json,hashlib
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'plot_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CASES=('B','S','SM')
STYLE={'B':('#216A94','-'),'S':('#626262','--'),'SM':('#2D8D9B','-.')}
CAPTION=('Dissolved concentration profiles at 15 h for transient hydraulics B, the prior-equilibrated hydraulic reference S, and the matched-net-input steady control SM. '
         'Panels (a,b) show the longitudinal section at y=0.4 m and the transverse section at x=0.05 m, respectively. '
         'All cases and both panels use c/c₀ with the same 0–1.1 vertical scale. Curves are exact interior-node lines from the common production grid; no field smoothing is applied. '
         'SM uses a reconstructed inlet concentration that can exceed c₀. Its comparison with B retains the associated storage and source-history differences at matched net input. '
         'Table S7 provides the unrounded coordinates and concentrations.')

def plot(data_file,destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,'axes.labelsize':9,
                         'legend.fontsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.85),layout='constrained',sharey=True)
    with np.load(data_file) as z:
        for ax,side,coordinate,title in zip(axes,('longitudinal','transverse'),('x','y'),
             ('(a) Longitudinal, '+r'$y=0.4$ m','(b) Transverse, '+r'$x=0.05$ m')):
            for case in CASES:
                color,style=STYLE[case]
                ax.plot(z[case+'_'+coordinate+'_m'],z[case+'_'+side+'_c']/.01,color=color,ls=style,lw=1.35,label=case)
            ax.set_title(title,loc='left');ax.set_xlabel('$'+coordinate+'$ (m)')
            ax.set_xlim((0,2) if coordinate=='x' else (0,.8));ax.set_ylim(0,1.1)
            ax.set_yticks(np.arange(0,1.01,.2));ax.set_ylabel(r'$c/c_0$')
            ax.grid(alpha=.2,linewidth=.6);ax.legend(frameon=False,loc='upper right',ncols=1)
    for ext in ['png','pdf']:fig.savefig(destination/('Figure_21.'+ext),dpi=600)
    plt.close(fig)
    return {'figure':21,'cases':list(CASES),'time_h':15,'normalization':'c/c0, c0=0.01',
            'shared_vertical_limits':[0.,1.1],'PNG_dpi':600,'PDE_simulations_run':False}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'data/hydraulic/B_S_SM_profiles_15h.npz')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();assert not a.output.exists(),'Use a new figure directory'
    print(json.dumps(plot(a.data,a.output)))
if __name__=='__main__':main()
