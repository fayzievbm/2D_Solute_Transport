"""Reproduce manuscript plots and tabular accounting from supplied saved data."""
from pathlib import Path
import argparse,json,os,csv
import numpy as np
HERE=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(HERE/'plotting_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
import plot_components as pc
import figure_generation as fg
from verify_supplement import verify

class StoredData:
    def __init__(self):
        self.data=HERE/'data';self.meta=json.loads((self.data/'case_summaries.json').read_text())
    def run(self,case,**kwargs):return {'summary':{'parameters':self.meta['parameters']}}
    def metadata(self,case,level=2,dt=2.):return self.meta['cases'][f'L{level}_dt{int(dt)}'][case]
    def quantity(self,case,field,level=2,dt=2.):
        row=self.metadata(case,level,dt)
        if field=='degraded':return sum(row[n] for n in ('aqueous_degraded','active_degraded','passive_degraded'))
        if field=='adsorbed':return row['active_inventory']+row['passive_inventory']
        if field=='gross_passive_desorption':return row['event_totals']['passive_gross_desorption_amount']
        return row[field]
    def history(self,case,level=2,dt=2.):
        folder=self.data/'histories'/f'L{level}_dt{int(dt)}'
        if (folder/(case+'_history.npz')).exists():
            with np.load(folder/(case+'_history.npz')) as z:
                if 'history' in z:return z['history'].copy()
                raw=z['xor_bytes'].transpose(0,2,1).copy()
                rows=raw.reshape(raw.shape[0],-1).view("<u8")
                values=np.bitwise_xor.accumulate(rows,axis=1)
                result=np.empty(values.shape[1],dtype=[(str(n),'f8') for n in z['names']])
                for i,n in enumerate(z['names']):result[str(n)]=values[i].view("<f8")
                return result
        return np.genfromtxt(folder/(case+'_history.csv'),delimiter=',',names=True)
    def at_time(self,case,time,level=2,dt=2.):
        h=self.history(case,level,dt);i=np.flatnonzero(np.isclose(h['time_s'],time,rtol=0,atol=1e-7));assert len(i)==1
        return h[i[0]]
    def common_net_response(self,reference,changed,field,level=2,dt=2.):
        return 100*(self.quantity(changed,field,level,dt)-self.quantity(reference,field,level,dt))/self.quantity(reference,'signed_inlet_amount',level,dt)
    def flow(self,time=54000,steady=False):
        with np.load(self.data/'native'/('steady_fields.npz' if steady else 'pressure_and_velocity_fields.npz')) as z:
            out={k:z[k].copy() for k in ('x','y','volume_x','volume_y','inlet_fraction')}
            for k in ('wx','wy'):out[k]=z[k if steady else f'{int(time)}_'+k].copy()
            out['B']=z['B_ss' if steady else f'{int(time)}_B'].copy()
        return out
    def snapshot(self,case):
        with np.load(self.data/'native/midline_profiles.npz') as z:
            return {'x':z[case+'_x'].copy(),'y':np.array([0.,.4,.8]),'c':z[case+'_c'].copy()[:,None]}

def response_figure(data,destination):
    fig=plt.figure(figsize=(7.15,5.2),layout='constrained');grid=fig.add_gridspec(2,2)
    axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])]
    specs=[('B',('VM',),'(a) Dispersion at matched loading'),('B',('SM',),'(b) Hydraulic-state approximation'),('B',('A0','P'),'(c) Reaction sensitivities')]
    for ax,(ref,changes,title) in zip(axes,specs):pc.response_panel(ax,data,ref,changes,title)
    fig.supxlabel('Open squares: level 1; filled circles: level 2',fontsize=8.5)
    pc.save(fig,destination,6,plt)

def fronts(data,destination):
    report=json.loads((data.data/'front_diagnostics.json').read_text())
    with np.load(data.data/'native/midline_profiles.npz') as z:profiles={k:z[k].copy() for k in z.files}
    fig,axes=plt.subplots(2,2,figsize=(7.15,5.6),layout='constrained')
    times=(1800,3600,7200,18000,18360,21600,36000,54000)
    ends=[report['fronts'][c]['54000'][s]['midline_fronts']['0.001']['position_m'] for c in ('B','V') for s in ('production_L2','finer_L3')]
    stop=min(4.,max([.1,*[v for v in ends if v is not None]])*1.08)
    for col,case in enumerate(('B','V')):
        for grid,side,style in (('L2','production_L2','-'),('L3','finer_L3','--')):
            label=grid+', 2 s';color=pc.COLORS[case]
            axes[0,col].plot(profiles[case+'_'+grid+'_x'],profiles[case+'_'+grid+'_c']/.01,ls=style,color=color,label=label,lw=1.2)
            rows=[report['fronts'][case][str(t)][side] for t in times]
            x=np.array(times)/3600.
            axes[1,0].plot(x,[r['midline_fronts']['0.1']['position_m'] for r in rows],ls=style,color=color,label=case+' '+label,lw=1.1)
            axes[1,1].plot(x,[r['midline_transition_width_0p9_to_0p1_m'] for r in rows],ls=style,color=color,label=case+' '+label,lw=1.1)
        axes[0,col].set_xlim(0,stop);axes[0,col].set_ylim(0,1.02)
        axes[0,col].set_xlabel(r'$x$ (m)');axes[0,col].set_ylabel(r'$c/c_0$')
        axes[0,col].set_title(f'({chr(97+col)}) {case} at 15 h',loc='left');axes[0,col].legend(frameon=False,fontsize=8)
    for ax,title,ylabel in ((axes[1,0],'(c) 0.1-level front','Position (m)'),(axes[1,1],'(d) 0.9-to-0.1 width','Width (m)')):
        ax.set_title(title,loc='left');pc.finish_axes(ax,ylabel=ylabel);ax.legend(frameon=False,fontsize=7.8,ncols=2)
    pc.save(fig,destination,9,plt)

def main(output):
    verify();destination=Path(output).resolve()
    if destination.exists():raise FileExistsError('Choose a new output directory')
    destination.mkdir(parents=True);data=StoredData()
    fg.DATA=data.data/'native';fg.FIG=destination
    fg.geometry();fg.pressure();fg.concentrations()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9,'axes.labelsize':8.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'pdf.fonttype':42})
    fg.velocities()
    for fn,old,new in ((pc.plot20,20,5),(pc.plot22,22,7),(pc.plot23,23,8)):
        fn(data,destination,plt)
        for ext in ('png','pdf'):(destination/f'Figure_{old}.{ext}').replace(destination/f'Figure_{new}.{ext}')
    response_figure(data,destination);fronts(data,destination)
    import restored_figure_generation as restored
    restored.generate(destination,data.data/'native',data.data/'restored/restored_fields_profiles_histories.npz')
    import hydraulic_profiles
    hydraulic_profiles.plot(data.data/'hydraulic/B_S_SM_profiles_15h.npz',destination)
    recomputed=[]
    for case in data.meta['reported_cases']:
        row=data.metadata(case);den=row['cumulative_in']
        recomputed.append({'case':case,'dissolved_pct':100*row['dissolved_inventory']/den,
            'active_pct':100*row['active_inventory']/den,'passive_pct':100*row['passive_inventory']/den,
            'recorded_loss_pct':100*data.quantity(case,'degraded')/den})
    with (destination/'recomputed_phase_fractions.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(recomputed[0]));writer.writeheader();writer.writerows(recomputed)
    (destination/'REPRODUCTION_RESULT.json').write_text(json.dumps({'passed':True,'figures':21,'reported_cases':len(recomputed),'PDE_simulations_run':False},indent=2)+'\n')
    print(json.dumps({'passed':True,'figures':21,'reported_cases':len(recomputed),'output':str(destination)}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    main(parser.parse_args().output)
