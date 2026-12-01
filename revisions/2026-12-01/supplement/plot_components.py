import numpy as np
COLORS={'B': '#216A94', 'V': '#D5742F', 'I': '#478B68', 'VM': '#AB6093', 'S': '#626262', 'SM': '#2D8D9B', 'A0': '#AF4E48', 'P': '#92952F', 'E1': '#BA79B5', 'E2': '#629F71', 'UP': '#6E538E', 'F1': '#BD6290', 'F2': '#498A65'}
FATE_COLORS={'Dissolved': '#4C93C3', 'Active adsorbed': '#F3AF59', 'Passive adsorbed': '#7585B8', 'Recorded loss': '#55A18C', 'Upstream return': '#AAAAAA', 'Downstream output': '#424242'}

def save(fig,destination,number,plt):
    fig.savefig(destination/f'Figure_{number}.png',dpi=300)
    fig.savefig(destination/f'Figure_{number}.pdf',dpi=300)
    plt.close(fig)

def finish_axes(ax,xlabel='Time (h)',ylabel=None):
    ax.set_xlabel(xlabel)
    if ylabel is not None:ax.set_ylabel(ylabel)
    ax.grid(alpha=.2,linewidth=.6)
    ax.set_axisbelow(True)

def plot19(data,destination,plt,colors):
    """Direct raw Darcy face components, with identical row color scales."""
    flows=[data.flow(1800),data.flow(54000),data.flow(steady=True)]
    titles=['Transient at 0.5 h','Transient at 15 h','Steady reference']
    fig,axes=plt.subplots(2,3,figsize=(7.15,3.9),layout='constrained')
    limits={}
    for row,component in enumerate(('wx','wy')):
        vlim=max(float(np.max(abs(z[component][
            ((z['x'][:-1]+z['x'][1:])/2 if component=='wx' else z['x'][1:-1])<=2.+1e-12]))) for z in flows)
        if vlim<=0:raise ValueError('Velocity component is identically zero')
        limits[component]=vlim
        norm=colors.TwoSlopeNorm(vmin=-vlim,vcenter=0.,vmax=vlim)
        for col,(z,title) in enumerate(zip(flows,titles)):
            xx=(z['x'][:-1]+z['x'][1:])/2 if component=='wx' else z['x'][1:-1]
            yy=z['y'][1:-1] if component=='wx' else (z['y'][:-1]+z['y'][1:])/2
            select=xx<=2.+1e-12
            image=axes[row,col].pcolormesh(xx[select],yy,z[component][select].T,
                        shading='nearest',cmap='RdBu_r',norm=norm,rasterized=True)
            axes[row,col].set_xlim(0,2);axes[row,col].set_ylim(0,.8)
            axes[row,col].set_title(f'({chr(97+3*row+col)}) '+title,loc='left',fontsize=8.5)
            axes[row,col].set_xlabel(r'$x$ (m)')
            if col==0:axes[row,col].set_ylabel(r'$y$ (m)')
        bar=fig.colorbar(image,ax=axes[row,:],pad=.015,shrink=.88)
        bar.set_label(r'$w_x$ (m/s)' if row==0 else r'$w_y$ (m/s)')
        bar.formatter.set_powerlimits((-3,3));bar.update_ticks()
    save(fig,destination,19,plt)
    return {'symmetric_component_limits_m_s':limits,'window_x_m':[0.,2.],
            'direct_face_fields':True}

def response_panel(ax,data,reference,changes,title):
    phases=('dissolved_inventory','adsorbed','degraded')
    labels=('Dissolved','Adsorbed','Recorded loss\n(signed aqueous)')
    x=np.arange(3)
    outputs={}
    for k,changed in enumerate(changes):
        offset=(k-(len(changes)-1)/2)*.16
        fine=np.array([data.common_net_response(reference,changed,q) for q in phases])
        medium=np.array([data.common_net_response(reference,changed,q,1,2.) for q in phases])
        for x0,y0,y1 in zip(x+offset,medium,fine):
            ax.plot([x0,x0],[y0,y1],color=COLORS[changed],linewidth=.8,alpha=.65)
        ax.scatter(x+offset,medium,marker='s',s=29,facecolors='white',edgecolors=COLORS[changed],linewidths=1.1)
        ax.scatter(x+offset,fine,marker='o',s=20,color=COLORS[changed],label=changed+' − '+reference,zorder=3)
        outputs[changed+'_minus_'+reference]={'level1_percent_of_reference_net_supply':medium.tolist(),
                                             'level2_percent_of_reference_net_supply':fine.tolist()}
    ax.axhline(0.,color='#666666',linewidth=.7)
    ax.set_xticks(x,labels);ax.set_title(title,loc='left')
    finish_axes(ax,xlabel='',ylabel='Difference / reference net supply\n(percentage points)')
    ax.legend(frameon=False,fontsize=8.5)
    return outputs

def plot23(data,destination,plt):
    fig,axes=plt.subplots(2,2,figsize=(7.15,5.2),layout='constrained')
    a,b,c,d=axes.ravel()
    order=('B','E1','E2','F1','F2')
    baseline=data.quantity('B','signed_inlet_amount')
    centroids=[]
    for case in order:
        h=data.history(case)
        style='--' if case in ('E1','E2') else '-.' if case in ('F1','F2') else '-'
        a.plot(h['time_s']/3600.,h['signed_inlet_amount']/baseline,color=COLORS[case],linestyle=style,label=case)
        q=data.metadata(case)
        if q['signed_inlet_amount']<=0:raise ValueError('Net-input timing centroid requires positive final supply')
        centroids.append(q['signed_inlet_first_moment']/q['signed_inlet_amount']/3600.)
    a.set_title('(a) Original and designed source histories',loc='left',fontsize=8.5)
    finish_axes(a,ylabel=r'$N_{in}(t)/N_B(15\ h)$');a.legend(frameon=False,fontsize=8,ncols=3)
    b.bar(np.arange(5),centroids,color=[COLORS[n] for n in order],width=.65)
    b.set_xticks(np.arange(5),order);b.set_title('(b) Timing of net inlet loading',loc='left')
    finish_axes(b,xlabel='',ylabel='Net input timing centroid (h)')
    c0=data.run('B')['summary']['parameters']['c_inlet']
    for case in order:
        z=data.snapshot(case);xx=z['x'][1:-1];yy=z['y'][1:-1]
        j=int(np.argmin(abs(yy-.4)))
        if abs(yy[j]-.4)>1e-10:raise ValueError('Midline is absent from the nested grid')
        mask=xx<=4.+1e-12
        style='--' if case in ('E1','E2') else '-.' if case in ('F1','F2') else '-'
        c.plot(xx[mask],z['c'][mask,j]/c0,color=COLORS[case],linestyle=style,label=case)
    c.set_title('(c) Final dissolved midline profile',loc='left')
    finish_axes(c,xlabel=r'$x$ (m)',ylabel=r'$c/c_0$');c.legend(frameon=False,fontsize=8,ncols=3)
    response=response_panel(d,data,'B',('F1','F2'),'(d) Equal-final-net timing responses')
    save(fig,destination,23,plt)
    return {'net_input_timing_centroid_h':dict(zip(order,centroids)),
            'timing_response':response,
            'F_normalization':{n:data.metadata(n)['source']['shaped_flux_normalization'] for n in ('F1','F2')}}

def plot20(data,destination,plt):
    fig,axes=plt.subplots(2,2,figsize=(7.15,5.15),layout='constrained')
    a,b,c,d=axes.ravel()
    for case in ('B','S'):
        h=data.history(case);t=h['time_s']/3600.
        good=(h['time_s']>0)&(h['water_inlet_rate_at_time']>0)
        a.plot(t[good],h['water_inlet_rate_at_time'][good],color=COLORS[case],label=case)
        b.plot(t,h['water_in'],color=COLORS[case],label=case+' input')
        b.plot(t,h['water_out'],color=COLORS[case],linestyle='--',label=case+' output')
    a.set_yscale('log');a.set_title('(a) Inlet water discharge',loc='left')
    finish_axes(a,ylabel=r'$Q_w$ (m$^2$/s)');a.legend(frameon=False,fontsize=8.5)
    b.set_title('(b) Cumulative water exchange',loc='left')
    finish_axes(b,ylabel=r'Water amount (m$^2$)');b.legend(frameon=False,fontsize=8,ncols=2)
    for case in ('B','V','I','S'):
        h=data.history(case)
        c.plot(h['time_s']/3600.,h['signed_inlet_amount'],color=COLORS[case],label=case)
    c.set_title('(c) Net solute supplied at inlet',loc='left')
    finish_axes(c,ylabel=r'$N_{in}$ (m$^2$)');c.legend(frameon=False,fontsize=8.5,ncols=2)
    c0=data.run('B')['summary']['parameters']['c_inlet']
    for case in ('VM','SM','F1','F2'):
        h=data.history(case);good=h['time_s']>0
        d.plot(h['time_s'][good]/3600.,h['last_applied_inlet_c'][good]/c0,
               color=COLORS[case],label=case)
    d.axhline(1.,color='#777777',linestyle=':',linewidth=.8)
    d.set_title('(d) Designed inlet concentration',loc='left')
    finish_axes(d,ylabel=r'$c_b/c_0$');d.legend(frameon=False,fontsize=8,ncols=2)
    save(fig,destination,20,plt)
    return {'designed_cb_full_step_ranges':{case:[data.metadata(case)['cb_min'],
                     data.metadata(case)['cb_max']] for case in ('VM','SM','F1','F2')},
            'water_initial_point_omitted_from_log_plot':True}

def plot22(data,destination,plt):
    fig,axes=plt.subplots(2,2,figsize=(7.15,6.4),layout='constrained')
    a,b,c,d=axes.ravel()
    for case in ('B','A0','P','UP'):
        h=data.history(case);t=h['time_s']/3600.
        a.plot(t,h['active_inventory']+h['passive_inventory'],color=COLORS[case],
               linestyle='--' if case == 'UP' else '-',label=case)
    a.axvline(5.,color='#777777',linestyle=':',linewidth=.8)
    a.set_title('(a) Retained parent solute',loc='left')
    finish_axes(a,ylabel=r'Adsorbed inventory (m$^2$)');a.legend(frameon=False,fontsize=8,ncols=3)
    c0=data.run('B')['summary']['parameters']['c_inlet']
    for case in ('B','P','UP'):
        h=data.history(case)
        plotted=np.where(h['c_at_005_mid']>0,h['c_at_005_mid']/c0,np.nan)
        b.plot(h['time_s']/3600.,plotted,color=COLORS[case],
               linestyle='--' if case == 'UP' else '-',label=case)
    b.axvline(5.,color='#777777',linestyle=':',linewidth=.8)
    b.set_yscale('log');b.set_title('(b) Dissolved response at (0.05, 0.4) m',loc='left',fontsize=8.5)
    finish_axes(b,ylabel=r'$c/c_0$');b.legend(frameon=False,fontsize=8,ncols=2)
    order=[('P',18000),('P',54000),('UP',18000),('UP',54000)]
    phases=('Dissolved','Active adsorbed','Passive adsorbed','Recorded loss','Upstream return','Downstream output')
    records=[]
    for case,t in order:
        row=data.at_time(case,t);den=row['cumulative_in']
        records.append([100*row[k]/den for k in ('dissolved_inventory','active_inventory',
            'passive_inventory','cumulative_degradation','inlet_gross_output','outlet_gross_output')])
    values=np.asarray(records);positive_base=np.zeros(4);negative_base=np.zeros(4)
    for j,phase in enumerate(phases):
        component=values[:,j];bottom=np.where(component>=0,positive_base,negative_base)
        c.bar(np.arange(4),component,bottom=bottom,color=FATE_COLORS[phase],width=.68,
              label=phase,edgecolor='white',linewidth=.4)
        positive_base+=np.where(component>=0,component,0.)
        negative_base+=np.where(component<0,component,0.)
    c.set_xticks(np.arange(4),['P\n5 h','P\n15 h','UP\n5 h','UP\n15 h'])
    c.set_ylim(min(0.,float(negative_base.min())*1.05),max(103.,float(positive_base.max())+3.))
    c.set_title('(c) Raw washout fate accounting',loc='left',pad=55)
    finish_axes(c,xlabel='',ylabel='Fraction of own gross input (%)')
    c.legend(frameon=False,fontsize=8,ncols=2,loc='lower left',bbox_to_anchor=(0,1.02))
    components=('aqueous_degraded','active_degraded','passive_degraded','gross_passive_desorption')
    component_labels=('Aqueous loss (signed)','Active degradation','Passive degradation','Passive desorption (transfer)')
    component_colors=('#4C93C3','#F3AF59','#55A18C','#727272')
    outputs=[]
    for j,(field,label,color) in enumerate(zip(components,component_labels,component_colors)):
        amounts=[data.quantity(case,field) for case in ('B','P','UP')]
        d.bar(np.arange(3)+(j-1.5)*.17,amounts,width=.16,label=label,color=color,
              hatch='//' if field=='gross_passive_desorption' else None)
        outputs.append(amounts)
    d.set_xticks(np.arange(3),['B','P','UP'])
    d.set_title('(d) Cumulative losses and transfer',loc='left',pad=66)
    finish_axes(d,xlabel='',ylabel=r'Amount (m$^2$)')
    d.legend(frameon=False,fontsize=8,loc='lower left',bbox_to_anchor=(0,1.02))
    save(fig,destination,22,plt)
    return {'washout_phase_fractions_percent':dict(zip([f'{case}/{t}' for case,t in order],values.tolist())),
            'phase_losses_and_gross_desorption':dict(zip(component_labels,outputs))}
