"""Independent physical-grid comparison helpers for Step 3 saved fields."""
import numpy as np

PHASES=('c','ca','cp')
TIMES=(1800,3600,7200,18000,18360,21600,36000,54000)


def scalar_boundary(snapshot,t,phase):
    candidates={'c':(f'{t}_cb',f'{t}_inlet_c'),
                'ca':(f'{t}_a_boundary',f'{t}_ca_boundary'),
                'cp':(f'{t}_cp_boundary',f'{t}_b_boundary')}[phase]
    for key in candidates:
        if key in snapshot:
            value=np.asarray(snapshot[key])
            if value.size!=1:raise ValueError('Uniform algebraic boundary must be scalar: '+key)
            result=float(value.ravel()[0])
            if not np.isfinite(result):raise ValueError('Nonfinite boundary value')
            return result
    raise KeyError('Missing actual saved boundary for '+phase+': '+str(candidates))


def full_field(interior,f,inlet):
    result=np.zeros((interior.shape[0]+2,interior.shape[1]+2))
    result[1:-1,1:-1]=interior
    result[0,1:-1]=(1-f)*interior[0]+f*inlet
    result[:,0]=result[:,1];result[:,-1]=result[:,-2]
    return result


def interpolate(field,x,y,xx,yy):
    """Bilinear interpolation strictly inside the full algebraic support."""
    xx,yy=np.asarray(xx),np.asarray(yy)
    if min(xx)<x[0] or max(xx)>x[-1] or min(yy)<y[0] or max(yy)>y[-1]:
        raise ValueError('Requested nodes lie outside the supplied full field')
    ix=np.searchsorted(x,xx,side='right')-1
    iy=np.searchsorted(y,yy,side='right')-1
    ix=np.minimum(ix,len(x)-2);iy=np.minimum(iy,len(y)-2)
    tx=(xx-x[ix])/(x[ix+1]-x[ix])
    ty=(yy-y[iy])/(y[iy+1]-y[iy])
    a=field[ix[:,None],iy[None,:]]
    b=field[(ix+1)[:,None],iy[None,:]]
    c=field[ix[:,None],(iy+1)[None,:]]
    d=field[(ix+1)[:,None],(iy+1)[None,:]]
    return ((1-tx[:,None])*(1-ty[None,:])*a
            +tx[:,None]*(1-ty[None,:])*b
            +(1-tx[:,None])*ty[None,:]*c+tx[:,None]*ty[None,:]*d)


def observation_grid(snapshot,end=4.):
    x,y=snapshot['x'],snapshot['y']
    index=np.flatnonzero(x[1:-1]<=end+1e-12)
    widths=snapshot['volume_x'][index].copy()
    for k,i in enumerate(index):
        lo=(x[i]+x[i+1])/2
        hi=min(end,(x[i+1]+x[i+2])/2)
        widths[k]=hi-lo
    if np.min(widths)<=0:raise ValueError('Nonpositive clipped observation volume')
    return index,x[1:-1][index],y[1:-1],widths[:,None]*snapshot['volume_y'][None,:]


def field_metrics(coarse,fine,coarse_x,coarse_y,fine_x,fine_y,weight):
    difference=coarse-fine
    denominator=float(np.sum(weight*fine**2))
    absolute_L2=float(np.sqrt(np.sum(weight*difference**2)))
    peak=float(np.max(abs(fine)))
    inlet=fine_x<=.2+1e-12
    inlet_denominator=float(np.sum(weight[inlet]*fine[inlet]**2))
    common_x=(fine_x>=coarse_x[1])&(fine_x<=coarse_x[-2])
    common_y=(fine_y>=coarse_y[1])&(fine_y<=coarse_y[-2])
    common=np.ix_(common_x,common_y)
    common_denominator=float(np.sum(weight[common]*fine[common]**2))
    return {'relative_L2':absolute_L2/max(np.sqrt(denominator),1e-300),
            'absolute_weighted_L2':absolute_L2,
            'fine_field_peak':peak,
            'max_absolute_difference':float(np.max(abs(difference))),
            'max_difference_over_fine_peak':float(np.max(abs(difference)))/max(peak,1e-300),
            'relative_inlet_L2':float(np.sqrt(np.sum(weight[inlet]*difference[inlet]**2)/max(inlet_denominator,1e-300))),
            'common_interior_relative_L2':float(np.sqrt(np.sum(weight[common]*difference[common]**2)/max(common_denominator,1e-300))),
            'fine_norm_is_tiny':bool(denominator<1e-290)}


def compare_snapshots(coarse,fine,times=TIMES):
    chosen,xx,yy,weight=observation_grid(fine)
    rows={};points={}
    for t in times:
        for phase in PHASES:
            ac=full_field(coarse[f'{t}_{phase}'],coarse['inlet_fraction'],scalar_boundary(coarse,t,phase))
            av=interpolate(ac,coarse['x'],coarse['y'],xx,yy)
            bv=fine[f'{t}_{phase}'][chosen]
            row=field_metrics(av,bv,coarse['x'],coarse['y'],xx,yy,weight)
            bf=full_field(fine[f'{t}_{phase}'],fine['inlet_fraction'],scalar_boundary(fine,t,phase))
            for xpoint in (.05,.2,1.,2.,4.):
                a=float(interpolate(ac,coarse['x'],coarse['y'],[xpoint],[.4])[0,0])
                b=float(interpolate(bf,fine['x'],fine['y'],[xpoint],[.4])[0,0])
                points[f'{phase}/{t}/{xpoint}']={'coarse':a,'fine':b,
                    'difference_over_fine_peak':abs(b-a)/max(row['fine_field_peak'],1e-300)}
            rows[f'{phase}/{t}']=row
    return {'fields':rows,'points':points,
            'maximum_relative_L2':max(row['relative_L2'] for row in rows.values()),
            'maximum_relative_inlet_L2':max(row['relative_inlet_L2'] for row in rows.values()),
            'maximum_point_difference_over_peak':max(row['difference_over_fine_peak'] for row in points.values()),
            'scope':'actual saved source/boundary reservoirs; no extrapolation or endpoint clamping of interior-only arrays'}


def compare_histories(coarse,fine):
    """Recorded scalar/physical-point histories, normalized by finer peak."""
    rows={}
    fields=['inventory','cumulative_in','cumulative_out','cumulative_degradation',
            'inlet_advective','inlet_dispersive','active_degraded','passive_degraded',
            'aqueous_degraded','water_in','water_out',
            'c_at_005_mid','ca_at_005_mid','cp_at_005_mid',
            'c_at_05_mid','c_at_1_mid','c_at_2_mid']
    input_scale=max(float(fine['cumulative_in'][-1]),1e-300)
    concentration_scale=max(float(np.max(abs(fine['c_at_005_mid']))),1e-300)
    for field in fields:
        if field not in coarse.dtype.names or field not in fine.dtype.names:continue
        av=np.interp(fine['time_s'],coarse['time_s'],coarse[field])
        bv=fine[field]
        peak=float(np.max(abs(bv)))
        absolute=float(np.max(abs(av-bv)))
        rows[field]={'difference_over_fine_peak':absolute/max(peak,1e-300),
                     'max_absolute_difference':absolute,'fine_peak':peak,
                     'difference_over_final_positive_input':absolute/input_scale,
                     'additional_point_difference_over_005_history_peak':absolute/concentration_scale if field.startswith('c_at_') else None,
                     'tiny_history':bool(peak<1e-290)}
    return rows


def paired_response_refinement(coarse_reference,coarse_changed,fine_reference,fine_changed,times=TIMES):
    chosen,xx,yy,weight=observation_grid(fine_reference)
    rows={}
    for t in times:
        for phase in PHASES:
            ac=coarse_changed[f'{t}_{phase}']-coarse_reference[f'{t}_{phase}']
            bc=fine_changed[f'{t}_{phase}']-fine_reference[f'{t}_{phase}']
            inlet=scalar_boundary(coarse_changed,t,phase)-scalar_boundary(coarse_reference,t,phase)
            af=full_field(ac,coarse_reference['inlet_fraction'],inlet)
            av=interpolate(af,coarse_reference['x'],coarse_reference['y'],xx,yy)
            bv=bc[chosen]
            reference=fine_reference[f'{t}_{phase}'][chosen]
            nchange=float(np.sqrt(np.sum(weight*(av-bv)**2)))
            neffect=float(np.sqrt(np.sum(weight*bv**2)))
            nreference=float(np.sqrt(np.sum(weight*reference**2)))
            rows[f'{phase}/{t}']={
                'fine_response_norm_over_reference_norm':neffect/max(nreference,1e-300),
                'response_refinement_over_reference_norm':nchange/max(nreference,1e-300),
                'response_relative_refinement_change':nchange/neffect if neffect>1e-290 else None}
    return rows
