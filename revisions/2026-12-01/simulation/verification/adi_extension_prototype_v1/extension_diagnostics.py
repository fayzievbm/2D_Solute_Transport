"""Explicit raw-state and arithmetic diagnostics for the NEW ADI prototype.

This is a bounded one-step verification prototype, not an authorized PDE
producer. Negative aqueous values are never written back or clipped. Decimal
diagnostics read IEEE bits, avoiding DAZ/FTZ loss of stored subnormal artifacts.
"""
from decimal import Decimal,localcontext
from functools import lru_cache
import numpy as np
from numba import njit
from base.storage_transport import _finish as frozen_finish
from reaction_stable import negative_nonzero

RAW_LOWER_BOUND=-1e-12
ARTIFACT_CAP=Decimal('1e-11')
SIGNIFICANCE_FLOOR=Decimal(4096)*Decimal.from_float(np.finfo(np.float64).eps)
SIGN=0x8000000000000000
MAG=0x7fffffffffffffff
EXP=0x7ff0000000000000
FRAC=0x000fffffffffffff

@njit(cache=True)
def kinetic_argument(raw):
    # Mathematical c<0 implemented by bits under DAZ; -0 is preserved.
    return 0. if negative_nonzero(raw) else raw

@njit(cache=True)
def require_nonnegative_boundary(value):
    """Same serial bit-safe guard for prescribed and reconstructed matched BC."""
    if not np.isfinite(value) or negative_nonzero(value):
        raise ValueError('Negative or nonfinite prescribed/reconstructed boundary concentration')

@njit(cache=True)
def verify_domain(c,a,b,r,stage,start,delta,evaluation_time,info,capture):
    """Serial check OUTSIDE prange; caller has already checked all shapes."""
    code=0;ii=-1;jj=-1;phase=-1
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            values=(c[i,j],a[i,j],b[i,j])
            for p in range(3):
                value=values[p]
                bad=not np.isfinite(value)
                if p==0:bad=bad or value<RAW_LOWER_BOUND
                else:bad=bad or negative_nonzero(value) or value>r[2 if p==1 else 3]
                if bad and code==0:
                    code=1;ii=i;jj=j;phase=p
    if code:
        info[stage-1,0]=1.;info[stage-1,1]=stage;info[stage-1,2]=start
        info[stage-1,3]=delta;info[stage-1,4]=ii;info[stage-1,5]=jj;info[stage-1,6]=phase
        info[stage-1,7]=c[ii,jj] if phase==0 else a[ii,jj] if phase==1 else b[ii,jj]
        info[stage-1,11]=evaluation_time
        capture[0,:,:]=c;capture[1,:,:]=a;capture[2,:,:]=b
        raise ValueError('ADI prototype raw lower bound/finite/exact retained-stock domain rejection')

@njit(cache=True)
def require_status_and_completion(status_rows,flags,slot,c,a,b,stage,start,delta,info,capture,completion):
    row=completion[slot];row[:]=np.nan;row[0]=len(flags)
    badstatus=0;badrow=-1;completed=0
    for k in range(len(flags)):
        row[k+1]=flags[k]
        if flags[k]==1:completed+=1
        if status_rows[k,0]!=0 and badstatus==0:badstatus=int(status_rows[k,0]);badrow=k
    if badstatus or completed!=len(flags):
        info[stage-1,0]=2. if badstatus else 3.;info[stage-1,1]=stage;info[stage-1,2]=start
        info[stage-1,3]=delta;info[stage-1,8]=badstatus;info[stage-1,9]=completed;info[stage-1,10]=len(flags)
        info[stage-1,11]=start+stage*delta
        if badrow>=0:
            info[stage-1,4]=status_rows[badrow,1];info[stage-1,5]=status_rows[badrow,2]
        capture[0,:,:]=c;capture[1,:,:]=a;capture[2,:,:]=b
        if badstatus:raise ValueError('ADI prototype explicit scalar callback failure status; partial stage rejected')
        raise ValueError('ADI prototype incomplete parallel work; partial stage rejected before response/metrics')

@njit(cache=True)
def require_affine_completion(flags,slot,c,a,b,stage,start,delta,info,capture,completion):
    # Affine application has no callback, but its complete work is still checked.
    statuses=np.zeros((len(flags),3))
    require_status_and_completion(statuses,flags,slot,c,a,b,stage,start,delta,info,capture,completion)

@njit(cache=True)
def finish_checked(m,rows,old_inventory,boundary_c,wx,Dx,hx,vx,vy,f,
        inlet,outlet,theta,delta,input_time,actual_c,a,b,r,stage,start,info,capture):
    verify_domain(actual_c,a,b,r,stage,start,delta,start+stage*delta,info,capture)
    frozen_finish(m,rows,old_inventory,boundary_c,wx,Dx,hx,vx,vy,f,
        inlet,outlet,theta,delta,input_time)

def bits(value):return int(np.asarray(value,dtype=np.float64).view(np.uint64))

@lru_cache(maxsize=32768)
def decimal_bits(u):
    """Exact finite binary64 conversion using integers, not FP arithmetic."""
    exponent=(u>>52)&0x7ff;fraction=u&FRAC
    if exponent==0x7ff:raise ValueError('Nonfinite value cannot enter an exact diagnostic')
    if exponent==0:mantissa=fraction;power=-1074
    else:mantissa=(1<<52)+fraction;power=exponent-1075
    with localcontext() as ctx:
        ctx.prec=10000
        result=Decimal(mantissa)*(Decimal(2)**power)
        return -result if u&SIGN else result

def dec(value):return decimal_bits(bits(value))
def display_ratio(value):return '0' if value==0 else format(value,'.39E')

def raw_report(raw,B,vx,vy):
    u=np.asarray(raw).view(np.uint64);mag=u&np.uint64(MAG)
    finite=(mag&np.uint64(EXP))!=np.uint64(EXP)
    if not finite.all():raise ValueError('Nonfinite raw state in diagnostics')
    negative=((u&np.uint64(SIGN))!=0)&(mag!=0)
    normal=negative&((mag&np.uint64(EXP))!=0)
    subnormal=negative&~normal
    negzero=(u==np.uint64(SIGN))
    order=np.where((u&np.uint64(SIGN))!=0,~u,u^np.uint64(SIGN))
    minimum_bits=int(u.flat[int(np.argmin(order))]);maximum_bits=int(u.flat[int(np.argmax(order))])
    with localcontext() as ctx:
        ctx.prec=10000
        negative_c=Decimal(0);negative_inventory=Decimal(0)
        for i,j in np.argwhere(negative):
            weight=dec(vx[i])*dec(vy[j]);cminus=decimal_bits(int(mag[i,j]))
            negative_c+=weight*cminus
            negative_inventory+=weight*dec(B[i,j])*cminus
    return {'minimum_bits_hex':f'{minimum_bits:016x}','maximum_bits_hex':f'{maximum_bits:016x}',
        'minimum_decimal':str(decimal_bits(minimum_bits)),'maximum_decimal':str(decimal_bits(maximum_bits)),
        'negative_count':int(negative.sum()),'normal_negative_count':int(normal.sum()),
        'subnormal_negative_count':int(subnormal.sum()),'negative_zero_count':int(negzero.sum()),
        'negative_c_integral_decimal':str(negative_c),'negative_mobile_inventory_decimal':str(negative_inventory),
        'accumulation':'Exact IEEE-bit-to-Decimal finite products/sums; no subnormal flushing',
        'raw_state_changed':False}

def decimal_sum_weighted(field,vx,vy,absolute=False):
    with localcontext() as ctx:
        ctx.prec=10000;total=Decimal(0);maximum=Decimal(0)
        for i in range(field.shape[0]):
            for j in range(field.shape[1]):
                value=dec(field[i,j]);maximum=max(maximum,abs(value))
                total+=dec(vx[i])*dec(vy[j])*(abs(value) if absolute else value)
        return total,maximum

def artifact_report(c0,cX,c1,B0,Bh,B1,vx,vy,delta,r,er,metrics,initial_inventory,gross_positive_input):
    """One-step independent artifact reference; no trajectory/campaign claim."""
    reports=[raw_report(c,B,vx,vy) for c,B in ((c0,B0),(cX,Bh),(c1,B1))]
    with localcontext() as ctx:
        ctx.prec=10000
        d=dec(delta);elapsed=2*d;scale=dec(initial_inventory)+dec(gross_positive_input)
        if scale<0:raise ValueError('Physical artifact mass scale S is negative')
        inv=[Decimal(q['negative_mobile_inventory_decimal']) for q in reports]
        cm=[Decimal(q['negative_c_integral_decimal']) for q in reports]
        exposure=d*(cm[0]+cm[1]);bexposure=d*(inv[0]+inv[1])
        coefficient=max(dec(r[6]),dec(r[7]))+dec(r[9])
        driving=coefficient*exposure;negative_Gc=d*dec(r[10])*(inv[1]+inv[2])
        measures={'max_negative_mobile_inventory':max(inv),'direct_kinetic_input_perturbation':driving,
            'negative_aqueous_degradation':negative_Gc,
            'Bweighted_input_mean_exposure':bexposure/elapsed}
        normalized={};gates={}
        for name,value in measures.items():
            if scale==0:
                normalized[name]='0' if value==0 else 'undefined_nonzero_artifact_at_zero_S'
                gates[name]=value==0
            else:
                normalized[name]=display_ratio(value/scale);gates[name]=value<=ARTIFACT_CAP*scale
        er_signed=[];er_absolute=[];er_maximum=[];gc_positive=[]
        for stage,c,B in ((0,cX,Bh),(1,c1,B1)):
            e,mx=decimal_sum_weighted(er[stage],vx,vy);ae,_=decimal_sum_weighted(er[stage],vx,vy,True)
            er_signed.append(str(e));er_absolute.append(str(ae));er_maximum.append(str(mx))
            pos=Decimal(0)
            for i in range(c.shape[0]):
                for j in range(c.shape[1]):
                    cu=bits(c[i,j]);mag=cu&MAG
                    if not(cu&SIGN) and mag:
                        pos+=dec(vx[i])*dec(vy[j])*dec(B[i,j])*decimal_bits(cu)*d*dec(r[10])
            gc_positive.append(pos)
        gc_signed=sum(gc_positive)-negative_Gc
        signed_returned=dec(metrics[0,10])+dec(metrics[1,10])
        result={'raw_states':dict(zip(('input_c0','intermediate_cX','output_c1'),reports)),
            'mass_scale_S_decimal':str(scale),'elapsed_s_decimal':str(elapsed),
            'unweighted_input_exposure_decimal':str(exposure),'Bweighted_input_exposure_decimal':str(bexposure),
            'direct_kinetic_input_perturbation_decimal':str(driving),
            'negative_aqueous_degradation_decimal':str(negative_Gc),
            'positive_aqueous_degradation_decimal':str(sum(gc_positive)),
            'signed_aqueous_degradation_decimal':str(gc_signed),
            'signed_Gc_metric_reconstruction_discrepancy_decimal':str(signed_returned-gc_signed),
            'grouped_e_r_signed_weighted_by_stage_decimal':er_signed,
            'grouped_e_r_absolute_weighted_by_stage_decimal':er_absolute,
            'grouped_e_r_maximum_cell_by_stage_decimal':er_maximum,
            'normalized_artifacts_decimal':normalized,'artifact_gates':gates,
            'artifact_cap_decimal':str(ARTIFACT_CAP),'significance_floor_decimal':str(SIGNIFICANCE_FLOOR),
            'normalized_reporting_significant_digits':40,'gates_use_unrounded_cross_products':True,
            'direct_driving_diagnostic_is_whole_solution_bound':False,
            'exact_raw_aqueous_positivity_claimed':False,'raw_state_clipped':False}
    return result

def full_step_hydraulic_report(B0,B1,wx,wy0,wy1,vx,vy,delta):
    """ADI actual full-step hXmid+delta(Ystart+Yend), independently in NumPy."""
    h=2*delta;volume=vx[:,None]*vy[None,:]
    divx=(wx[1:]-wx[:-1])/vx[:,None]
    divy0=(wy0[:,1:]-wy0[:,:-1])/vy[None,:]
    divy1=(wy1[:,1:]-wy1[:,:-1])/vy[None,:]
    rate=(B1-B0)/h+divx+.5*(divy0+divy1)
    change=float(np.sum(volume*(B1-B0)))
    boundary=h*float(np.dot(vy,wx[0]-wx[-1]))
    boundary+=delta*float(np.dot(vx,wy0[:,0]-wy0[:,-1]+wy1[:,0]-wy1[:,-1]))
    return {'clock':'hX_mid+delta*(Y_start+Y_end)','max_rate':float(np.max(np.abs(rate))),
        'L1_amount':h*float(np.sum(volume*np.abs(rate))),'signed_amount':h*float(np.sum(volume*rate)),
        'content_change':change,'actual_boundary_water_input':boundary,
        'content_change_minus_boundary_input':change-boundary,
        'defect_is_physical_source':False}


def boundary_negative_artifact(cX,wx,Dx,hx,vy,f,theta,delta,inlet,outlet,mass_scale):
    """Actual hX negative-interior ghost influx; cplus flux is diagnostic only."""
    rawbits=cX.view(np.uint64)
    with localcontext() as ctx:
        ctx.prec=10000;h=2*dec(delta)
        raw_in=Decimal(0);raw_out=Decimal(0);plus_in=Decimal(0);plus_out=Decimal(0)
        neg_first=0;neg_last=0;maximum_magnitude=0
        for j in range(cX.shape[1]):
            dispersion=theta*Dx[0,j]/hx[0]*f[j]
            ai=max(wx[0,j],0.)+dispersion;bi=min(wx[0,j],0.)-dispersion
            dispersion_out=theta*Dx[-1,j]/hx[-1]
            ao=max(wx[-1,j],0.)+dispersion_out;bo=min(wx[-1,j],0.)-dispersion_out
            left_bits=int(rawbits[0,j]);right_bits=int(rawbits[-1,j])
            ln=bool(left_bits&SIGN and left_bits&MAG);rn=bool(right_bits&SIGN and right_bits&MAG)
            if ln:neg_first+=1;maximum_magnitude=max(maximum_magnitude,left_bits&MAG)
            if rn:neg_last+=1;maximum_magnitude=max(maximum_magnitude,right_bits&MAG)
            left=decimal_bits(left_bits);right=decimal_bits(right_bits)
            leftplus=Decimal(0) if ln else left;rightplus=Decimal(0) if rn else right
            weight=h*dec(vy[j])
            raw_in+=weight*(dec(ai)*dec(inlet)+dec(bi)*left)
            plus_in+=weight*(dec(ai)*dec(inlet)+dec(bi)*leftplus)
            raw_out+=weight*(dec(ao)*right+dec(bo)*dec(outlet))
            plus_out+=weight*(dec(ao)*rightplus+dec(bo)*dec(outlet))
        inlet_ghost=raw_in-plus_in;outlet_ghost=plus_out-raw_out;ghost=inlet_ghost+outlet_ghost
        if ghost<0:raise AssertionError('Nonnegative boundary artifact identity failed')
        scale=Decimal(mass_scale)
        normalized='0' if scale==0 and ghost==0 else 'undefined_nonzero_artifact_at_zero_S' if scale==0 else display_ratio(ghost/scale)
        gate=ghost==0 if scale==0 else ghost<=ARTIFACT_CAP*scale
        return {'negative_first_boundary_count':neg_first,'negative_last_boundary_count':neg_last,
            'maximum_negative_amplitude_bits_hex':f'{maximum_magnitude:016x}',
            'maximum_negative_amplitude_decimal':str(decimal_bits(maximum_magnitude)),
            'ghost_inlet_input_decimal':str(inlet_ghost),'ghost_outlet_input_decimal':str(outlet_ghost),
            'ghost_total_input_decimal':str(ghost),'raw_signed_inlet_amount_decimal':str(raw_in),
            'raw_signed_outlet_amount_decimal':str(raw_out),'diagnostic_cplus_signed_inlet_amount_decimal':str(plus_in),
            'diagnostic_cplus_signed_outlet_amount_decimal':str(plus_out),
            'normalized_ghost_input_decimal':normalized,'artifact_gate':gate,
            'cplus_flux_applied':False,'raw_flux_or_I_changed':False,
            'interpretation':'Numerical raw-negative-interior artifact; never physical new source loading',
            'accumulation':'Unflushed IEEE-bit Decimal linear functional on actual float coefficients'}


def mass_reconciliation_report(raw_physical_residual,artifacts):
    with localcontext() as ctx:
        ctx.prec=10000
        R=dec(raw_physical_residual)
        E=sum(Decimal(v) for v in artifacts['grouped_e_r_signed_weighted_by_stage_decimal'])
        absolute=sum(Decimal(v) for v in artifacts['grouped_e_r_absolute_weighted_by_stage_decimal'])
        return {'raw_physical_R_decimal':str(R),'grouped_e_r_signed_total_decimal':str(E),
            'grouped_e_r_absolute_total_decimal':str(absolute),'R_minus_signed_E_decimal':str(R-E),
            'E_is_physical_source_or_loss':False,'E_subtracted_to_pass_physical_mass_gate':False}
