"""Native support scans and exact few-scalar conservative artifact bounds.

Contracts335914d6/ca552eff. No native cminus*weight is used for a certified
artifact. All Fraction/Decimal work is on reduction scalars, never all cells.
"""
from dataclasses import dataclass
from decimal import Decimal,localcontext,ROUND_CEILING,ROUND_FLOOR
from fractions import Fraction
from functools import lru_cache
import struct
import numpy as np
from numba import njit
from .reaction_stable import _opaque_float_bits
from .base.storage_transport import _xcoef

SIGN=0x8000000000000000;MAG=0x7fffffffffffffff;EXP=0x7ff0000000000000;FRAC=0x000fffffffffffff
EPSILON=Fraction(1,1<<52);CAP=Fraction(1,10**11);FLOOR=4096*EPSILON

class FastBoundAssumption(ValueError):
    def __init__(self,message,evidence=None):super().__init__(message);self.evidence=evidence or {}

def bits(value):return int.from_bytes(struct.pack('>d',float(value)),'big')

@lru_cache(maxsize=65536)
def fraction_bits(u):
    exponent=(u>>52)&0x7ff;mantissa=u&FRAC
    if exponent==0x7ff:raise FastBoundAssumption('Nonfinite scalar cannot enter an exact bound')
    power=-1074 if exponent==0 else exponent-1075
    if exponent:mantissa|=1<<52
    if u&SIGN:mantissa=-mantissa
    return Fraction(mantissa<<power,1) if power>=0 else Fraction(mantissa,1<<(-power))

def exact(value):return fraction_bits(bits(value))

def outward(value,upper):
    if value==0:return '0'
    with localcontext() as ctx:
        ctx.prec=50;ctx.rounding=ROUND_CEILING if upper else ROUND_FLOOR
        return str(Decimal(value.numerator)/Decimal(value.denominator))

@dataclass(frozen=True)
class Interval:
    lower:Fraction
    upper:Fraction
    def __post_init__(self):
        if self.lower>self.upper:raise ValueError('Reversed certified interval')
    def __add__(self,other):return Interval(self.lower+other.lower,self.upper+other.upper)
    def scale(self,value):
        if value<0:raise ValueError('A nonnegative scaling factor is required')
        return Interval(self.lower*value,self.upper*value)
    def record(self,exact_fractions=False):
        result={'lower_decimal':outward(self.lower,False),'upper_decimal':outward(self.upper,True),
            'serialization':'50-digit directed FLOOR lower/CEILING upper'}
        if exact_fractions:result['exact_fraction']={'lower':[str(self.lower.numerator),str(self.lower.denominator)],
            'upper':[str(self.upper.numerator),str(self.upper.denominator)]}
        return result

ZERO=Interval(Fraction(0),Fraction(0))

def maximum(intervals):return Interval(max(v.lower for v in intervals),max(v.upper for v in intervals))

def sum_bound(native,ncells,empty=False):
    """Source graph: <=N selected additions and <=2 product nodes per path.

    m=4*N+16 exceeds N+2, including initial/final serial reduction nodes.
    No parallel merge or amplitude/rate product occurs in this native sum.
    """
    if empty:
        if bits(native)&MAG:raise FastBoundAssumption('Nonzero reduction on an empty support')
        return ZERO
    m=4*int(ncells)+16;q=m*EPSILON
    if q>=Fraction(1,2):raise FastBoundAssumption('Operation-count gamma denominator is invalid')
    s=exact(native)
    if s<=0:raise FastBoundAssumption('Nonpositive nonempty support reduction')
    return Interval(s*(1-q),s*(1-q)/(1-2*q))

@njit(cache=True)
def _normal_factor(value):
    u=_opaque_float_bits(value);e=(u>>np.uint64(52))&np.uint64(2047)
    return (u&np.uint64(SIGN))==0 and e>=1 and e<=2046

@njit(cache=True)
def _margin_weight(value):
    u=_opaque_float_bits(value);e=(u>>np.uint64(52))&np.uint64(2047)
    return (u&np.uint64(SIGN))==0 and e>=2 and e<=2045

@njit(cache=True)
def _support_scan(field,B,vx,vy,selection_mask,with_B):
    """Serial reduction; no exception or incomplete parallel region."""
    meta=np.zeros(12,np.uint64);count=np.zeros((2,3),np.int64)
    amplitude=np.zeros((2,2),np.uint64);sums=np.zeros((2,2))
    amplitude[:,0]=np.uint64(0x7fefffffffffffff)
    minimum_key=np.uint64(0xffffffffffffffff);maximum_key=np.uint64(0)
    nx,ny=field.shape;meta[7]=nx*ny
    for i in range(nx):
        for j in range(ny):
            u=_opaque_float_bits(field[i,j]);mag=u&np.uint64(MAG)
            exponent=(mag>>np.uint64(52))&np.uint64(2047)
            sign=1 if (u&np.uint64(SIGN))!=0 else 0
            key=~u if sign else u^np.uint64(SIGN)
            if key<minimum_key:minimum_key=key;meta[5]=u
            if key>maximum_key:maximum_key=key;meta[6]=u
            if exponent==2047:
                meta[8]=1;meta[9]=i+1;meta[10]=j+1
                return meta,count,amplitude,sums
            if mag==0:
                if sign:meta[3]+=1
                continue
            if sign:
                meta[0]+=1
                if exponent:meta[1]+=1
                else:meta[2]+=1
            else:meta[4]+=1
            selected=(sign==1 and (selection_mask&1)!=0) or (sign==0 and (selection_mask&2)!=0)
            if not selected:continue
            count[sign,0]+=1
            count[sign,1 if exponent else 2]+=1
            amplitude[sign,0]=min(amplitude[sign,0],mag)
            amplitude[sign,1]=max(amplitude[sign,1],mag)
            if not _normal_factor(vx[i]):meta[8]=2
            elif not _normal_factor(vy[j]):meta[8]=3
            elif with_B and not _normal_factor(B[i,j]):meta[8]=4
            if meta[8]:
                meta[9]=i+1;meta[10]=j+1
                return meta,count,amplitude,sums
            area=vx[i]*vy[j]
            if not _margin_weight(area):
                meta[8]=5;meta[9]=i+1;meta[10]=j+1
                return meta,count,amplitude,sums
            anew=sums[sign,0]+area
            if not _margin_weight(anew):
                meta[8]=7;meta[9]=i+1;meta[10]=j+1
                return meta,count,amplitude,sums
            sums[sign,0]=anew
            if with_B:
                barea=area*B[i,j]
                if not _margin_weight(barea):
                    meta[8]=6;meta[9]=i+1;meta[10]=j+1
                    return meta,count,amplitude,sums
                bnew=sums[sign,1]+barea
                if not _margin_weight(bnew):
                    meta[8]=8;meta[9]=i+1;meta[10]=j+1
                    return meta,count,amplitude,sums
                sums[sign,1]=bnew
    for sign in range(2):
        if count[sign,0]==0:amplitude[sign,0]=0
    return meta,count,amplitude,sums

def _validate_scan_arrays(field,B,vx,vy):
    if not isinstance(field,np.ndarray) or field.ndim!=2:raise FastBoundAssumption('A two-dimensional field is required')
    nx,ny=field.shape
    if nx<1 or ny<1:raise FastBoundAssumption('Empty grids are not supported')
    for value,shape in ((field,(nx,ny)),(B,(nx,ny)),(vx,(nx,)),(vy,(ny,))):
        if not isinstance(value,np.ndarray) or value.shape!=shape or value.dtype!=np.float64 or not value.flags.c_contiguous:
            raise FastBoundAssumption('Invalid scan dtype/shape/contiguity')

def support(field,B,vx,vy,selection_mask=1,with_B=True):
    _validate_scan_arrays(field,B,vx,vy)
    meta,count,amplitude,sums=_support_scan(field,B,vx,vy,selection_mask,with_B)
    if meta[8]:raise FastBoundAssumption('Positive-weight/finite-field assumption rejected',
        {'reason_code':int(meta[8]),'i':int(meta[9])-1,'j':int(meta[10])-1,'counts_are_partial':True})
    n=int(meta[7]);rows=[]
    for sign in range(2):
        size=int(count[sign,0]);area=sum_bound(sums[sign,0],n,size==0)
        barea=sum_bound(sums[sign,1],n,size==0) if with_B else None
        low=fraction_bits(int(amplitude[sign,0]));high=fraction_bits(int(amplitude[sign,1]))
        cmeasure=Interval(low*area.lower,high*area.upper)
        inventory=Interval(low*barea.lower,high*barea.upper) if with_B else None
        rows.append({'count':size,'normal_count':int(count[sign,1]),'subnormal_count':int(count[sign,2]),
            'min_amplitude_bits':int(amplitude[sign,0]),'max_amplitude_bits':int(amplitude[sign,1]),
            'native_area':float(sums[sign,0]),'native_Barea':float(sums[sign,1]) if with_B else None,
            'area':area,'Barea':barea,'unweighted_measure':cmeasure,'inventory':inventory})
    return {'raw_negative_count':int(meta[0]),'raw_negative_normal_count':int(meta[1]),
        'raw_negative_subnormal_count':int(meta[2]),'raw_negative_zero_count':int(meta[3]),
        'raw_positive_nonzero_count':int(meta[4]),'raw_min_bits':int(meta[5]),'raw_max_bits':int(meta[6]),
        'Ncells':n,'operation_path_m':4*n+16,'positive':rows[0],'negative':rows[1]}

@njit(cache=True)
def _native_E_estimate(field,vx,vy):
    values=np.zeros(4);flags=np.zeros(4,np.int64)
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            u=_opaque_float_bits(field[i,j]);mag=u&np.uint64(MAG)
            if mag==0:continue
            term=(vx[i]*vy[j])*field[i,j];tu=_opaque_float_bits(term);tm=tu&np.uint64(MAG)
            te=(tm>>np.uint64(52))&np.uint64(2047)
            if te==2047:flags[2]=1;return values,flags
            if tm==0:flags[0]+=1
            elif te==0:flags[1]+=1
            sign=1 if (u&np.uint64(SIGN)) else 0
            values[sign]+= -term if sign else term
            vu=_opaque_float_bits(values[sign]);ve=(vu>>np.uint64(52))&np.uint64(2047)
            if ve==2047:flags[2]=2;return values,flags
    values[2]=values[0]-values[1];values[3]=values[0]+values[1]
    if ((_opaque_float_bits(values[3])>>np.uint64(52))&np.uint64(2047))==2047:flags[2]=3
    if (_opaque_float_bits(values[2])&np.uint64(MAG))==0 and _opaque_float_bits(values[0])!=_opaque_float_bits(values[1]):flags[3]=1
    return values,flags

def reaction_defect(field,vx,vy):
    result=support(field,field,vx,vy,3,False)
    positive=result['positive']['unweighted_measure'];negative=result['negative']['unweighted_measure']
    estimate,flags=_native_E_estimate(field,vx,vy)
    if flags[2]:raise FastBoundAssumption('Nonfinite native signed-E estimate',{'reason_code':int(flags[2])})
    return {'support':result,'signed_interval':Interval(positive.lower-negative.upper,positive.upper-negative.lower),
        'absolute_interval':Interval(positive.lower+negative.lower,positive.upper+negative.upper),
        'native_signed_estimate':float(estimate[2]),'native_absolute_estimate':float(estimate[3]),
        'weighted_product_zero_lost_count':int(flags[0]),'weighted_product_subnormal_count':int(flags[1]),
        'signed_cancellation_zero_lost':bool(flags[3]),'native_values_are_estimates':True,
        'max_cell_amplitude_bits':max(result['positive']['max_amplitude_bits'],result['negative']['max_amplitude_bits'])}

@njit(cache=True)
def _native_Gc_estimate(c,B,vx,vy,delta,lc):
    sums=np.zeros(2);flags=np.zeros(3,np.int64)
    coefficient_nonzero=(_opaque_float_bits(lc)&np.uint64(MAG))!=0
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            u=_opaque_float_bits(c[i,j]);mag=u&np.uint64(MAG)
            if mag==0:continue
            term=(vx[i]*vy[j])*delta*B[i,j]*lc*c[i,j]
            tu=_opaque_float_bits(term);tm=tu&np.uint64(MAG);te=(tm>>np.uint64(52))&np.uint64(2047)
            if te==2047:flags[2]=1;return sums,flags
            if coefficient_nonzero:
                if tm==0:flags[0]+=1
                elif te==0:flags[1]+=1
            sign=1 if (u&np.uint64(SIGN)) else 0
            sums[sign]+= -term if sign else term
            if ((_opaque_float_bits(sums[sign])>>np.uint64(52))&np.uint64(2047))==2047:flags[2]=2;return sums,flags
    return sums,flags

@njit(cache=True)
def _boundary_scan(c,wx,Dx,hx,vy,f,theta):
    count=np.zeros((2,4),np.int64);amp=np.zeros((2,2),np.uint64);sums=np.zeros(2)
    failure=np.zeros(3,np.int64);amp[:,0]=np.uint64(0x7fefffffffffffff)
    nx,ny=c.shape
    for side in range(2):
        i=0 if side==0 else nx-1
        for j in range(ny):
            u=_opaque_float_bits(c[i,j]);mag=u&np.uint64(MAG)
            if (u&np.uint64(SIGN))==0 or mag==0:continue
            count[side,0]+=1
            al,bl=_xcoef(0 if side==0 else nx,j,wx,Dx,hx,f,theta)
            coefficient=-bl if side==0 else al
            cu=_opaque_float_bits(coefficient);cm=cu&np.uint64(MAG)
            ce=(cm>>np.uint64(52))&np.uint64(2047)
            if (cu&np.uint64(SIGN))!=0 and cm!=0 or ce==2047:
                failure[0]=1;failure[1]=side;failure[2]=j;return count,amp,sums,failure
            if cm==0:continue
            if not _normal_factor(coefficient) or not _normal_factor(vy[j]):
                failure[0]=2;failure[1]=side;failure[2]=j;return count,amp,sums,failure
            w=vy[j]*coefficient
            if not _margin_weight(w):failure[0]=3;failure[1]=side;failure[2]=j;return count,amp,sums,failure
            updated=sums[side]+w
            if not _margin_weight(updated):failure[0]=4;failure[1]=side;failure[2]=j;return count,amp,sums,failure
            sums[side]=updated;count[side,1]+=1
            e=(mag>>np.uint64(52))&np.uint64(2047)
            count[side,2 if e else 3]+=1
            amp[side,0]=min(amp[side,0],mag);amp[side,1]=max(amp[side,1],mag)
    for side in range(2):
        if count[side,1]==0:amp[side,0]=0
    return count,amp,sums,failure

def boundary_ghost(c,wx,Dx,hx,vy,f,theta,delta):
    count,amp,sums,failure=_boundary_scan(c,wx,Dx,hx,vy,f,theta)
    if failure[0]:raise FastBoundAssumption('Boundary actual-coefficient positive-weight assumption failed',
        {'reason_code':int(failure[0]),'side':int(failure[1]),'j':int(failure[2])})
    results=[];n=c.size;h=2*exact(delta)
    for side in range(2):
        weight=sum_bound(float(sums[side]),n,int(count[side,1])==0)
        lo=fraction_bits(int(amp[side,0]));hi=fraction_bits(int(amp[side,1]))
        amount=Interval(lo*weight.lower*h,hi*weight.upper*h)
        results.append({'negative_boundary_column_count':int(count[side,0]),'positive_weight_count':int(count[side,1]),
            'normal_negative_weight_count':int(count[side,2]),'subnormal_negative_weight_count':int(count[side,3]),
            'max_amplitude_bits':int(amp[side,1]),'min_amplitude_bits':int(amp[side,0]),
            'native_weight_sum':float(sums[side]),'weight_interval':weight,'amount':amount})
    return {'inlet':results[0],'outlet':results[1],'total':results[0]['amount']+results[1]['amount'],
        'definition':'h*sum(vy*((-beta_in)*cXminus_first+alpha_out*cXminus_last)); actual float coefficients',
        'actual_flux_or_source_changed':False,'physical_new_input_claimed':False}

def step_bounds(c0,cX,c1,B0,Bh,B1,vx,vy,delta,r,er,metrics,wx,Dx,hx,f):
    states=[support(c,B,vx,vy) for c,B in ((c0,B0),(cX,Bh),(c1,B1))]
    d=exact(delta);lc=exact(r[10]);k=max(exact(r[6]),exact(r[7]))+exact(r[9])
    negative=[v['negative'] for v in states]
    exposure=(negative[0]['unweighted_measure']+negative[1]['unweighted_measure']).scale(d)
    bexposure=(negative[0]['inventory']+negative[1]['inventory']).scale(d)
    area_time=(negative[0]['area']+negative[1]['area']).scale(d)
    barea_time=(negative[0]['Barea']+negative[1]['Barea']).scale(d)
    ngc=(negative[1]['inventory']+negative[2]['inventory']).scale(d*lc)
    defects=[reaction_defect(er[stage],vx,vy) for stage in range(2)]
    E=defects[0]['signed_interval']+defects[1]['signed_interval']
    Eabs=defects[0]['absolute_interval']+defects[1]['absolute_interval']
    gc=[]
    for c,B in ((cX,Bh),(c1,B1)):
        native,flags=_native_Gc_estimate(c,B,vx,vy,delta,r[10])
        if flags[2]:raise FastBoundAssumption('Nonfinite native Gc diagnostic',{'reason_code':int(flags[2])})
        gc.append({'positive_native_estimate':float(native[0]),'negative_native_estimate':float(native[1]),
            'product_zero_lost_count':int(flags[0]),'product_subnormal_count':int(flags[1])})
    ghost=boundary_ghost(cX,wx,Dx,hx,vy,f,r[0],delta)
    return {'states':dict(zip(('input_c0','intermediate_cX','output_c1'),states)),
        'max_negative_mobile_inventory':maximum([v['inventory'] for v in negative]),
        'unweighted_input_exposure':exposure,'Bweighted_input_exposure':bexposure,
        'negative_area_time_support':area_time,'negative_Barea_time_support':barea_time,
        'direct_kinetic_input_perturbation':exposure.scale(k),'negative_aqueous_degradation':ngc,
        'boundary_ghost':ghost,'boundary_ghost_input':ghost['total'],
        'reaction_defects':defects,'grouped_E_signed_interval':E,'grouped_E_absolute_interval':Eabs,
        'grouped_E_native_estimate':sum(v['native_signed_estimate'] for v in defects),
        'Gc_native_estimates':gc,'Gc_signed_metric':float(metrics[:,10].sum()),
        'elapsed':2*d,'native_state_clipped':False,'exact_raw_aqueous_positivity_claimed':False}

def normalized_gate(value,scale):
    if scale<0:raise ValueError('Negative campaign scale')
    if scale==0:return {'passed':value.upper==0,'normalized':ZERO if value.upper==0 else None,'zero_scale':True}
    return {'passed':value.upper<=CAP*scale,'normalized':value.scale(1/scale),'zero_scale':False}

def refinement_gate(coarse,fine):
    if coarse.upper<=FLOOR and fine.upper<=FLOOR:return {'passed':True,'reason':'Both certified upper bounds below significance floor'}
    if fine.upper<coarse.lower:return {'passed':True,'reason':'Separated intervals prove the actual finer measure decreased'}
    return {'passed':False,'reason':'Upper-envelope trend alone cannot establish actual refinement; exact/sharper proof is required'}

def record_tree(value,exact_fractions=False):
    if isinstance(value,Interval):return value.record(exact_fractions)
    if isinstance(value,Fraction):return {'fraction':[str(value.numerator),str(value.denominator)]} if exact_fractions else outward(value,True)
    if isinstance(value,dict):return {k:record_tree(v,exact_fractions) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [record_tree(v,exact_fractions) for v in value]
    return value
