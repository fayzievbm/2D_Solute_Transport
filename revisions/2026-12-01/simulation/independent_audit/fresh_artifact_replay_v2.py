"""Independent exact-rational replay of compact accepted-call certificates.

This reads native reduction scalars/raw bits, never constructs a model or calls
the producer/kernel. Its assumptions are those independently source-reviewed
under335914/ca552 and byte-pinned by the fresh run approval.
"""
from dataclasses import dataclass
from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction as F
import math,struct

MAG=(1<<63)-1;SIGN=1<<63;EPS=F(1,1<<52);CAP=F(1,10**11);FLOOR=4096*EPS
def rawbits(v):return struct.unpack('>Q',struct.pack('>d',float(v)))[0]
def integer(v):return int(v,16) if isinstance(v,str) else int(v)
def exactbits(u):
    u=integer(u);e=(u>>52)&2047;mant=u&((1<<52)-1)
    assert e!=2047
    power=-1074 if not e else e-1075
    if e:mant|=1<<52
    if u&SIGN:mant=-mant
    return F(mant<<power) if power>=0 else F(mant,1<<(-power))
def exact(v):return exactbits(rawbits(v))
def order(u):return (~u)&((1<<64)-1) if u&SIGN else u^SIGN
def decimal(v,upper=False):
    with localcontext() as c:
        c.prec=60;c.rounding=ROUND_CEILING if upper else ROUND_FLOOR
        return str(Decimal(v.numerator)/Decimal(v.denominator))

def exact_decimal(v):
    with localcontext() as c:
        c.prec=1200
        return str(Decimal(v.numerator)/Decimal(v.denominator))

@dataclass(frozen=True)
class I:
    lo:F=F(0)
    hi:F=F(0)
    def __post_init__(self):assert self.lo<=self.hi
    def __add__(self,v):return I(self.lo+v.lo,self.hi+v.hi)
    def scale(self,v):
        assert v>=0
        return I(self.lo*v,self.hi*v)
    def record(self):return {'lower_decimal':decimal(self.lo),'upper_decimal':decimal(self.hi,True),
      'exact_fraction':{'lower':[str(self.lo.numerator),str(self.lo.denominator)],'upper':[str(self.hi.numerator),str(self.hi.denominator)]}}
ZERO=I()
def maxI(values):return I(max(v.lo for v in values),max(v.hi for v in values))
def weight(native,n,empty):
    v=exact(native)
    if empty:
        assert v==0
        return ZERO
    u=rawbits(native);e=(u>>52)&2047
    assert not u&SIGN and 2<=e<=2045 and v>0
    q=(4*n+16)*EPS;assert q<F(1,2)
    return I(v*(1-q),v*(1-q)/(1-2*q))
def side(s,n,with_B):
    count=int(s['count']);assert 0<=count<=n
    assert s['normal_count']+s['subnormal_count']==count
    lo=exactbits(s['min_amplitude_bits']);hi=exactbits(s['max_amplitude_bits'])
    assert 0<=lo<=hi
    if count:assert lo>0
    else:assert lo==hi==0
    a=weight(s['negative_or_signed_support_area_native'],n,count==0)
    b=weight(s['B_area_native'],n,count==0) if with_B else None
    return {'area':a,'Barea':b,'measure':I(lo*a.lo,hi*a.hi),'inventory':I(lo*b.lo,hi*b.hi) if with_B else None}
def support(s,n,with_B):
    assert s['Ncells']==n and s['m']==4*n+16
    mn,mx=integer(s['raw_min_bits']),integer(s['raw_max_bits']);exactbits(mn);exactbits(mx);assert order(mn)<=order(mx)
    assert 0<=s['raw_negative_zero_count']<=n
    assert s['raw_negative_count']==s['negative']['count']
    assert s['raw_negative_normal_count']==s['negative']['normal_count'] and s['raw_negative_subnormal_count']==s['negative']['subnormal_count']
    return {'negative':side(s['negative'],n,with_B),'positive':side(s['positive'],n,with_B),'min_bits':mn,'max_bits':mx}

class CallReplay:
    def __init__(self,n,ny,r):
        self.n=n;self.ny=ny;self.r=r;self.calls=0;self.max_inventory=ZERO
        self.exposure=ZERO;self.bexposure=ZERO;self.area_time=ZERO;self.Barea_time=ZERO
        self.driving=ZERO;self.negative_Gc=ZERO;self.ghost=ZERO;self.E=ZERO;self.Eabs=ZERO
        self.elapsed=F(0);self.minimum=None;self.maximum_E_amplitude=0;self.raw_counts={}
        self.maximum_step_raw_R=0.;self.status_completed_callbacks=0
    def add(self,row,start,step,source_sha):
        n=self.n;d=exact(step)/2
        assert row['global_step_index']==self.calls and row['start_time_s']==start and row['step_s']==step
        assert row['actual_midpoint_query_s']==start+step/2 and row['actual_pressure_endpoint_query_s']==start+step
        assert row['core_completed'] is True and row['default_c11a_callback'] is True
        assert row['expected_completed_callback_count']==2*n and row['complete_domain_array_scans']==3
        assert row['scalar_status_and_parallel_completion_passed'] is True and row['source_manifest_sha256']==source_sha
        values=[]
        for tag in ('input_c0','intermediate_cX','output_c1'):
            raw=row['state_supports'][tag];s=support(raw,n,True);values.append(s['negative'])
            assert s['positive']['area']==ZERO and s['positive']['Barea']==ZERO
            assert exactbits(s['min_bits'])>=exact(-1e-12)
            if self.minimum is None or order(s['min_bits'])<order(self.minimum):self.minimum=s['min_bits']
            for key in ('raw_negative_count','raw_negative_normal_count','raw_negative_subnormal_count','raw_negative_zero_count'):
                label=tag+'/'+key;self.raw_counts[label]=self.raw_counts.get(label,0)+int(raw[key])
        self.max_inventory=maxI([self.max_inventory,*[v['inventory'] for v in values]])
        u=(values[0]['measure']+values[1]['measure']).scale(d)
        b=(values[0]['inventory']+values[1]['inventory']).scale(d)
        self.exposure=self.exposure+u;self.bexposure=self.bexposure+b
        self.area_time=self.area_time+(values[0]['area']+values[1]['area']).scale(d)
        self.Barea_time=self.Barea_time+(values[0]['Barea']+values[1]['Barea']).scale(d)
        k=max(exact(self.r[6]),exact(self.r[7]))+exact(self.r[9]);self.driving=self.driving+u.scale(k)
        self.negative_Gc=self.negative_Gc+(values[1]['inventory']+values[2]['inventory']).scale(d*exact(self.r[10]))
        for s in row['E_supports']:
            q=support(s,n,False);positive=q['positive']['measure'];negative=q['negative']['measure']
            self.E=self.E+I(positive.lo-negative.hi,positive.hi-negative.lo)
            self.Eabs=self.Eabs+I(positive.lo+negative.lo,positive.hi+negative.hi)
            self.maximum_E_amplitude=max(self.maximum_E_amplitude,integer(s['positive']['max_amplitude_bits']),integer(s['negative']['max_amplitude_bits']))
        assert len(row['E_supports'])==2
        for tag in ('inlet','outlet'):
            s=row['boundary_supports'][tag];count=s['positive_weight_count']
            assert 0<=count<=s['negative_boundary_column_count']<=self.ny
            assert s['normal_negative_weight_count']+s['subnormal_negative_weight_count']==count
            w=weight(s['native_weight_sum'],n,count==0);lo=exactbits(s['min_amplitude_bits']);hi=exactbits(s['max_amplitude_bits'])
            assert 0<=lo<=hi and (count>0 or lo==hi==0)
            self.ghost=self.ghost+I(lo*w.lo,hi*w.hi).scale(2*d)
        R=float(row['raw_physical_step_R']);assert math.isfinite(R)
        self.maximum_step_raw_R=max(self.maximum_step_raw_R,abs(R));self.elapsed+=2*d
        self.calls+=1;self.status_completed_callbacks+=2*n
    def measures(self,elapsed):
        elapsed=exact(elapsed);assert elapsed>0
        return {'max_negative_mobile_inventory':self.max_inventory,'direct_kinetic_input_perturbation':self.driving,
          'negative_aqueous_degradation':self.negative_Gc,'Bweighted_mean_input_exposure':self.bexposure.scale(1/elapsed),
          'boundary_ghost_input':self.ghost}
    def diagnostics(self,S,elapsed):
        S=exact(S);assert S>=0
        m=self.measures(elapsed);good={k:(v.hi<=CAP*S if S else v.hi==0) for k,v in m.items()}
        return {'calls':self.calls,'verified_completed_callback_appearances':self.status_completed_callbacks,
          'all_observed_raw_c_minimum':{'bits_hex':f'{self.minimum:016x}','exact_value_decimal':exact_decimal(exactbits(self.minimum)),
            'scope':'Interior c0,cX,c1 across all accepted calls; repeated endpoints are counted repeatedly'},
          'raw_stage_appearance_counts':self.raw_counts,'counts_are_unique_cells_or_events':False,
          'grouped_E_signed_interval':self.E.record(),'grouped_E_absolute_interval':self.Eabs.record(),
          'maximum_grouped_E_cell_amplitude_bits_hex':f'{self.maximum_E_amplitude:016x}',
          'maximum_raw_physical_step_residual':self.maximum_step_raw_R,
          'artifact_caps_passed':all(good.values()),'artifact_cap_checks':good,
          'certified_normalized_artifact_intervals':{k:(v.scale(1/S).record() if S else ZERO.record()) for k,v in m.items()},
          'maximum_of_five_normalized_certified_upper_bounds':decimal(max(v.hi/S for v in m.values()),True) if S else '0',
          'raw_unweighted_input_exposure':self.exposure.record(),'raw_Bweighted_input_exposure':self.bexposure.record(),
          'negative_area_time_support':self.area_time.record(),'negative_Barea_time_support':self.Barea_time.record(),
          'normalization':'Actual campaign M0 + FINAL actual gross positive input; no epsilon denominator',
          'zero_scale_with_nonzero_artifact_is_failure':True,'not_a_whole_solution_error_bound':True}

def fraction_record(v):
    e=v['exact_fraction'];return I(F(int(e['lower'][0]),int(e['lower'][1])),F(int(e['upper'][0]),int(e['upper'][1])))
