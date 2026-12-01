"""Transactional scalar/interval ledgers; no trajectory or model construction."""
from dataclasses import dataclass,field
from fractions import Fraction
import numpy as np
from .fast_artifacts import ZERO,Interval,maximum,exact,normalized_gate,record_tree

@dataclass
class ArtifactAccumulator:
    calls:int=0
    maximum_negative_inventory:Interval=ZERO
    unweighted_exposure:Interval=ZERO
    Bweighted_exposure:Interval=ZERO
    negative_area_time_support:Interval=ZERO
    negative_Barea_time_support:Interval=ZERO
    direct_driving:Interval=ZERO
    negative_Gc:Interval=ZERO
    ghost_input:Interval=ZERO
    E_signed:Interval=ZERO
    E_absolute:Interval=ZERO
    E_native_estimate:float=0.
    elapsed_step_sum:Fraction=Fraction(0)
    raw_counts:dict=field(default_factory=dict)

    def clone(self):
        copied=ArtifactAccumulator()
        for key,value in self.__dict__.items():setattr(copied,key,value.copy() if isinstance(value,dict) else value)
        return copied

    def add(self,bounds):
        self.calls+=1
        self.maximum_negative_inventory=maximum((self.maximum_negative_inventory,bounds['max_negative_mobile_inventory']))
        for target,source in (('unweighted_exposure','unweighted_input_exposure'),('Bweighted_exposure','Bweighted_input_exposure'),
            ('negative_area_time_support','negative_area_time_support'),('negative_Barea_time_support','negative_Barea_time_support'),
            ('direct_driving','direct_kinetic_input_perturbation'),('negative_Gc','negative_aqueous_degradation'),
            ('ghost_input','boundary_ghost_input'),('E_signed','grouped_E_signed_interval'),('E_absolute','grouped_E_absolute_interval')):
            setattr(self,target,getattr(self,target)+bounds[source])
        self.E_native_estimate+=bounds['grouped_E_native_estimate'];self.elapsed_step_sum+=bounds['elapsed']
        for tag,state in bounds['states'].items():
            for name in ('raw_negative_count','raw_negative_normal_count','raw_negative_subnormal_count','raw_negative_zero_count'):
                key=tag+'/'+name;self.raw_counts[key]=self.raw_counts.get(key,0)+state[name]

    def final_gates(self,S,elapsed_endpoint):
        scale=exact(S);time=exact(elapsed_endpoint)
        if time<=0:raise ValueError('Positive actual endpoint elapsed time required')
        measures={'max_negative_mobile_inventory':self.maximum_negative_inventory,
            'direct_kinetic_input_perturbation':self.direct_driving,'negative_aqueous_degradation':self.negative_Gc,
            'Bweighted_mean_input_exposure':self.Bweighted_exposure.scale(1/time),'boundary_ghost_input':self.ghost_input}
        gates={name:normalized_gate(value,scale) for name,value in measures.items()}
        return {'all_caps_passed':all(v['passed'] for v in gates.values()),'measures':gates,
            'scale_S_native':S,'scale_definition':'Campaign initial physical M0 + FINAL actual cumulative gross positive input',
            'elapsed_endpoint_native':elapsed_endpoint,'exact_step_duration_sum':self.elapsed_step_sum,
            'endpoint_minus_step_sum':time-self.elapsed_step_sum,
            'above_floor_refinement_not_inferred_from_upper_trend':True}

    def record(self,exact_fractions=False):return record_tree(self.__dict__,exact_fractions)

@dataclass
class CaseLedger:
    initial_mass:float=0.
    cumulative:np.ndarray=field(default_factory=lambda:np.zeros(26))
    gross:np.ndarray=field(default_factory=lambda:np.zeros(4))
    boundary:np.ndarray=field(default_factory=lambda:np.zeros(2))
    events:np.ndarray=field(default_factory=lambda:np.zeros(8))
    event_quadratures:np.ndarray=field(default_factory=lambda:np.zeros(8))
    artifacts:ArtifactAccumulator=field(default_factory=ArtifactAccumulator)
    maxima:dict=field(default_factory=lambda:dict(mass=0.,half_mass=0.,matching=0.,matching_absolute=0.,
        cb_min=np.inf,cb_max=-np.inf,hyd_rate=0.,positive_moment=0.,target_amount=0.,actual_matched_amount=0.,
        last_cb=0.,last_J=0.,last_target=np.nan,last_match=0.,max_step_physical_residual=0.))
    accepted_steps:int=0
    accepted_end_time:float=0.
    clean_water_positive_boundary_native:float=0.
    clean_water_ghost_interval:Interval=ZERO

    def clone(self):
        return CaseLedger(initial_mass=self.initial_mass,cumulative=self.cumulative.copy(),gross=self.gross.copy(),
            boundary=self.boundary.copy(),events=self.events.copy(),event_quadratures=self.event_quadratures.copy(),
            artifacts=self.artifacts.clone(),maxima=self.maxima.copy(),accepted_steps=self.accepted_steps,
            accepted_end_time=self.accepted_end_time,clean_water_positive_boundary_native=self.clean_water_positive_boundary_native,
            clean_water_ghost_interval=self.clean_water_ghost_interval)

    def campaign_scale(self):return self.initial_mass+float(self.gross[0]+self.gross[3])

    def apply(self,metrics,cb,extra,name,start,step,target,r,updated_boundary):
        d=step/2.;tm=start+d
        if metrics.shape!=(2,26) or not np.isfinite(metrics).all():raise ValueError('Invalid accepted metrics')
        g=np.asarray(extra['stage_gross_boundary']);e=np.asarray(extra['stage_events'])
        if g.shape!=(2,4) or e.shape!=(2,8) or not np.isfinite(g).all() or not np.isfinite(e).all():raise ValueError('Invalid gross/event diagnostics')
        self.cumulative+=metrics.sum(axis=0);self.gross+=g.sum(axis=0)
        self.events+=e.sum(axis=0);self.event_quadratures+=d*e.sum(axis=0)
        self.boundary[:]=updated_boundary;self.artifacts.add(extra['fast_artifact_bounds'])
        z=self.cumulative;m=self.maxima
        m['last_cb']=cb;m['last_J']=extra['inlet_net_rate'];m['last_target']=float(target) if target is not None else np.nan
        m['last_match']=extra['target_inlet_rate_residual'] if target is not None else 0.
        m['cb_min']=min(m['cb_min'],cb);m['cb_max']=max(m['cb_max'],cb)
        m['positive_moment']+=float(g[:,0].sum())*tm
        m['half_mass']=max(m['half_mass'],float(abs(metrics[:,21]).max()))
        m['hyd_rate']=max(m['hyd_rate'],float(metrics[:,14].max()))
        metricR=float(metrics[-1,0])-self.initial_mass-z[1]+z[8]+z[9]+z[10]
        fieldR=extra['inventory']-self.initial_mass-z[1]+z[8]+z[9]+z[10]
        m['mass']=max(m['mass'],abs(metricR),abs(fieldR))
        m['max_step_physical_residual']=max(m['max_step_physical_residual'],abs(extra['raw_physical_mass_residual']))
        if target is not None:
            m['target_amount']+=step*target;m['actual_matched_amount']+=float(metrics[:,4:6].sum())
            m['matching_absolute']=max(m['matching_absolute'],abs(m['last_match']))
            m['matching']=max(m['matching'],abs(m['last_match'])/max(abs(target),1e-30))
            if abs(m['last_match'])>1e-12*max(abs(target),1e-12)+1e-20:raise ValueError('Stage loading mismatch')
        if name in ('U','UP') and tm>18000.:
            self.clean_water_positive_boundary_native+=float(g[:,0].sum()+g[:,3].sum())
            self.clean_water_ghost_interval=self.clean_water_ghost_interval+extra['fast_artifact_bounds']['boundary_ghost_input']
        if not np.isfinite(self.cumulative).all() or not np.isfinite(self.gross).all():raise ValueError('Nonfinite trial cumulative ledger')
        if abs(self.gross[0]+self.gross[3]-z[2])>1e-12 or abs(self.gross[1]+self.gross[2]-z[3])>1e-12:
            raise ValueError('Cumulative gross ledger reconciliation failed')
        self.accepted_steps+=1;self.accepted_end_time=float(start+step)

    def record(self,exact_fractions=False):
        return {'initial_mass':self.initial_mass,'cumulative':self.cumulative.tolist(),'gross':self.gross.tolist(),
            'boundary':self.boundary.tolist(),'events':self.events.tolist(),'event_quadratures':self.event_quadratures.tolist(),
            'maxima':self.maxima.copy(),'accepted_steps':self.accepted_steps,'accepted_end_time':self.accepted_end_time,
            'clean_water_positive_boundary_native':self.clean_water_positive_boundary_native,
            'clean_water_ghost_interval':self.clean_water_ghost_interval.record(exact_fractions),
            'artifacts':self.artifacts.record(exact_fractions)}
