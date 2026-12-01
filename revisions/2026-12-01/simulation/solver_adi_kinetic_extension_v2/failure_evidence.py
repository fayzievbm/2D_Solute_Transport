"""Read-only query/case/failure provenance, with no model or solver imports.

Each hydraulic step replaces the entire query context before its first query.
No previous-step field can be relabeled as a current observed query result.
"""
from dataclasses import dataclass,field

FLOW_ARRAY_NAMES=('wx_mid','wy_start','wy_end','Dx_faces','Dy_faces','hx','hy','vx','vy',
    'inlet_fraction','parameters','B_start','B_half','B_end')
FLOW_ARRAY_POSITIONS=(0,1,2,3,4,5,6,7,8,9,12,13,14,15)

@dataclass
class HydraulicQueryContext:
    start_time_s:float|None=None
    step_s:float|None=None
    phase:str='not_started'
    pending_query:dict|None=None
    fields:dict=field(default_factory=dict)
    field_roles:dict=field(default_factory=dict)

    def begin(self,start,step,q_start):
        self.start_time_s=float(start);self.step_s=float(step)
        self.phase='hydraulic_queries';self.pending_query=None
        self.fields={};self.field_roles={}
        self.observe('q_start',q_start,float(start),'Actual committed pressure at this step start')

    def request(self,name,time):
        self.pending_query={'field':name,'requested_time_s':float(time),'returned':False}

    def observe(self,name,value,time,role):
        self.fields[name]=value
        self.field_roles[name]={'observed':True,'time_s':float(time),'role':role}
        if self.pending_query is not None and self.pending_query['field']==name:
            self.pending_query=dict(self.pending_query,returned=True)

    def record(self):
        return dict(start_time_s=self.start_time_s,step_s=self.step_s,phase=self.phase,
            pending_query=self.pending_query,fields=self.field_roles,
            missing_fields_are_unobserved=True,previous_step_fields_not_reused=True)

@dataclass
class CaseCallContext:
    case:str
    start_time_s:float
    step_s:float
    prescribed_cb:float
    target_rate:float|None
    hydraulic_mode:str
    dispersion:str
    flow_args:tuple
    status:str='prepared_unaccepted_trial'

    def record(self):
        return dict(case=self.case,start_time_s=self.start_time_s,step_s=self.step_s,
            prescribed_cb=self.prescribed_cb,target_rate=self.target_rate,
            actual_delta_s=float(self.flow_args[10]),
            applied_cb='Only observed if the operator returns or its observation records it',
            hydraulic_mode=self.hydraulic_mode,dispersion=self.dispersion,
            array_roles={name:'Exact selected case input; '+self.hydraulic_mode for name in FLOW_ARRAY_NAMES},
            status=self.status)

def collect_failure(exc,query,case_context):
    """Return actual arrays plus explicit scope; never reconstruct missing fields."""
    arrays={};scope={};metadata={'hydraulic_query_context':query.record()}
    for name,value in query.fields.items():
        key='background_'+name;arrays[key]=value;scope[key]=query.field_roles[name]
    if case_context is not None:
        metadata['failed_case_call_context']=case_context.record()
        for name,pos in zip(FLOW_ARRAY_NAMES,FLOW_ARRAY_POSITIONS):
            key='case_input_'+name;arrays[key]=case_context.flow_args[pos]
            scope[key]='Exact selected input for '+case_context.case+'; '+case_context.hydraulic_mode
    if not hasattr(exc,'trial_state'):return arrays,scope,metadata
    arrays['failed_trial_state']=exc.trial_state
    scope['failed_trial_state']='Actual unaccepted working state; completeness is recorded separately'
    metadata['trial_ledger']=exc.trial_ledger.record(True)
    metadata['trial_ledger_accepted']=False
    metadata['boundary_update_context']=exc.boundary_context
    if exc.initial_state is not None:
        arrays['transaction_initial_state']=exc.initial_state
        scope['transaction_initial_state']='Actual caller state copied before this unaccepted trial'
    oe=exc.operator_error
    if oe is not None:
        arrays['operator_observation']=oe.observation;arrays['operator_completion']=oe.parallel_completion
        arrays['operator_capture']=oe.captured_state;scope['operator_capture']=oe.captured_state_role
        arrays['operator_initial_state']=oe.initial_state
        scope['operator_initial_state']='Actual before-call working state retained by the operator'
        metadata['operator_error_scope']=dict(core_completed=oe.core_completed,partial_work=oe.partial_work,
            step_accepted=False,exception_type=oe.original_exception_type)
        if oe.raw_half_fields is not None:
            for name,value in zip(('cX','aX','bX'),oe.raw_half_fields):
                arrays['observed_'+name]=value
                scope['observed_'+name]='Actual completely returned algorithmic half field; trial rejected'
    result=exc.operator_result
    if result is not None:
        arrays['returned_operator_metrics']=result.metrics
        extras={};array_keys={}
        for key,value in result.extras.items():
            if hasattr(value,'dtype') and hasattr(value,'shape') and hasattr(value,'tobytes'):
                array_key='returned_extra_'+key;arrays[array_key]=value
                scope[array_key]='Actual complete operator-returned diagnostic; later transaction rejected'
                array_keys[key]=array_key
            else:extras[key]=value
        metadata['completed_operator_result']={'returned':True,'trial_accepted':False,
            'applied_inlet_c':result.inlet,'extras':extras,'extra_array_keys':array_keys}
        for name,source in (('cX','raw_intermediate_c'),('aX','raw_intermediate_ca'),('bX','raw_intermediate_cp')):
            arrays['observed_'+name]=result.extras[source]
            scope['observed_'+name]='Actual complete operator-returned half field; later transaction rejected'
    return arrays,scope,metadata
