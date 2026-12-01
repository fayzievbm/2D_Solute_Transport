"""One case call on working copies; original state/ledgers never half-commit."""
from dataclasses import dataclass
import numpy as np
from .transport_control import advance_control
from .reaction_stable import reaction_stable

@dataclass
class AcceptedCase:
    state:np.ndarray
    ledger:object
    metrics:np.ndarray
    inlet:float
    extras:dict

@dataclass
class CompletedOperatorResult:
    """Actual returned core/postdiagnostic result, still an unaccepted trial."""
    metrics:np.ndarray
    inlet:float
    extras:dict

class CaseTransactionRejected(ValueError):
    def __init__(self,cause,name,start,step,trial_state,trial_ledger,operator_error=None,
            operator_result=None,boundary_context=None,initial_state=None):
        super().__init__(str(cause));self.original_exception_type=type(cause).__name__
        self.case_name=name;self.start_time=start;self.step=step;self.trial_state=trial_state
        self.trial_ledger=trial_ledger;self.operator_error=operator_error;self.committed=False
        self.operator_result=operator_result;self.boundary_context=boundary_context
        self.initial_state=initial_state

def advance_case(state,ledger,flow_args,*,name,start,step,target=None,execution=None,postcheck=None):
    """flow_args follow advance_control AFTER the three mutable state planes."""
    if postcheck is not None and (execution is None or execution.role!='bounded_one_step_preflight'):
        raise PermissionError('Fault/postcheck injection is only authorized in bounded source preflights')
    trial=state.copy();trial_ledger=ledger.clone();operator_error=None;operator_result=None
    boundary_context={'started':False,'completed_halfsteps':0,'input':ledger.boundary.tolist(),
        'current':ledger.boundary.tolist(),'last_returned_scalar_result':None}
    try:
        metrics,cb,extra=advance_control(*trial,*flow_args,start_time=start,target_inlet_rate=target,execution=execution)
        operator_result=CompletedOperatorResult(metrics,cb,extra)
        r=flow_args[12];boundary=trial_ledger.boundary.copy()
        # Boundary reservoirs have zero storage; their phase states are still
        # checked through the exact reviewed default scalar and explicit status.
        boundary_context['started']=True
        for unused in range(2):
            result=reaction_stable(cb,float(boundary[0]),float(boundary[1]),step/2.,r)
            boundary_context['last_returned_scalar_result']=list(result)
            if result[-1]!=0:raise ValueError('Boundary reservoir scalar status '+str(result[-1]))
            boundary[:]=(result[0],result[1])
            boundary_context['completed_halfsteps']+=1;boundary_context['current']=boundary.tolist()
        trial_ledger.apply(metrics,cb,extra,name,start,step,target,r,boundary)
        if postcheck is not None:postcheck(trial,trial_ledger,metrics,cb,extra)
        return AcceptedCase(trial,trial_ledger,metrics,cb,extra)
    except BaseException as exc:
        operator_error=exc if hasattr(exc,'observation') else None
        raise CaseTransactionRejected(exc,name,start,step,trial,trial_ledger,operator_error,
            operator_result,boundary_context,state.copy()) from exc
