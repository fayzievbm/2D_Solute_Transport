"""Prototype stable transfer with frozen phase arithmetic; no scalar exceptions.

Protocol: independent_audit/transport_prototype_source_smalltest_protocol_v1.json.
Return an,bn,Ga,Gp,nproj,Ta,Tp,e_r,status. status=0 success; never infer success
from default output. e_r uses GROUPED phase deltas. No water/stock clipping is
added: only the frozen passive physical projected-Euler law is retained.
"""
import math
import numpy as np
from numba import njit
from numba import types
from numba.extending import intrinsic
from llvmlite import ir

STATUS_NAMES={0:'success',1:'invalid_parameters',2:'invalid_state',3:'invalid_interval',
              4:'repelling_threshold',5:'invalid_event',6:'excess_events',
              7:'nonfinite_or_negative_integral',8:'invalid_phase_output'}

@intrinsic
def _opaque_float_bits(typingctx,value):
    """Integer identity barrier prevents LLVM replacing a bit test with fcmp.

    A plain float bitcast/magnitude comparison is optimized to fcmp!=0, which
    loses negative subnormal admission under externally enabled DAZ. The empty
    tied-register asm performs no instruction/FP operation but leaves the
    returned integer opaque to that rewrite. x86-64 runtime only, as pinned.
    """
    if value!=types.float64:return None
    def codegen(context,builder,signature,args):
        integer=builder.bitcast(args[0],ir.IntType(64))
        barrier=ir.InlineAsm(ir.FunctionType(ir.IntType(64),[ir.IntType(64)]),'','=r,0',side_effect=True)
        return builder.call(barrier,[integer])
    return types.uint64(value),codegen

@njit(cache=True)
def negative_nonzero(value):
    """IEEE sign/magnitude admission including negative subnormals; -0 allowed."""
    bits=_opaque_float_bits(value)
    return (bits & np.uint64(0x8000000000000000))!=0 and (bits & np.uint64(0x7fffffffffffffff))!=0

@njit(cache=True)
def _linear(a,u,k,la,duration):
    if duration==0.:return a,0.,0.,0
    if k==0.:
        integral=a*duration+.5*u*duration*duration
        an=a+u*duration
        loss=la*integral
    else:
        z=k*duration
        if not math.isfinite(z):return a,0.,0.,7
        B=-math.expm1(-z)/k
        if z<.01:
            phi2=.5+z*(-1./6.+z*(1./24.+z*(-1./120.+z*(1./720.+z*(-1./5040.+z/40320.)))))
            A=duration*duration*phi2
        else:A=(duration-B)/k
        integral=a*B+u*A
        an=a*math.exp(-z)+u*B
        loss=la*integral
    if not (math.isfinite(an) and math.isfinite(loss) and math.isfinite(integral)):
        return a,0.,0.,7
    if negative_nonzero(an) or negative_nonzero(loss) or negative_nonzero(integral):return a,0.,0.,7
    return an,loss,integral,0

@njit(cache=True)
def _event_time(a,target,u,k):
    f=u-k*a
    if f==0. or not math.isfinite(f):return 0.,5
    if k==0.:tau=(target-a)/f
    else:
        arg=-k*(target-a)/f
        if not math.isfinite(arg) or arg<-1.:return 0.,5
        # A +inf FUTURE event is valid: the frozen kernel takes tau>=remaining
        # and integrates its finite interval. arg==-1 is its asymptotic event.
        tau=math.inf if arg==-1. else -math.log1p(arg)/k
    if tau<0. or math.isnan(tau):return 0.,5
    return tau,0

@njit(cache=True)
def _active(c,a,delta,A,Ar,bar,baa,bad,la):
    if delta==0.:return a,0.,0.,0
    left=bar*c-la*Ar;right=baa*c-(bad+la)*Ar
    scale=max(abs(bar*c),abs(la*Ar),abs(baa*c),abs((bad+la)*Ar))
    tol=16.*2.220446049250313e-16*scale
    if not (math.isfinite(left) and math.isfinite(right) and math.isfinite(tol)):
        return a,0.,0.,7
    if abs(left)<=tol:left=0.
    if abs(right)<=tol:right=0.
    if left<0. and right>0.:return a,0.,0.,4
    remaining=delta;loss=0.;transfer=0.
    for event in range(8):
        if a==Ar and left>=0. and right<=0.:
            inc=la*Ar*remaining
            return Ar,loss+inc,transfer+inc,0
        upper=a>Ar or (a==Ar and right>0.)
        u=baa*c if upper else bar*c
        k=bad+la if upper else la
        if a==A and u-k*a>=0.:
            inc=la*A*remaining
            return A,loss+inc,transfer+inc,0
        target=-1.
        if not upper and a<Ar and u-k*Ar>0.:target=Ar
        elif upper and a>Ar and u-k*Ar<0.:target=Ar
        elif upper and a<A and u-k*A>0.:target=A
        tau=math.inf
        if target>=0.:
            tau,status=_event_time(a,target,u,k)
            if status:return a,loss,transfer,status
        if tau>=remaining:
            an,inc,integral,status=_linear(a,u,k,la,remaining)
            if status:return a,loss,transfer,status
            part=u*remaining-bad*integral if upper else u*remaining
            if tau==remaining:an=target
            return an,loss+inc,transfer+part,0
        unused,inc,integral,status=_linear(a,u,k,la,tau)
        if status:return a,loss,transfer,status
        part=u*tau-bad*integral if upper else u*tau
        transfer+=part
        loss+=inc;remaining-=tau;a=target
        if remaining==0.:return a,loss,transfer,0
    return a,loss,transfer,6

@njit(cache=True)
def reaction_stable(c,a,b,delta,r):
    """No-raise scalar with status, original phases and new transfer arithmetic.

    Success is restricted to finite retained stocks within exact capacities.
    Stable transfer is new arithmetic; it is not old transport bitwise output.
    Synthetic long-interval fixtures may exercise projection but do not prove
    transport positivity outside delta*lambda_p<=1 and the uptake-content bound.
    """
    if len(r)!=14:return a,b,0.,0.,0,0.,0.,0.,1
    for k in range(14):
        if not math.isfinite(r[k]):return a,b,0.,0.,0,0.,0.,0.,1
    A,P,Ar,b1=r[2],r[3],r[4],r[5]
    bar,baa,bad,bp,la,lp,kd=r[6],r[7],r[8],r[9],r[11],r[12],r[13]
    if not (0.<Ar<A and 0.<b1<=P) or any_negative_rates(r):
        return a,b,0.,0.,0,0.,0.,0.,1
    if not (math.isfinite(c) and math.isfinite(a) and math.isfinite(b)):
        return a,b,0.,0.,0,0.,0.,0.,2
    if negative_nonzero(c) or negative_nonzero(a) or a>A or negative_nonzero(b) or b>P:return a,b,0.,0.,0,0.,0.,0.,2
    if not math.isfinite(delta) or negative_nonzero(delta):return a,b,0.,0.,0,0.,0.,0.,3
    an,Ga,Ta,status=_active(c,a,delta,A,Ar,bar,baa,bad,la)
    if status:return a,b,0.,0.,0,0.,0.,0.,status
    u=bp*c if b<=b1 else bp*b1*c/b
    rp=u-lp*b
    if kd!=0.:rp-=kd*b
    raw=rp
    if b>=P:rp=min(rp,0.)
    trial=b+delta*rp
    bn=min(max(trial,0.),P)
    Gp=delta*lp*b
    if b>=P and raw>=0.:Tp=Gp
    elif trial<0.:Tp=-b*(1-delta*lp)
    elif trial>P:Tp=(P-b)+Gp
    else:Tp=delta*(u-kd*b)
    nproj=int(trial!=bn)
    grouped=((an-a)+(bn-b))+Ga+Gp
    er=grouped-(Ta+Tp)
    if not (math.isfinite(an) and math.isfinite(bn) and math.isfinite(Ga)
            and math.isfinite(Gp) and math.isfinite(Ta) and math.isfinite(Tp)
            and math.isfinite(er) and math.isfinite(trial)):
        return a,b,0.,0.,0,0.,0.,0.,7
    if negative_nonzero(an) or an>A or negative_nonzero(bn) or bn>P or negative_nonzero(Ga) or negative_nonzero(Gp):
        return a,b,0.,0.,0,0.,0.,0.,8
    return an,bn,Ga,Gp,nproj,Ta,Tp,er,0

@njit(cache=True)
def any_negative_rates(r):
    for k in (6,7,8,9,11,12,13):
        if negative_nonzero(r[k]):return True
    return False
