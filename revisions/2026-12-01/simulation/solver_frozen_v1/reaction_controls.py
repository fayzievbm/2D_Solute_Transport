"""Step 3 reaction controls on the common reference concentration scale.

The first thirteen parameters retain the frozen Step 2 ordering:
theta, c0, ca0, cp0, car, cp1, bar, baa, bad, bp, lc, la, lp.
Parameter 13 is the optional passive desorption coefficient kd [1/s].

Active evolution is the unchanged event-resolved Step 2 completion. Passive
desorption is a reversible transfer to dissolved solute, not a degradation
loss. The transport coupling must use accepted changes plus Ga and Gp:
    transfer = (an-a) + (bn-b) + Ga + Gp.
"""
import math
import numpy as np
from numba import njit

try:
    from .base.reaction_kernels import _active_completed
except ImportError:
    from base.reaction_kernels import _active_completed


def parameters_with_controls(r13, kd=0., adsorbed_decay=True):
    """Create a separate 14-value parameter vector; never modify the input."""
    values=np.asarray(r13,dtype=np.float64)
    if values.shape != (13,) or not np.isfinite(values).all():
        raise ValueError('Expected thirteen finite baseline parameters')
    if not math.isfinite(kd) or kd < 0.:
        raise ValueError('A finite nonnegative passive desorption rate is required')
    result=np.empty(14,dtype=np.float64)
    result[:13]=values
    result[13]=kd
    if not adsorbed_decay:
        result[11]=0.
        result[12]=0.
    return result


@njit(cache=True)
def reaction_controls(c,a,b,delta,r):
    """Return an,bn,Ga,Gp,projection_count with optional passive desorption.

    For kd=0 the sequence of passive arithmetic operations is identical to
    the accepted Step 2 callback. Ga/Gp are ONLY phase degradation integrals.
    The passive update, degradation quadrature and capacity rule remain the
    explicit baseline method. kd is illustrative, not a calibrated rate.
    """
    if len(r) != 14:
        raise ValueError('Step 3 reaction callback requires fourteen parameters')
    ca0,cp0,car,cp1=r[2],r[3],r[4],r[5]
    bar,baa,bad,bp,la,lp,kd=r[6],r[7],r[8],r[9],r[11],r[12],r[13]
    if c < 0. or a < 0. or a > ca0 or b < 0. or b > cp0 or delta < 0.:
        raise ValueError('Invalid local reaction state or interval')
    if not (0. < car < ca0 and 0. < cp1 <= cp0):
        raise ValueError('Invalid stage threshold/capacity')
    if min(bar,baa,bad,bp,la,lp,kd) < 0. or not math.isfinite(kd):
        raise ValueError('Invalid kinetic coefficient')
    an,Ga=_active_completed(c,a,delta,ca0,car,bar,baa,bad,la)
    rp=(bp*c-lp*b) if b <= cp1 else (bp*cp1*c/b-lp*b)
    if kd != 0.:
        rp -= kd*b
    if b >= cp0:
        rp=min(rp,0.)
    trial=b+delta*rp
    bn=min(max(trial,0.),cp0)
    return an,bn,Ga,delta*lp*b,int(trial != bn)


@njit(cache=True)
def active_endpoint_flags(c,a_old,a_new,r):
    """Nonintrusive endpoint event proxies, not substep sticking durations.

    Return threshold-arrival, threshold-release, inward-threshold endpoint,
    and capacity-arrival flags. Arrival includes passing through the threshold
    under a held c. Endpoint rounding may hide an infinitesimal departure;
    these flags must not be called a full event-time/sticking-time history.
    """
    car,ca0,bar,baa,bad,la=r[4],r[2],r[6],r[7],r[8],r[11]
    left=bar*c-la*car
    right=baa*c-(bad+la)*car
    scale=max(abs(bar*c),abs(la*car),abs(baa*c),abs((bad+la)*car))
    tol=16.*2.220446049250313e-16*scale
    if abs(left) <= tol:left=0.
    if abs(right) <= tol:right=0.
    arrival=(a_old != car and a_new == car) or ((a_old-car)*(a_new-car) < 0.)
    release=a_old == car and a_new != car
    inward=a_new == car and left >= 0. and right <= 0.
    capacity=a_old < ca0 and a_new == ca0
    return int(arrival),int(release),int(inward),int(capacity)
