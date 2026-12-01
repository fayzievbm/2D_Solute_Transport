"""Scalar Numba reaction kernels; original and proposed active completion.

r = [theta,c0,ca0,cp0,car,cp1,bar,baa,bad,bp,lc,la,lp]
Return an,bn,Ga,Gp,projection_count. Ga/Gp are integrated phase degradation
on the common normalized bulk-volume basis. The water consumption over the
interval is (an-a)+(bn-b)+Ga+Gp. No reaction mass is discarded by the API.

The completed active law is a proposed closed-graph interpretation at an
attracting stage threshold. It retains both open-interval branch formulas.
It holds dissolved c fixed over the local interval and integrates active
branch/degradation amounts analytically, with threshold and capacity events.
Passive adsorption remains the original projected explicit update.
"""
import math
from numba import njit


@njit(cache=True)
def reaction_original(c, a, b, delta, r):
    """Literal original projected explicit active/passive increments."""
    theta,c0,ca0,cp0,car,cp1,bar,baa,bad,bp,lc,la,lp = r
    ra = (bar*c-la*a) if a <= car else (baa*c-(bad+la)*a)
    rp = (bp*c-lp*b) if b <= cp1 else (bp*cp1*c/b-lp*b)
    if a >= ca0: ra = min(ra, 0.)
    if b >= cp0: rp = min(rp, 0.)
    ta = a+delta*ra; tb = b+delta*rp
    an = min(max(ta, 0.), ca0); bn = min(max(tb, 0.), cp0)
    return an, bn, delta*la*a, delta*lp*b, int(ta != an)+int(tb != bn)


@njit(cache=True)
def _linear_interval(a, u, k, la, duration):
    """Exact nonnegative state/loss without tiny-step cancellation.

    Integral a = a*B + u*A, where B=(1-exp(-k*t))/k and
    A=(t-B)/k. Both terms are nonnegative for admissible inputs.
    A uses its convergent Taylor series for small z=k*t.
    """
    if duration == 0.:
        return a, 0.
    if k == 0.:
        return a+u*duration, la*(a*duration+.5*u*duration*duration)
    z = k*duration
    B = -math.expm1(-z)/k
    if z < .01:
        phi2 = .5+z*(-1./6.+z*(1./24.+z*(-1./120.+z*(1./720.+z*(-1./5040.+z/40320.)))))
        A = duration*duration*phi2
    else:
        A = (duration-B)/k
    return a*math.exp(-z)+u*B, la*(a*B+u*A)


@njit(cache=True)
def _event_time(a, target, u, k):
    f = u-k*a
    if k == 0.:
        return (target-a)/f
    # No large equilibrium u/k is formed. log1p is accurate for short events.
    return -math.log1p(-k*(target-a)/f)/k


@njit(cache=True)
def _active_completed(c, a, delta, ca0, car, bar, baa, bad, la):
    if delta == 0.:
        return a, 0.
    left = bar*c-la*car; right = baa*c-(bad+la)*car
    # Only classify roundoff at an exactly specified endpoint; this is not a
    # concentration cutoff, capacity normalization, or smoothing parameter.
    scale = max(abs(bar*c), abs(la*car), abs(baa*c), abs((bad+la)*car))
    tol = 16.*2.220446049250313e-16*scale
    if abs(left) <= tol: left = 0.
    if abs(right) <= tol: right = 0.
    if left < 0. and right > 0.:
        raise ValueError('Repelling active threshold requires an explicit selection rule')
    remaining = delta; loss = 0.
    for event in range(8):
        if a == car and left >= 0. and right <= 0.:
            return car, loss+la*car*remaining
        upper = a > car or (a == car and right > 0.)
        u = baa*c if upper else bar*c
        k = bad+la if upper else la
        if a == ca0 and u-k*a >= 0.:
            return ca0, loss+la*ca0*remaining
        target = -1.
        if not upper and a < car and u-k*car > 0.:
            target = car
        elif upper and a > car and u-k*car < 0.:
            target = car
        elif upper and a < ca0 and u-k*ca0 > 0.:
            target = ca0
        tau = math.inf if target < 0. else _event_time(a, target, u, k)
        if tau >= remaining:
            an, inc = _linear_interval(a, u, k, la, remaining)
            # If the event coincides with the end, assign its exact obstacle.
            if tau == remaining: an = target
            return an, loss+inc
        if tau < 0. or not math.isfinite(tau):
            raise ValueError('Invalid active event time')
        unused, inc = _linear_interval(a, u, k, la, tau)
        loss += inc; remaining -= tau; a = target
        if remaining == 0.: return a, loss
    raise ValueError('Unexpected excess of active threshold/capacity events')


@njit(cache=True)
def reaction_completed(c, a, b, delta, r):
    """Completed active update and unchanged explicit passive update.

    Exact active capacity arrival is not counted as numerical projection.
    projection_count reports only actual clipping of the explicit passive
    trial. Ga stays positive while ca is held at a threshold or capacity.
    """
    theta,c0,ca0,cp0,car,cp1,bar,baa,bad,bp,lc,la,lp = r
    if c < 0. or a < 0. or a > ca0 or b < 0. or b > cp0 or delta < 0.:
        raise ValueError('Invalid local reaction state or interval')
    if not (0. < car < ca0 and 0. < cp1 <= cp0):
        raise ValueError('Invalid stage threshold/capacity')
    if min(bar, baa, bad, bp, la, lp) < 0.:
        raise ValueError('Negative kinetic coefficient')
    an, Ga = _active_completed(c, a, delta, ca0, car, bar, baa, bad, la)
    rp = (bp*c-lp*b) if b <= cp1 else (bp*cp1*c/b-lp*b)
    if b >= cp0: rp = min(rp, 0.)
    trial = b+delta*rp
    bn = min(max(trial, 0.), cp0)
    return an, bn, Ga, delta*lp*b, int(trial != bn)
