import math
import numpy as np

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
