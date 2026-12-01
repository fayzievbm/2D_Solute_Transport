"""Convert only the observed NumPy boolean at the JSON reporting boundary."""
import numpy as np

def scalar_json(value):
    if isinstance(value,np.bool_):return bool(value)
    raise TypeError('Unsupported non-native JSON object: '+type(value).__name__)
