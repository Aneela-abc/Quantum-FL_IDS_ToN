import numpy as np

def flip_labels(y):
    return 1 - np.asarray(y, dtype=int)

def scale_weights(weights, factor=10.0):
    return np.asarray(weights, dtype=float) * factor
