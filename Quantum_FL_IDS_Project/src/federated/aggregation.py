from __future__ import annotations
import numpy as np

def fedavg(updates, sizes=None):
    W = np.asarray(updates, dtype=float)
    if sizes is None:
        return W.mean(axis=0)
    s = np.asarray(sizes, dtype=float)
    return np.average(W, axis=0, weights=s)

def coordinate_median(updates):
    return np.median(np.asarray(updates, dtype=float), axis=0)

def trimmed_mean(updates, trim=1):
    W = np.sort(np.asarray(updates, dtype=float), axis=0)
    if 2*trim >= len(W):
        raise ValueError('trim too large for number of clients')
    return W[trim:len(W)-trim].mean(axis=0)

def krum(updates, f=1):
    W = np.asarray(updates, dtype=float)
    n = len(W)
    if n < 2*f + 3:
        raise ValueError('Krum requires n >= 2f + 3')
    scores=[]
    keep = n-f-2
    for i in range(n):
        d=[np.sum((W[i]-W[j])**2) for j in range(n) if i!=j]
        scores.append(sum(sorted(d)[:keep]))
    return W[int(np.argmin(scores))]
