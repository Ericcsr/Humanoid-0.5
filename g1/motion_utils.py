"""Interpolation of 36-d body poses (root position, root quaternion wxyz, 29 joints)."""

import math

import numpy as np


def slerp(q0, q1, t):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        th = math.acos(d)
        q = (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


def resample(qpos, src_hz, dst_dt, n_out=None):
    """Linear (slerp for the root quat) resampling of qpos frames."""
    n = len(qpos)
    dur = (n - 1) / src_hz
    n_out = n_out or int(math.floor(dur / dst_dt + 1e-6)) + 1
    out = np.zeros((n_out, qpos.shape[1]))
    for k in range(n_out):
        f = min(k * dst_dt * src_hz, n - 1)
        i = min(int(f), n - 2)
        a = f - i
        out[k] = (1 - a) * qpos[i] + a * qpos[i + 1]
        out[k, 3:7] = slerp(qpos[i, 3:7], qpos[i + 1, 3:7], a)
    return out
