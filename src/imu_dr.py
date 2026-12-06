"""IMU-only dead reckoning baseline (gyro -> orientation, accel -> velocity -> position).
imu.csv columns: t (s), gx, gy, gz (rad/s), ax, ay, az (m/s^2)."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot


def dead_reckon(csv, g=9.81, max_dt=0.05):
    df = pd.read_csv(csv)
    t = df["t"].to_numpy(dtype=float)
    gyr = df[["gx", "gy", "gz"]].to_numpy(dtype=float)
    acc = df[["ax", "ay", "az"]].to_numpy(dtype=float)

    n0 = max(5, min(len(t), int(np.searchsorted(t, t[0] + 0.5))))
    up = acc[:n0].mean(0)
    has_gravity = np.linalg.norm(up) > 5.0
    if has_gravity:
        R, _ = Rot.align_vectors([[0, 0, 1]], [up / np.linalg.norm(up)])
    else:
        R = Rot.identity()

    v, p, P = np.zeros(3), np.zeros(3), [np.zeros(3)]
    for k in range(1, len(t)):
        dt = float(t[k] - t[k - 1])
        if dt <= 0.0 or dt > max_dt:
            P.append(p.copy())
            continue
        R = R * Rot.from_rotvec(gyr[k - 1] * dt)
        a_world = R.apply(acc[k - 1]) - (np.array([0.0, 0.0, g]) if has_gravity else 0.0)
        v = v + a_world * dt
        p = p + v * dt
        P.append(p.copy())
    return t, np.array(P)
