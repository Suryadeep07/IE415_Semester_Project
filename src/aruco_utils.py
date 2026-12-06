import cv2
import numpy as np
from .common import T_from_rvec_tvec


def make_detector(name="DICT_4X4_50"):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    return cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())


def detect_poses(img, det, K, dist, size, max_reproj=2.0, min_cos=0.3, max_ambiguity=0.65):
    corners, ids, _ = det.detectMarkers(img)
    out = []
    if ids is None:
        return out
    h = size / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    for c, i in zip(corners, ids.ravel()):
        pts = c.reshape(4, 2).astype(np.float32)
        n_sol, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            obj, pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not n_sol or len(rvecs) == 0:
            continue
        # Reject ambiguous planar flips where the second IPPE solution is nearly as good
        e_list = np.ravel(errs).astype(float)
        if len(e_list) >= 2 and e_list[1] > 1e-6 and (e_list[0] / e_list[1]) > max_ambiguity:
            continue
        rvec, tvec = rvecs[0], tvecs[0]
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - pts, axis=1)))
        T = T_from_rvec_tvec(rvec, tvec)
        d_norm = np.linalg.norm(T[:3, 3])
        if d_norm < 1e-6:
            continue
        cosang = float(T[:3, 2] @ (-T[:3, 3] / d_norm))
        if err > max_reproj or cosang < min_cos:
            continue
        out.append(dict(id=int(i), T=T, err=err, rvec=rvec, tvec=tvec))
    return out
