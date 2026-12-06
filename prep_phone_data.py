"""Helper for Architecture C (Phone-Laptop Hybrid):
1. python prep_phone_data.py extract_calib calib_video.mp4 calib_imgs
2. python prep_phone_data.py merge_imu data/exp1
3. python prep_phone_data.py find_sync data/exp1
"""
import glob
import os
import sys
import cv2
import numpy as np
import pandas as pd


def extract_calib(video_path, out_dir="calib_imgs", every=10):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    idx, saved = 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if idx % every == 0:
            cv2.imwrite(f"{out_dir}/frame_{saved:03d}.jpg", img)
            saved += 1
        idx += 1
    cap.release()
    print(f"Saved {saved} calibration frames to {out_dir}/")


def merge_imu(folder):
    g_path = f"{folder}/Gyroscope.csv"
    a_path = f"{folder}/TotalAcceleration.csv" if os.path.exists(f"{folder}/TotalAcceleration.csv") else f"{folder}/Accelerometer.csv"
    if not (os.path.exists(g_path) and os.path.exists(a_path)):
        sys.exit(f"Missing Gyroscope.csv or TotalAcceleration.csv/Accelerometer.csv in {folder}/")
    g = pd.read_csv(g_path).sort_values("seconds_elapsed").reset_index(drop=True)
    a = pd.read_csv(a_path).sort_values("seconds_elapsed").reset_index(drop=True)
    t = g["seconds_elapsed"].to_numpy(dtype=float)
    ta = a["seconds_elapsed"].to_numpy(dtype=float)
    out = pd.DataFrame({
        "t": t,
        "gx": g["x"].to_numpy(dtype=float),
        "gy": g["y"].to_numpy(dtype=float),
        "gz": g["z"].to_numpy(dtype=float),
        "ax": np.interp(t, ta, a["x"].to_numpy(dtype=float)),
        "ay": np.interp(t, ta, a["y"].to_numpy(dtype=float)),
        "az": np.interp(t, ta, a["z"].to_numpy(dtype=float)),
    })
    out.to_csv(f"{folder}/imu.csv", index=False)
    gaps = np.sum(np.diff(t) > 0.05)
    print(f"Wrote {folder}/imu.csv ({len(out)} samples, duration {t[-1]-t[0]:.1f}s, gaps>50ms: {gaps})")


def find_sync(folder, window_s=6.0):
    """Estimate t_offset = t_imu_shake - t_video_shake using the sharpest shake in the first window_s seconds."""
    df = pd.read_csv(f"{folder}/imu.csv")
    t = df["t"].to_numpy(dtype=float)
    g_mag = np.linalg.norm(df[["gx", "gy", "gz"]].to_numpy(dtype=float), axis=1)
    mask = t <= (t[0] + window_s)
    t_imu_peak = float(t[mask][np.argmax(g_mag[mask])])

    cap = cv2.VideoCapture(f"{folder}/video.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    prev, diffs, times, f = None, [], [], 0
    while f < int(window_s * fps):
        ok, img = cap.read()
        if not ok:
            break
        gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (320, 180))
        if prev is not None:
            diffs.append(float(np.mean(np.abs(gray.astype(float) - prev.astype(float)))))
            times.append(f / fps)
        prev = gray
        f += 1
    cap.release()
    t_vid_peak = float(times[int(np.argmax(diffs))]) if diffs else 0.0
    t_offset = t_imu_peak - t_vid_peak
    print(f"Video shake at {t_vid_peak:.3f}s | IMU shake at {t_imu_peak:.3f}s -> recommended --t_offset {t_offset:.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "extract_calib":
        extract_calib(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "calib_imgs")
    elif cmd == "merge_imu":
        merge_imu(sys.argv[2])
    elif cmd == "find_sync":
        find_sync(sys.argv[2])