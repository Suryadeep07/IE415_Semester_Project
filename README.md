# Visual-Inertial SLAM with Fiducial Landmark Anchors (IE415)

Indoor visual-inertial SLAM pipeline combining monocular visual odometry (OpenCV), smartphone IMU gyroscope/accelerometer fusion, ArUco fiducial landmarks (`DICT_4X4_50`), GTSAM factor-graph optimization, and an interactive Streamlit interface.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start (Live Demo)
Launch the interactive web interface (supports both the simulated demo and all 5 real-world datasets):
```bash
streamlit run app.py
```

## Dataset & Metadata
All five real-world experiments (`data/exp1_simple`, `data/exp2_loss`, `data/exp3_loop`, `data/exp4_reloc`, and `data/exp5_difficult`) are included in the repository with full calibration, ground-truth measurements, raw ~100 Hz IMU streams (0 gaps > 50 ms), and cached visual/ArUco outputs so every run reproduces live in seconds:

- **`calib.npz`**: Calibrated camera intrinsic matrix (`K`), distortion coefficients (`dist`), image size, and reprojection RMS error.
- **`meta.json`**: ArUco dictionary (`DICT_4X4_50`) and physical marker side length (m).
- **`tape.json`**: Surveyed tape-measured distances between adjacent markers (ground truth).
- **`Metadata.csv`, `Gyroscope.csv`, `TotalAcceleration.csv`, `imu.csv`**: Raw Sensor Logger device metadata and merged ~100 Hz IMU streams.
- **`markers.json`, `odom.npz`, `preview.jpg`**: Extracted ArUco PnP poses, cached monocular VO odometry, and sample detection preview.

> **Note on raw videos:** Raw `video.mp4` and `annotated.mp4` files are excluded from Git due to repository size limits. Full preprocessing from raw video can be reproduced by placing `video.mp4` in the dataset folder and running `prep_phone_data.py merge_imu`, `prep_phone_data.py find_sync`, `extract_markers.py`, and `run_real.py ... --recompute`.

### Per-Experiment Synchronization Parameters
| Experiment | Folder | `--t_offset` (s) | `--start_s` (s) | Mode / Flags |
| :--- | :--- | :---: | :---: | :--- |
| Exp 1: Simple L-Path | `data/exp1_simple` | `2.639` | `4.0` | Open-loop |
| Exp 2: Marker-Loss | `data/exp2_loss` | `2.549` | `5.0` | Open-loop |
| Exp 3: Closed-Loop | `data/exp3_loop` | `5.647` | `2.0` | `--closed` (builds master map) |
| Exp 4: Relocalization | `data/exp4_reloc` | `3.619` | `4.0` | `--map results/exp3_loop/marker_map.json` |
| Exp 5: Difficult Loop | `data/exp5_difficult` | `0.687` | `4.5` | `--closed` |

## Reproducing Real-World Experiments (Cached Odometry & Detections)
```bash
python run_real.py data/exp1_simple --t_offset 2.639 --start_s 4.0 --out results/exp1_simple
python run_real.py data/exp2_loss --t_offset 2.549 --start_s 5.0 --out results/exp2_loss
python run_real.py data/exp3_loop --t_offset 5.647 --start_s 2.0 --closed --out results/exp3_loop
python run_real.py data/exp4_reloc --t_offset 3.619 --start_s 4.0 --map results/exp3_loop/marker_map.json --out results/exp4_reloc
python run_real.py data/exp5_difficult --t_offset 0.687 --start_s 4.5 --closed --out results/exp5_difficult
```

## Reproducing Simulated Benchmarks
```bash
python run_pipeline.py
```
