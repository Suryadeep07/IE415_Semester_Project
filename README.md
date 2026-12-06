# Visual-Inertial SLAM with Fiducial Landmark Anchors (IE415)

Indoor visual-inertial SLAM pipeline combining monocular visual odometry (OpenCV), smartphone IMU gyroscope/accelerometer fusion, ArUco fiducial landmarks (`DICT_4X4_50`), GTSAM factor-graph optimization, and an interactive Streamlit interface.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start (Live Demo)
Launch the interactive web interface (supports both simulated demo and all 5 real-world datasets):
```bash
streamlit run app.py
```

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
