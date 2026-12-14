# Fisheye SfM with COLMAP (TUM VI room1)

Sparse Structure-from-Motion on **raw fisheye images, with no undistortion step** using COLMAP
(through `pycolmap` 4.2.1, CPU only), checked against motion-capture ground truth.

![trajectory](results/trajectory.png)
![keypoints](results/keypoints.png)

## Data

[TUM VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) `dataset-room1_512_16`, left camera (`cam0`):
512×512 grayscale fisheye (~190° FOV), calibrated with the equidistant (Kannala–Brandt) model.
40 frames are used: every 10th frame starting at frame 200, which covers about 20 s of handheld motion.
They are in [`results/images/`](results/images).

KITTI-360 was the first choice. Its fisheye download needs a registered account and is 355 GB, so this
repo uses TUM VI, which is public and has mocap ground truth for every frame.

## Method

- Camera model `OPENCV_FISHEYE`. In COLMAP this is the same Kannala–Brandt model as the TUM VI calibration, so the
  dataset intrinsics (`fx fy cx cy k1 k2 k3 k4`) are passed in unchanged and **held fixed** in bundle adjustment.
- SIFT features run directly on the distorted fisheye images, followed by exhaustive matching and incremental mapping.
- Evaluation: COLMAP camera centres are aligned to mocap camera centres with Umeyama Sim(3).
  The mocap measures the IMU (body) pose, which is converted to the camera with `T_cam_imu` from `camchain.yaml`.
  The error reported is the absolute trajectory error (ATE).

## Results ([`results/stats.json`](results/stats.json))

| metric | value |
|---|---|
| frames registered | **40 / 40** |
| 3D points | 1,544 |
| mean track length | 12.2 views |
| mean reprojection error | 0.44 px |
| GT path length covered | 14.46 m |
| **ATE RMSE (Sim3)** | **2.9 mm** |
| ATE max | 5.9 mm |

Outputs:
- `results/model/`: COLMAP text model (`cameras.txt`, `images.txt`, `points3D.txt`, `rigs.txt`, `frames.txt`)
- `results/points3D.ply`: sparse point cloud
- `results/trajectory.png`, `results/keypoints.png`: the figures above

## Reproduce

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
mkdir -p data_raw && curl -L https://cdn3.vision.in.tum.de/tumvi/exported/euroc/512_16/dataset-room1_512_16.tar | tar x -C data_raw --exclude='*/cam1/*'
python reconstruct.py --seq data_raw/dataset-room1_512_16 --out results --n 40 --start 200 --stride 10
python evaluate.py   --seq data_raw/dataset-room1_512_16 --out results
```

On a 16-thread CPU, feature extraction, matching and mapping take about 11 s in total.

## Credits

TUM VI: D. Schubert, T. Goll, N. Demmel, V. Usenko, J. Stückler, D. Cremers,
*The TUM VI Benchmark for Evaluating Visual-Inertial Odometry*, IROS 2018. Licensed CC BY 4.0.
COLMAP: J. L. Schönberger and J.-M. Frahm, *Structure-from-Motion Revisited*, CVPR 2016.
