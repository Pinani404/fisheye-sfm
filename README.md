# Fisheye SfM with COLMAP (TUM VI room1)

Sparse Structure-from-Motion on **raw fisheye images, with no undistortion step** using COLMAP
(through `pycolmap` 4.2.1, CPU only), checked against motion-capture ground truth.

![trajectory](results/trajectory.png)
![keypoints](results/keypoints.png)

## Data

[TUM VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) `dataset-room1_512_16`, left camera (`cam0`):
512×512 grayscale fisheye (~190° FOV), calibrated with the equidistant (Kannala–Brandt) model.
40 frames are used: every 10th frame starting at frame 200, which covers about 20 s of handheld motion.
They are in [`results/images/`](results/images). The stereo run also uses the matching `cam1` frames.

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

## Stereo: recovering the cam0 → cam1 extrinsics

[`stereo.py`](stereo.py) reconstructs the same 40 time stamps from **both** fisheye cameras (80 images) in one model.
Each camera keeps its own fixed calibrated intrinsics. **No rig constraint** is used: every image gets a free 6-DoF pose.
For each stereo pair, the relative pose `T_c1_c0 = T_c1_w · T_c0_w⁻¹` is computed and compared with Kalibr's `T_cn_cnm1`
in `dso/camchain.yaml`. COLMAP's scale is arbitrary, so the baseline is converted to metres with the Sim(3) scale
from aligning cam0 to mocap. Rotation and baseline direction need no scale.

![stereo extrinsics](results_stereo/stereo_extrinsics.png)

| | calibrated (Kalibr) | SfM, mean of 40 pairs | difference |
|---|---|---|---|
| translation `t_c1_c0` [mm] | (−101.06, −1.98, −1.18) | (−101.30, −3.18, −1.00) | 1.2 mm |
| baseline length | 101.09 mm | 101.35 mm | +0.27 mm |
| rotation (roll, pitch, yaw) [°] | (2.688, −0.040, 0.045) | (2.709, −0.042, 0.032) | **0.025°** |
| baseline direction | | | 0.69° |

Per pair, the median rotation error is 0.044° (max 0.24°), the median baseline-direction error is 0.96° (max 3.8°),
and the baseline is 101.5 ± 1.3 mm. All 80/80 images register, with a mean reprojection error of 0.50 px.
Per-frame numbers are in [`results_stereo/per_frame.csv`](results_stereo/per_frame.csv) and the summary in
[`results_stereo/stereo_stats.json`](results_stereo/stereo_stats.json).

Caveats:
- The baseline *length* is not independent of ground truth, because its scale comes from mocap.
- The 1.2 mm translation difference is almost entirely along y (−1.2 mm), perpendicular to the ~10 cm x-baseline.
  That is why it shows up as a 0.69° direction error, while the length differs by only 0.27 mm.

## Reproduce

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
mkdir -p data_raw && curl -L https://cdn3.vision.in.tum.de/tumvi/exported/euroc/512_16/dataset-room1_512_16.tar | tar x -C data_raw
python reconstruct.py --seq data_raw/dataset-room1_512_16 --out results --n 40 --start 200 --stride 10
python evaluate.py   --seq data_raw/dataset-room1_512_16 --out results
python stereo.py     --seq data_raw/dataset-room1_512_16 --out results_stereo
```

On a 16-thread CPU, feature extraction, matching and mapping take about 11 s in total.

## Credits

TUM VI: D. Schubert, T. Goll, N. Demmel, V. Usenko, J. Stückler, D. Cremers,
*The TUM VI Benchmark for Evaluating Visual-Inertial Odometry*, IROS 2018. Licensed CC BY 4.0.
COLMAP: J. L. Schönberger and J.-M. Frahm, *Structure-from-Motion Revisited*, CVPR 2016.
