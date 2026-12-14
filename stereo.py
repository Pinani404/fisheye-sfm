"""Reconstruct cam0 + cam1 fisheye frames jointly and compare the recovered stereo
extrinsics (cam0 -> cam1) with the Kalibr calibration in dso/camchain.yaml.

Every image gets a free 6-DoF pose: no rig constraint is used, so the relative pose
between the two cameras comes purely from SfM. Each camera keeps its own calibrated
OPENCV_FISHEYE intrinsics, held fixed.

Monocular SfM has no metric scale, so the baseline length is put in metres with the
Sim(3) scale that aligns the cam0 centres to motion-capture ground truth. The
rotation and the baseline direction do not depend on scale.

Usage:
    python stereo.py --seq data_raw/dataset-room1_512_16 --out results_stereo --n 40 --start 200 --stride 10
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
import yaml

from evaluate import quat_wxyz_to_R, umeyama


def fisheye_params(c):
    assert c["camera_model"] == "pinhole" and c["distortion_model"] == "equidistant", c
    return list(c["intrinsics"]) + list(c["distortion_coeffs"])


def rot_angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def angle_between_deg(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def to_mat(rigid):
    T = np.eye(4)
    T[:3, :4] = rigid.matrix()
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results_stereo"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--start", type=int, default=200)
    ap.add_argument("--stride", type=int, default=10)
    args = ap.parse_args()

    chain = yaml.safe_load((args.seq / "dso" / "camchain.yaml").read_text())
    T_c1_c0_calib = np.array(chain["cam1"]["T_cn_cnm1"])
    T_cam0_imu = np.array(chain["cam0"]["T_cam_imu"])

    shutil.rmtree(args.out, ignore_errors=True)
    img_dir = args.out / "images"
    names = {}
    for cam in ("cam0", "cam1"):
        src = sorted((args.seq / "mav0" / cam / "data").glob("*.png"))
        picked = src[args.start : args.start + args.n * args.stride : args.stride]
        (img_dir / cam).mkdir(parents=True)
        for p in picked:
            shutil.copy(p, img_dir / cam / p.name)
        names[cam] = [f"{cam}/{p.name}" for p in picked]

    db = args.out / "database.db"
    for cam in ("cam0", "cam1"):
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "OPENCV_FISHEYE"
        reader.camera_params = ",".join(f"{x:.12g}" for x in fisheye_params(chain[cam]))
        pycolmap.extract_features(db, img_dir, image_names=names[cam],
                                  camera_mode=pycolmap.CameraMode.SINGLE,
                                  reader_options=reader, device=pycolmap.Device.cpu)
    pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)

    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    (args.out / "sparse").mkdir()
    recs = pycolmap.incremental_mapping(db, img_dir, args.out / "sparse", options=opts)
    rec = recs[max(recs, key=lambda i: recs[i].num_reg_images())]
    print(rec.summary())
    assert rec.num_cameras() == 2, "expected one camera per sensor"
    (args.out / "model").mkdir()
    rec.write_text(str(args.out / "model"))
    rec.export_PLY(str(args.out / "points3D.ply"))

    by_name = {img.name: img for img in rec.images.values()}

    # --- metric scale from mocap (cam0 centres) ---
    gt = np.loadtxt(args.seq / "mav0" / "mocap0" / "data.csv", delimiter=",", comments="#")
    est_c, gt_c = [], []
    for n in names["cam0"]:
        if n not in by_name:
            continue
        ts = int(Path(n).stem)
        k = np.argmin(np.abs(gt[:, 0] - ts))
        if abs(gt[k, 0] - ts) > 5e6:
            continue
        T_w_imu = np.eye(4)
        T_w_imu[:3, :3] = quat_wxyz_to_R(gt[k, 4:8])
        T_w_imu[:3, 3] = gt[k, 1:4]
        gt_c.append((T_w_imu @ np.linalg.inv(T_cam0_imu))[:3, 3])
        est_c.append(by_name[n].projection_center())
    s, R_a, t_a = umeyama(np.array(est_c), np.array(gt_c))
    aligned = (s * (R_a @ np.array(est_c).T)).T + t_a
    ate = float(np.sqrt(np.mean(np.sum((aligned - np.array(gt_c)) ** 2, 1))))

    # --- per-frame relative pose cam0 -> cam1 ---
    R_cal, t_cal = T_c1_c0_calib[:3, :3], T_c1_c0_calib[:3, 3]
    rows = []
    for n0, n1 in zip(names["cam0"], names["cam1"]):
        if n0 not in by_name or n1 not in by_name:
            continue
        T0 = to_mat(by_name[n0].cam_from_world())
        T1 = to_mat(by_name[n1].cam_from_world())
        T = T1 @ np.linalg.inv(T0)  # T_c1_c0, translation in SfM units
        R, t = T[:3, :3], T[:3, 3]
        rows.append({
            "frame": Path(n0).stem,
            "rot_err_deg": float(rot_angle_deg(R_cal.T @ R)),
            "t_dir_err_deg": float(angle_between_deg(t, t_cal)),
            "baseline_m": float(s * np.linalg.norm(t)),
            "R": R, "t_metric": s * t,
        })

    # mean relative pose: chordal L2 rotation mean (projected SVD) + mean translation
    U, _, Vt = np.linalg.svd(sum(r["R"] for r in rows))
    R_mean = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    t_mean = np.mean([r["t_metric"] for r in rows], 0)

    rot_err = np.array([r["rot_err_deg"] for r in rows])
    dir_err = np.array([r["t_dir_err_deg"] for r in rows])
    base = np.array([r["baseline_m"] for r in rows])
    calib_base = float(np.linalg.norm(t_cal))
    euler_cal = np.degrees(np.array(rot_to_rpy(R_cal)))
    euler_est = np.degrees(np.array(rot_to_rpy(R_mean)))

    stats = {
        "images_input": 2 * args.n,
        "images_registered": rec.num_reg_images(),
        "stereo_pairs_compared": len(rows),
        "points3D": rec.num_points3D(),
        "mean_reprojection_error_px": float(np.mean([p.error for p in rec.points3D.values()])),
        "cam0_ate_rmse_m_sim3": ate,
        "sim3_scale_from_mocap": float(s),
        "calibrated": {
            "baseline_m": calib_base,
            "t_c1_c0_m": t_cal.tolist(),
            "rotation_angle_deg": float(rot_angle_deg(R_cal)),
            "rpy_deg": euler_cal.tolist(),
        },
        "estimated_mean": {
            "baseline_m": float(np.linalg.norm(t_mean)),
            "t_c1_c0_m": t_mean.tolist(),
            "rotation_angle_deg": float(rot_angle_deg(R_mean)),
            "rpy_deg": euler_est.tolist(),
        },
        "mean_pose_error": {
            "rotation_deg": float(rot_angle_deg(R_cal.T @ R_mean)),
            "t_direction_deg": float(angle_between_deg(t_mean, t_cal)),
            "baseline_mm": float(1000 * (np.linalg.norm(t_mean) - calib_base)),
            "translation_mm": float(1000 * np.linalg.norm(t_mean - t_cal)),
        },
        "per_frame": {
            "rotation_err_deg_median": float(np.median(rot_err)),
            "rotation_err_deg_max": float(rot_err.max()),
            "t_direction_err_deg_median": float(np.median(dir_err)),
            "t_direction_err_deg_max": float(dir_err.max()),
            "baseline_m_median": float(np.median(base)),
            "baseline_m_std": float(base.std()),
        },
    }
    (args.out / "stereo_stats.json").write_text(json.dumps(stats, indent=2))
    with open(args.out / "per_frame.csv", "w") as f:
        f.write("frame,rot_err_deg,t_dir_err_deg,baseline_m\n")
        for r in rows:
            f.write(f"{r['frame']},{r['rot_err_deg']:.5f},{r['t_dir_err_deg']:.5f},{r['baseline_m']:.6f}\n")
    print(json.dumps(stats, indent=2))

    # --- figure ---
    x = np.arange(len(rows))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(x, rot_err, "o-", ms=3, color="#d6336c")
    ax[0].set_title("Rotation error vs calibration [deg]")
    ax[1].plot(x, dir_err, "o-", ms=3, color="#d6336c")
    ax[1].set_title("Baseline direction error [deg]")
    ax[2].plot(x, base * 100, "o-", ms=3, color="#d6336c", label="SfM (mocap scale)")
    ax[2].axhline(calib_base * 100, color="#4dabf7", lw=3, alpha=0.8, label=f"calibrated {calib_base*100:.2f} cm")
    ax[2].set_title("Baseline length [cm]")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.set_xlabel("stereo pair"); a.grid(alpha=0.3)
    e = stats["mean_pose_error"]
    fig.suptitle(f"cam0→cam1 from free SfM vs Kalibr ({len(rows)} pairs): mean pose off by "
                 f"{e['rotation_deg']:.3f}° rotation, {e['translation_mm']:.1f} mm translation")
    fig.tight_layout()
    fig.savefig(args.out / "stereo_extrinsics.png", dpi=120)


def rot_to_rpy(R):
    """ZYX Euler angles (roll, pitch, yaw) in radians."""
    return (np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0]))


if __name__ == "__main__":
    main()
