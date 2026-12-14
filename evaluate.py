"""Evaluate the COLMAP fisheye reconstruction against TUM VI mocap ground truth and make figures.

Usage:
    python evaluate.py --seq data_raw/dataset-room1_512_16 --out results
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
import yaml


def quat_wxyz_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def umeyama(src, dst):
    """Sim(3) s,R,t minimizing ||dst - (s R src + t)||."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    t = mu_d - s * R @ mu_s
    return s, R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    rec = pycolmap.Reconstruction(str(args.out / "model"))
    calib = yaml.safe_load((args.seq / "dso" / "camchain.yaml").read_text())["cam0"]
    T_cam_imu = np.array(calib["T_cam_imu"])
    T_imu_cam = np.linalg.inv(T_cam_imu)

    gt = np.loadtxt(args.seq / "mav0" / "mocap0" / "data.csv", delimiter=",", comments="#")
    gt_t = gt[:, 0]

    names, est_c, gt_c = [], [], []
    for img in sorted(rec.images.values(), key=lambda i: i.name):
        ts = int(Path(img.name).stem)
        k = np.argmin(np.abs(gt_t - ts))
        if abs(gt_t[k] - ts) > 5e6:  # >5 ms: no mocap sample
            continue
        T_w_imu = np.eye(4)
        T_w_imu[:3, :3] = quat_wxyz_to_R(gt[k, 4:8])
        T_w_imu[:3, 3] = gt[k, 1:4]
        gt_c.append((T_w_imu @ T_imu_cam)[:3, 3])
        est_c.append(img.projection_center())
        names.append(img.name)
    est_c, gt_c = np.array(est_c), np.array(gt_c)

    s, R, t = umeyama(est_c, gt_c)
    aligned = (s * (R @ est_c.T)).T + t
    err = np.linalg.norm(aligned - gt_c, axis=1)
    path_len = np.linalg.norm(np.diff(gt_c, axis=0), axis=1).sum()

    reproj = [p.error for p in rec.points3D.values()]
    track = [p.track.length() for p in rec.points3D.values()]
    stats = {
        "images_input": len(list((args.out / "images").glob("*.png"))),
        "images_registered": rec.num_reg_images(),
        "points3D": rec.num_points3D(),
        "mean_track_length": float(np.mean(track)),
        "mean_reprojection_error_px": float(np.mean(reproj)),
        "camera_model": rec.cameras[next(iter(rec.cameras))].model.name,
        "camera_params": [float(x) for x in rec.cameras[next(iter(rec.cameras))].params],
        "gt_frames_compared": len(names),
        "gt_path_length_m": float(path_len),
        "ate_rmse_m_sim3": float(np.sqrt(np.mean(err**2))),
        "ate_max_m_sim3": float(err.max()),
        "sim3_scale": float(s),
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    # --- Figure 1: trajectory vs GT + sparse cloud (aligned to mocap frame) ---
    pts = np.array([p.xyz for p in rec.points3D.values()])
    cols = np.array([p.color for p in rec.points3D.values()]) / 255.0
    pts_a = (s * (R @ pts.T)).T + t
    # drop far outliers for display
    keep = np.linalg.norm(pts_a - np.median(pts_a, 0), axis=1) < np.percentile(
        np.linalg.norm(pts_a - np.median(pts_a, 0), axis=1), 97)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (i, j, lab) in zip(axes, [(0, 1, ("x [m]", "y [m]")), (0, 2, ("x [m]", "z [m]"))]):
        ax.scatter(pts_a[keep, i], pts_a[keep, j], s=1.5, c=cols[keep], alpha=0.6, label="COLMAP points")
        ax.plot(gt_c[:, i], gt_c[:, j], "-", color="#4dabf7", lw=6, alpha=0.6, label="mocap GT camera centers")
        ax.plot(aligned[:, i], aligned[:, j], "-o", color="#d6336c", ms=3, lw=1.2, label="COLMAP camera centers (Sim3-aligned)")
        ax.set_xlabel(lab[0]); ax.set_ylabel(lab[1]); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    axes[0].set_title("Top view"); axes[1].set_title("Side view")
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(f"TUM VI room1, {stats['images_registered']}/{stats['images_input']} fisheye frames registered, "
                 f"ATE RMSE {stats['ate_rmse_m_sim3']*100:.1f} cm over {path_len:.2f} m")
    fig.tight_layout()
    fig.savefig(args.out / "trajectory.png", dpi=130)

    # --- Figure 2: raw fisheye frames with triangulated keypoints ---
    imgs = sorted(rec.images.values(), key=lambda i: i.name)
    pick = [imgs[k] for k in np.linspace(0, len(imgs) - 1, 4).astype(int)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, img in zip(axes, pick):
        im = cv2.imread(str(args.out / "images" / img.name), cv2.IMREAD_GRAYSCALE)
        ax.imshow(im, cmap="gray")
        xy = np.array([p2d.xy for p2d in img.points2D if p2d.has_point3D()])
        tl = np.array([rec.points3D[p2d.point3D_id].track.length() for p2d in img.points2D if p2d.has_point3D()])
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=tl, s=6, cmap="viridis", vmin=2, vmax=np.percentile(track, 95))
        ax.set_title(f"{img.name}\n{len(xy)} triangulated keypoints", fontsize=9)
        ax.axis("off")
    fig.colorbar(sc, ax=axes, shrink=0.8, label="track length (#views)")
    fig.savefig(args.out / "keypoints.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
