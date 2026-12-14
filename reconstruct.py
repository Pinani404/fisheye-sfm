"""Sparse SfM on raw fisheye images with COLMAP (via pycolmap), no undistortion.

Uses the TUM VI "room1" sequence (512x512 fisheye, Kannala-Brandt / equidistant model).
COLMAP's OPENCV_FISHEYE camera model is the same Kannala-Brandt model, so the
calibrated intrinsics from the dataset are used directly and kept fixed.

Usage:
    python reconstruct.py --seq data_raw/dataset-room1_512_16 --out results --n 30 --stride 20
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pycolmap

def load_calib(seq: Path):
    import yaml

    camchain = seq / "dso" / "camchain.yaml"
    c = yaml.safe_load(camchain.read_text())["cam0"]
    assert c["camera_model"] == "pinhole" and c["distortion_model"] == "equidistant", c
    fu, fv, cu, cv = c["intrinsics"]
    k1, k2, k3, k4 = c["distortion_coeffs"]
    w, h = c["resolution"]
    T_cam_imu = np.array(c["T_cam_imu"])
    return (w, h), [fu, fv, cu, cv, k1, k2, k3, k4], T_cam_imu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--n", type=int, default=30, help="number of frames")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=20, help="take every k-th frame (20 Hz cam)")
    args = ap.parse_args()

    (w, h), params, _ = load_calib(args.seq)
    print("cam0 OPENCV_FISHEYE params:", params)

    src = sorted((args.seq / "mav0" / "cam0" / "data").glob("*.png"))
    picked = src[args.start : args.start + args.n * args.stride : args.stride]
    img_dir = args.out / "images"
    shutil.rmtree(args.out, ignore_errors=True)
    img_dir.mkdir(parents=True)
    for p in picked:
        shutil.copy(p, img_dir / p.name)
    print(f"selected {len(picked)} frames from {len(src)}")

    db = args.out / "database.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV_FISHEYE"
    reader.camera_params = ",".join(f"{x:.10g}" for x in params)
    pycolmap.extract_features(
        db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
        device=pycolmap.Device.cpu,
    )
    pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)

    opts = pycolmap.IncrementalPipelineOptions()
    # Intrinsics come from a proper calibration; don't let BA drift them.
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    sparse = args.out / "sparse"
    sparse.mkdir()
    recs = pycolmap.incremental_mapping(db, img_dir, sparse, options=opts)
    if not recs:
        raise SystemExit("reconstruction failed")
    best_id = max(recs, key=lambda i: recs[i].num_reg_images())
    rec = recs[best_id]
    print(rec.summary())

    final = args.out / "model"
    final.mkdir()
    rec.write_text(str(final))
    rec.export_PLY(str(args.out / "points3D.ply"))


if __name__ == "__main__":
    main()
