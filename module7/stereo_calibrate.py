"""
================================================================================
 Computer vision, Module 7
 optional stereo calibration for video.
================================================================================
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

from stereo_core import load_intrinsics


def corners(path, pattern, max_dim):
    img = cv2.imread(path)
    if img is None:
        return None, None
    h, w = img.shape[:2]
    s = min(1.0, max_dim / max(h, w))
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCorners(g, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None, (g.shape[1], g.shape[0])
    c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
    return c, (g.shape[1], g.shape[0])


def main():
    ap = argparse.ArgumentParser(description="Stereo calibration with fixed Module 2 intrinsics")
    ap.add_argument("--left", required=True, help='glob for left images, e.g. "pairs/L_*.jpg"')
    ap.add_argument("--right", required=True, help='glob for right images, e.g. "pairs/R_*.jpg"')
    ap.add_argument("--intrinsics", default="../module2/camera_calibration.npz")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square_size", type=float, default=24.0, help="mm")
    ap.add_argument("--max_dim", type=int, default=2400, help="working resolution (must match stereo_measure.py)")
    ap.add_argument("--out", default="stereo_calibration.npz")
    a = ap.parse_args()

    L = sorted(glob.glob(a.left))
    R = sorted(glob.glob(a.right))
    if len(L) != len(R) or len(L) < 3:
        sys.exit(f"Need the same number (>=3) of left and right images; got {len(L)} and {len(R)}.")

    pattern = (a.cols, a.rows)
    objp = np.zeros((a.cols * a.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square_size

    obj, ptsL, ptsR, size, used = [], [], [], None, []
    for l, r in zip(L, R):
        cl, sl = corners(l, pattern, a.max_dim)
        cr, sr = corners(r, pattern, a.max_dim)
        size = size or sl
        if cl is None or cr is None:
            print(f"  [skip] board not found in both: {os.path.basename(l)}, {os.path.basename(r)}")
            continue
        obj.append(objp)
        ptsL.append(cl)
        ptsR.append(cr)
        used.append((os.path.basename(l), os.path.basename(r)))
        print(f"  [ok]   {os.path.basename(l)} + {os.path.basename(r)}")
    if len(obj) < 3:
        sys.exit("The chessboard was found in fewer than 3 pairs.")

    K, D, calib_size = load_intrinsics(a.intrinsics, size)
    rms, K1, D1, K2, D2, Rm, T, E, F = cv2.stereoCalibrate(
        obj, ptsL, ptsR, K.copy(), D.copy(), K.copy(), D.copy(), size,
        flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    B = float(np.linalg.norm(T))
    C2 = (-Rm.T @ T).ravel()
    ang = float(np.degrees(np.linalg.norm(cv2.Rodrigues(Rm)[0])))

    np.savez(a.out, camera_matrix=K, dist_coeffs=D, R=Rm, T=T, E=E, F=F,
             baseline_mm=B, image_size=np.array(size), rms=rms)

    lines = [
        "Stereo Calibration Report", "=========================",
        f"Pairs used: {len(obj)} / {len(L)}",
        f"Working image size: {size[0]} x {size[1]} px (K scaled from {calib_size})",
        f"RMS reprojection error: {rms:.4f} px", "",
        "K (fixed, from Module 2, scaled):", str(K), "",
        "R (left -> right):", str(Rm), f"rotation angle = {ang:.3f} deg", "",
        f"T (mm) = {T.ravel()}",
        f"Baseline |T| = {B:.2f} mm",
        f"Right camera centre in left-camera coords = {C2} mm", "",
        "E = [T]x R:", str(E), "", "F = K^-T E K^-1:", str(F), "",
        "Pairs:"] + [f"  {l}  {r}" for l, r in used]
    with open(os.path.splitext(a.out)[0] + "_report.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if C2[0] < 0:
        print("\nWARNING: the 'right' camera is to the LEFT of the 'left' camera. Swap --left and --right.")


if __name__ == "__main__":
    main()
