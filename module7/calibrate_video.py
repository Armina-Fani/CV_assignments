"""
================================================================================
Computer Vision, Module 7 
optional calibration of video.
================================================================================
"""

import argparse
import json
import sys

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description="Calibrate the phone's video mode from a chessboard video")
    ap.add_argument("--video", required=True)
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square_size", type=float, default=24.0, help="mm")
    ap.add_argument("--every", type=int, default=10, help="test every Nth frame")
    ap.add_argument("--max_frames", type=int, default=40, help="frames used for calibration")
    ap.add_argument("--out", default="video_calibration")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open {a.video}")
    pattern = (a.cols, a.rows)
    objp = np.zeros((a.cols * a.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square_size
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    found, size, idx = [], None, -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % a.every:
            continue
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (g.shape[1], g.shape[0])
        # detect on a half-size copy (fast), refine at full size
        sm = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        okc, c = cv2.findChessboardCorners(sm, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH +
                                           cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)
        if not okc:
            continue
        c = cv2.cornerSubPix(g, c * 2.0, (11, 11), (-1, -1), crit)
        sharp = cv2.Laplacian(g, cv2.CV_64F).var()
        found.append((idx, c, sharp))
        print(f"  [ok] frame {idx}")
    cap.release()
    if len(found) < 8:
        sys.exit(f"Chessboard found in only {len(found)} frames; film it longer/closer.")

    # keep the sharpest frames, spread over the whole video
    found.sort(key=lambda f: f[0])
    chunks = np.array_split(np.arange(len(found)), min(a.max_frames, len(found)))
    chosen = [found[max(ch, key=lambda i: found[i][2])] for ch in chunks if len(ch)]
    obj = [objp] * len(chosen)
    img = [c for _, c, _ in chosen]

    rms, K, D, rv, tv = cv2.calibrateCamera(obj, img, size, None, None)
    errs = []
    for o, i, r, t in zip(obj, img, rv, tv):
        p, _ = cv2.projectPoints(o, r, t, K, D)
        errs.append(float(np.mean(np.linalg.norm(p.reshape(-1, 2) - i.reshape(-1, 2), axis=1))))
    mean_err = float(np.mean(errs))

    np.savez(a.out + ".npz", camera_matrix=K, dist_coeffs=D, image_size=np.array(size),
             mean_reprojection_error=mean_err, per_image_errors=np.array(errs))
    info = {"width": size[0], "height": size[1], "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2],
            "cy": K[1, 2], "dist": D.ravel().tolist(), "mean_reprojection_error_px": mean_err,
            "frames_used": len(chosen)}
    with open(a.out + ".json", "w") as f:
        json.dump(info, f, indent=2)
    rep = [
        "Video Calibration Report", "========================",
        f"Video: {a.video}", f"Frame size: {size[0]} x {size[1]} px",
        f"Frames with the board: {len(found)}, used: {len(chosen)}", "",
        "K:", str(K), "", f"Distortion (k1,k2,p1,p2,k3): {D.ravel()}", "",
        f"Mean reprojection error: {mean_err:.4f} px", "",
        f"Horizontal field of view: {np.degrees(2 * np.arctan(size[0] / (2 * K[0, 0]))):.1f} deg",
        f"Vertical field of view:   {np.degrees(2 * np.arctan(size[1] / (2 * K[1, 1]))):.1f} deg",
    ]
    with open(a.out + "_report.txt", "w") as f:
        f.write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
