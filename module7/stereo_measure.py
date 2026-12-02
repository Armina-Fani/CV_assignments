"""
================================================================================
Computer Vision, Module 7 

README:
-------------------------------------------------------------------------
Re-implements the Module 2 object-size method, but instead of measuring
the camera-to-object distance Z with a tape, Z is estimated from a stereo
pair (Z = f B / d) and then used in the same perspective equations
X = (u - cx) Z / f,  Y = (v - cy) Z / f.

    rectangle: click the 4 corners in order (start top-left, go clockwise) -> width (edges 1-2 and 3-4) and height/length (edges 2-3, 4-1)
    circle: click 3+ points on the rim (6-8 is best), or the 2 ends of a diameter -> diameter
    polygon: click every vertex in order -> every edge length, perimeter, area

HOW TO USE:
   python stereo_measure.py --left book_L.jpg --right book_R.jpg --shape rectangle --baseline_mm 150 --calib ../module2/camera_calibration.npz --true 160x235 --name book
   1. A window shows the left photo: click the points, press ENTER (u = undo).
   2. A window shows the automatic matches in the right photo: ENTER = accept, m = click them yourself in the same order.
   Results go to stereo_output/<name>/.

 OUTPUT:
   measured.jpg         left photo with the shape and every length in mm
   rectified_pair.jpg   rectified left|right with horizontal epipolar lines
   depth_map.png        dense depth map Z = f B / d (SGBM)
   result.json          every intermediate value
   worked_example.txt   the calculation for point 1 written out
================================================================================
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np

import stereo_core as sc

RECT_LABELS = ["top-left", "top-right", "bottom-right", "bottom-left"]


def parse_points(s):
    if not s:
        return None
    return np.float64([[float(v) for v in p.split(",")] for p in s.strip().split(";") if p.strip()])


def parse_true(shape, s):
    if s is None or str(s).strip() == "":
        return None
    s = str(s).strip().lower()
    if shape == "rectangle":
        w, h = s.replace("×", "x").split("x")
        return {"width_mm": float(w), "height_mm": float(h)}
    if shape == "circle":
        return {"diameter_mm": float(s)}
    vals = [float(v) for v in s.split(";")]
    n = len(vals)
    return {f"edge_{i + 1}-{(i + 1) % n + 1}_mm": v for i, v in enumerate(vals)}


def setup_stereo(imgL, imgR, args, baseline_mm):
    """Returns (RectifiedPair, d_range, info dict)."""
    size = (imgL.shape[1], imgL.shape[0])
    info = {}
    ptsL, ptsR = sc.match_features(imgL, imgR)
    info["sift_matches"] = int(len(ptsL))

    if args.stereo_calib:
        data = np.load(args.stereo_calib)
        K = sc.scale_K(data["camera_matrix"], tuple(int(v) for v in data["image_size"]), size)
        D = data["dist_coeffs"].ravel()
        R = data["R"]
        T = data["T"].ravel()
        inl = np.ones(len(ptsL), bool)
        info["pose_method"] = "stereo_calibrate.py (chessboard pairs)"
    else:
        if baseline_mm is None or baseline_mm <= 0:
            raise ValueError("Give --baseline_mm (or --stereo_calib).")
        K, D, _ = sc.load_intrinsics(args.calib, size)
        if args.parallel:
            R = np.eye(3)
            T = np.array([-baseline_mm, 0.0, 0.0])
            inl = np.ones(len(ptsL), bool)
            info["pose_method"] = "ideal sideways slide (R = I, T = [-B, 0, 0])"
        else:
            R, t, inl, n_in, E = sc.pose_from_essential(ptsL, ptsR, K, D)
            T = baseline_mm * t
            info["pose_method"] = "essential matrix (calibrated) + measured baseline"
            info["essential_inliers"] = n_in
            info["E"] = E
            info["t_unit"] = t
    C2 = sc.camera2_centre(R, T)
    if C2[0] < 0:
        raise RuntimeError("The --right photo was taken to the LEFT of the --left photo. Swap them.")
    rp = sc.RectifiedPair(imgL, imgR, K, D, R, T)
    dmin, dmax, row_err = sc.disparity_range_from_matches(rp, ptsL, ptsR, inl)
    info.update({
        "K": K, "dist": D, "R": R, "T_mm": T,
        "rotation_deg": float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))),
        "right_camera_centre_mm": C2,
        "rectified_f_px": rp.f, "rectified_cx": rp.cx, "rectified_cy": rp.cy,
        "baseline_mm": rp.B, "disparity_search_px": [dmin, dmax],
        "median_row_error_after_rectification_px": row_err,
    })
    return rp, (dmin, dmax), info


def measure_pair(left, right, shape, args, baseline_mm=None, points=None, points_right=None,
                 true=None, name="measurement", interactive=True):
    out_dir = sc.ensure_dir(os.path.join(args.out_dir, name))
    imgL, s = sc.load_image(left, args.max_dim)
    imgR, s2 = sc.load_image(right, args.max_dim)
    if imgL.shape != imgR.shape:
        raise ValueError("Left and right photos must have the same size and orientation.")

    rp, d_range, info = setup_stereo(imgL, imgR, args, baseline_mm)
    print(f"  pose: {info['pose_method']}; rotation {info['rotation_deg']:.2f} deg; "
          f"B = {rp.B:.1f} mm; f_rect = {rp.f:.1f} px; disparity search {d_range[0]:.0f}-{d_range[1]:.0f} px")

    #points in the left image 
    if points is not None:
        ptsL = points * s
    else:
        labels = RECT_LABELS if shape == "rectangle" else None
        n = 4 if shape == "rectangle" else None
        ptsL = sc.collect_points(imgL, f"{name}: click points on the LEFT photo, ENTER when done",
                                 min_pts=4 if shape == "rectangle" else (2 if shape == "circle" else 3),
                                 max_pts=n, labels=labels)
        if ptsL is None:
            return None

    ptsR_manual = points_right * s if points_right is not None else None
    rows = sc.triangulate_clicks(rp, ptsL, d_range, ptsR_manual)
    if interactive and ptsR_manual is None:
        auto_R = np.float64([r["right_px"] if r.get("ok") else [np.nan, np.nan] for r in rows])
        if not sc.confirm_matches(imgR, auto_R, f"{name}: automatic matches in the RIGHT photo"):
            ptsR_manual = sc.collect_points(imgR, f"{name}: click the SAME points on the RIGHT photo",
                                            min_pts=len(ptsL), max_pts=len(ptsL))
            rows = sc.triangulate_clicks(rp, ptsL, d_range, ptsR_manual)

    bad = [r["index"] for r in rows if not r.get("ok")]
    if bad:
        raise RuntimeError(f"No valid match for point(s) {bad}. Re-run and press 'm' to click them yourself.")
    plane = None
    if not args.no_plane and shape in ("circle", "polygon", "rectangle"):
        rows, plane = sc.snap_to_plane(rp, rows)
        if plane:
            print(f"  object plane from {plane['source']}; clicked points placed on it")
    P = np.float64([[r["X_mm"], r["Y_mm"], r["Z_mm"]] for r in rows])
    result = sc.measure_shape(P, shape)

    #errors against ground truth
    errors = []
    if true:
        for k, tv in true.items():
            if k in result["dimensions"]:
                ev = result["dimensions"][k]
                errors.append({"dimension": k, "true_mm": tv, "estimated_mm": ev,
                               "error_mm": ev - tv, "abs_error_mm": abs(ev - tv),
                               "pct_error": 100 * abs(ev - tv) / tv})

    #outputs
    vis = sc.draw_measurement(imgL, ptsL, result, P, rp)
    cv2.imwrite(os.path.join(out_dir, "measured.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(out_dir, "rectified_pair.jpg"), sc.draw_rectified_pair(rp, rows),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    try:
        sc.depth_map_figure(rp, d_range, os.path.join(out_dir, "depth_map.png"))
    except Exception as e:                                # depth map is only an illustration
        print(f"  (depth map skipped: {e})")

    full = {"name": name, "left": left, "right": right, "working_scale": s,
            "stereo": info, "object_plane": plane, "points": rows, "measurement": result, "errors": errors,
            "mean_Z_mm": float(P[:, 2].mean())}
    sc.save_json(full, os.path.join(out_dir, "result.json"))
    write_worked_example(full, rp, os.path.join(out_dir, "worked_example.txt"))

    print(f"  mean depth Z = {full['mean_Z_mm']:.1f} mm")
    for k, v in result["dimensions"].items():
        print(f"  {k}: {v:.1f} mm")
    for e in errors:
        print(f"  error {e['dimension']}: {e['error_mm']:+.1f} mm ({e['pct_error']:.2f} %)")
    print(f"  saved to {out_dir}/")
    return full


def write_worked_example(full, rp, path):
    p = full["points"][0]
    q = full["points"][1]
    st = full["stereo"]
    L = []
    L.append(f"Worked example: {full['name']}  ({full['measurement']['shape']})")
    L.append("=" * 60)
    L.append(f"Pose method: {st['pose_method']}")
    L.append(f"Rotation between the two photos: {st['rotation_deg']:.3f} deg")
    L.append(f"T (mm) = {np.round(st['T_mm'], 3).tolist()}")
    L.append("")
    L.append("After rectification (both views share one K, rows aligned):")
    L.append(f"  f  = {rp.f:.3f} px,  cx = {rp.cx:.3f} px,  cy = {rp.cy:.3f} px,  B = {rp.B:.3f} mm")
    L.append("")
    for r in (p, q):
        xl, yl = r["rect_left"]
        xr, yr = r["rect_right"]
        d = r["disparity_px"]
        L.append(f"Point {r['index']} (match: {r['source']}, NCC = {r['ncc']:.3f})")
        L.append(f"  left  (rectified) = ({xl:.2f}, {yl:.2f}) px")
        L.append(f"  right (rectified) = ({xr:.2f}, {yr:.2f}) px   row difference {yr - yl:+.2f} px")
        L.append(f"  d = xL - xR = {xl:.2f} - {xr:.2f} = {d:.3f} px")
        L.append(f"  Z = f B / d = {rp.f:.3f} * {rp.B:.3f} / {d:.3f} = {r['Z_mm']:.2f} mm")
        L.append(f"  X = (xL - cx) Z / f = ({xl:.2f} - {rp.cx:.2f}) * {r['Z_mm']:.2f} / {rp.f:.3f} = {r['X_mm']:.2f} mm")
        L.append(f"  Y = (yL - cy) Z / f = ({yl:.2f} - {rp.cy:.2f}) * {r['Z_mm']:.2f} / {rp.f:.3f} = {r['Y_mm']:.2f} mm")
        L.append("")
    dx, dy, dz = q["X_mm"] - p["X_mm"], q["Y_mm"] - p["Y_mm"], q["Z_mm"] - p["Z_mm"]
    L.append("Distance between points 1 and 2:")
    L.append(f"  sqrt({dx:.2f}^2 + {dy:.2f}^2 + {dz:.2f}^2) = {np.sqrt(dx*dx+dy*dy+dz*dz):.2f} mm")
    L.append("")
    L.append("Final dimensions:")
    for k, v in full["measurement"]["dimensions"].items():
        L.append(f"  {k} = {v:.2f} mm")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def run_batch(args):
    base = os.path.dirname(os.path.abspath(args.batch))
    with open(args.batch) as f:
        rows = list(csv.DictReader(f))
    all_err, per_obj = [], []
    for i, r in enumerate(rows, 1):
        name = r.get("name") or f"obj{i:02d}"
        shape = r["shape"].strip().lower()
        print(f"\n[{i}/{len(rows)}] {name} ({shape})")
        true = parse_true(shape, r.get("true_mm"))
        B = float(r["baseline_mm"]) if r.get("baseline_mm") else args.baseline_mm
        try:
            res = measure_pair(os.path.join(base, r["left"]), os.path.join(base, r["right"]), shape, args,
                               baseline_mm=B, points=parse_points(r.get("points")),
                               points_right=parse_points(r.get("points_right")),
                               true=true, name=name, interactive=not r.get("points"))
        except Exception as e:
            print(f"  FAILED: {e}")
            continue
        if res is None:
            print("  skipped")
            continue
        for e in res["errors"]:
            all_err.append({"name": name, "shape": shape, "mean_Z_mm": res["mean_Z_mm"], **e})
        per_obj.append(res)

    if not all_err:
        print("No measurements with ground truth.")
        return
    out_csv = os.path.join(args.out_dir, "validation_results.csv")
    keys = ["name", "shape", "dimension", "true_mm", "estimated_mm", "error_mm", "abs_error_mm",
            "pct_error", "mean_Z_mm"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for e in all_err:
            w.writerow({k: (round(e[k], 3) if isinstance(e[k], float) else e[k]) for k in keys})
    err = np.array([e["error_mm"] for e in all_err])
    pct = np.array([e["pct_error"] for e in all_err])
    summary = {
        "objects": len(per_obj), "dimensions": len(all_err),
        "mean_error_mm": float(err.mean()), "std_error_mm": float(err.std()),
        "mean_abs_error_mm": float(np.abs(err).mean()), "rmse_mm": float(np.sqrt((err ** 2).mean())),
        "mean_pct_error": float(pct.mean()), "median_pct_error": float(np.median(pct)),
        "mean_Z_mm": float(np.mean([o["mean_Z_mm"] for o in per_obj])),
    }
    sc.save_json(summary, os.path.join(args.out_dir, "validation_summary.json"))
    print("\n================ VALIDATION SUMMARY ================")
    for k, v in summary.items():
        print(f"  {k:20s} {v:.3f}" if isinstance(v, float) else f"  {k:20s} {v}")
    print(f"Saved {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Object size from calibrated stereo")
    ap.add_argument("--left")
    ap.add_argument("--right")
    ap.add_argument("--shape", choices=["rectangle", "circle", "polygon"], default="rectangle")
    ap.add_argument("--calib", default="../module2/camera_calibration.npz", help="Module 2 intrinsics")
    ap.add_argument("--baseline_mm", type=float, help="measured sideways distance between the two photos")
    ap.add_argument("--parallel", action="store_true", help="assume a pure sideways slide (no rotation)")
    ap.add_argument("--stereo_calib", help="stereo_calibration.npz from stereo_calibrate.py")
    ap.add_argument("--points", help='left-image clicks "x1,y1;x2,y2;..." (full-resolution pixels)')
    ap.add_argument("--points_right", help="right-image clicks (optional)")
    ap.add_argument("--true", help='ground truth: rectangle "WxH", circle "D", polygon "e1;e2;..."')
    ap.add_argument("--name", default="measurement")
    ap.add_argument("--batch", help="CSV: name,left,right,shape,true_mm,baseline_mm")
    ap.add_argument("--out_dir", default="stereo_output")
    ap.add_argument("--max_dim", type=int, default=2400, help="working resolution (longer side)")
    ap.add_argument("--no_plane", action="store_true",
                    help="do not put the clicked points on one object plane (only for non-flat objects)")
    args = ap.parse_args()
    sc.ensure_dir(args.out_dir)

    if args.batch:
        run_batch(args)
    elif args.left and args.right:
        res = measure_pair(args.left, args.right, args.shape, args, args.baseline_mm,
                           parse_points(args.points), parse_points(args.points_right),
                           parse_true(args.shape, args.true), args.name,
                           interactive=args.points is None)
        if res is None:
            print("Cancelled.")
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
