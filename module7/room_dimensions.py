"""
================================================================================
Computer Vision, Module 7 

README:
-------------------------------------------------------------------------
One phone becomes a stereo rig: while filming, slide it sideways by a
measured distance B. The still frames at the start and end of the slide
are a stereo pair with baseline B. The relative rotation (you never slide
perfectly) comes from the essential matrix, B fixes the scale, and clicked
points are triangulated: depth Z = f B / d, then X and Y.

 METHOD 1 (default, works in a room of any size): DISTANCES FROM ONE SPOT
   Stand at one spot and film a short slide towards each of the 4 walls.
   Only PART of each wall has to be in view. For each wall the distance from
   the camera to the wall's plane is measured, and
        length = distance(front) + distance(back)
        width  = distance(left)  + distance(right)
   The height comes from one more video of a vertical line from floor to
   ceiling (a room corner or the edge of a wall), filmed in portrait.

        python room_dimensions.py --front front.mp4 --back back.mp4 --left left.mp4 --right ight.mp4  --height corner.mp4 --baseline_mm 800

   Clicking:
     wall videos   : click 3-8 points ON THE WALL, spread out, on things that
                     are easy to recognise (outlet, light switch, corners of a
                     picture/door/window frame, the vertical corner line where
                     two walls meet, marks on the wall). Not on furniture.
     height video  : click the BOTTOM then the TOP of the vertical line
                     (optionally a second line: bottom, top again).
     then the matches window: ENTER = OK, m = click them yourself.


CALIBRATION:
Uses video_calibration.npz (calibrate_video.py). If it does not exist, it isapproximated from camera_calibration.npz. 

OUTPUT (room_output/): one JSON + annotated image per video, and room_summary.json / room_summary.txt
================================================================================
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

import stereo_core as sc

CORNERS = ["floor-left", "floor-right", "ceiling-right", "ceiling-left"]


# ---------------------------------------------------------------------------
# Frames and intrinsics
# ---------------------------------------------------------------------------

def read_frame(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, f = cap.read()
    return f if ok else None


def sharpest_frame(cap, t0, t1, n=12):
    """Among n frames between t0 and t1 seconds, returns the sharpest one
    (largest variance of the Laplacian) and its time. Motion blur makes the
    frames in the middle of the slide useless, so we use the still ends."""
    best = (-1, None, None)
    for t in np.linspace(t0, t1, n):
        f = read_frame(cap, t)
        if f is None:
            continue
        s = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if s > best[0]:
            best = (s, f, float(t))
    return best[1], best[2]


def grab_pair(video, t1, t2):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    dur = n / fps if n > 0 else 10
    if t1 is None:
        f1, t1 = sharpest_frame(cap, 0.0, min(1.0, 0.2 * dur))
    else:
        f1 = read_frame(cap, t1)
    if t2 is None:
        f2, t2 = sharpest_frame(cap, max(dur - 1.0, 0.8 * dur), max(0.0, dur - 2.0 / fps))
    else:
        f2 = read_frame(cap, t2)
    cap.release()
    if f1 is None or f2 is None:
        sys.exit(f"Could not read two frames from {video}.")
    return f1, f2, t1, t2


def video_intrinsics(a, size):
    """K and distortion for a video frame of the given (w, h).
    * video_calibration.npz exists -> scaled to this size; if the video is in the
      other orientation (portrait vs landscape) fx/fy are swapped and the
      principal point is put at the centre.
    * otherwise approximated from the Module 2 photo calibration: the focal
      length is scaled by (video long side) / (photo long side)."""
    w, h = size
    if os.path.exists(a.calib):
        d = np.load(a.calib)
        K = d["camera_matrix"].astype(np.float64)
        D = d["dist_coeffs"].astype(np.float64).ravel()
        cw, ch = [int(v) for v in np.asarray(d["image_size"]).ravel()[:2]]
        if (cw > ch) != (w > h):                       # other orientation
            s = max(w, h) / max(cw, ch)
            K = np.array([[K[1, 1] * s, 0, w / 2], [0, K[0, 0] * s, h / 2], [0, 0, 1.0]])
            D = np.array([D[0], D[1], 0, 0, D[4] if len(D) > 4 else 0])
            return K, D, f"{a.calib} (rotated to {'portrait' if h > w else 'landscape'})"
        return sc.scale_K(K, (cw, ch), (w, h)), D, a.calib
    if not os.path.exists(a.photo_calib):
        sys.exit(f"Neither {a.calib} nor {a.photo_calib} exists. Run calibrate_video.py first.")
    d = np.load(a.photo_calib)
    Kp = d["camera_matrix"]
    pw, ph = [int(v) for v in np.asarray(d["image_size"]).ravel()[:2]]
    f = 0.5 * (Kp[0, 0] + Kp[1, 1]) * max(w, h) / max(pw, ph)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    return K, np.zeros(5), f"approximated from {a.photo_calib} (no {a.calib})"


# ---------------------------------------------------------------------------
# One stereo pair from one slide video
# ---------------------------------------------------------------------------

def stereo_from_video(a, video, name):
    out = sc.ensure_dir(a.out_dir)
    f1, f2, t1, t2 = grab_pair(video, a.t1, a.t2)
    s = min(1.0, a.max_dim / max(f1.shape[:2]))
    if s < 1:
        f1 = cv2.resize(f1, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        f2 = cv2.resize(f2, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    size = (f1.shape[1], f1.shape[0])
    K, D, ksrc = video_intrinsics(a, size)
    print(f"Frames at t = {t1:.2f} s and {t2:.2f} s, size {size}; f = {K[0, 0]:.1f} px ({ksrc})")

    ptsL, ptsR = sc.match_features(f1, f2)
    parallel = a.parallel
    if not parallel and len(ptsL) < a.min_matches:
        print(f"Only {len(ptsL)} feature matches (plain wall): assuming a straight sideways slide.")
        parallel = True
    pose = None
    if not parallel:
        try:
            pose = sc.pose_from_essential(ptsL, ptsR, K, D)
        except RuntimeError as e:
            if "swapped" in str(e):
                print("Camera moved right-to-left: using the last frame as the left view.")
                f1, f2, ptsL, ptsR = f2, f1, ptsR, ptsL
                pose = sc.pose_from_essential(ptsL, ptsR, K, D)
            else:
                print(f"Motion estimate failed ({str(e).splitlines()[0]}): assuming a straight sideways slide.")
        if pose is not None and not sc.plausible_slide(pose[0], pose[1]):
            print(f"Estimated motion is not a sideways slide (rotation {sc.rotation_deg(pose[0]):.1f} deg, "
                  f"t = {np.round(pose[1], 2)}): too little texture, assuming a straight sideways slide.")
            pose = None
        parallel = pose is None
    if parallel:
        # plain walls: skip the motion estimate and assume a straight sideways slide
        R, t = np.eye(3), np.array([-1.0, 0.0, 0.0])
        inl = np.ones(len(ptsL), bool)
        shift = ptsR[:, 0] - ptsL[:, 0]
        # only swap when the evidence is clear: you were asked to slide left -> right
        if len(ptsL) >= 30 and np.mean(shift > 0) > 0.8:
            print("Camera moved right-to-left: using the last frame as the left view.")
            f1, f2, ptsL, ptsR = f2, f1, ptsR, ptsL
        method = "assumed straight slide"
    else:
        R, t, inl = pose[0], pose[1], pose[2]
        method = "essential matrix"
    rp = sc.RectifiedPair(f1, f2, K, D, R, a.baseline_mm * t)
    dmin, dmax, _ = sc.disparity_range_from_matches(rp, ptsL, ptsR, inl)
    rot = sc.rotation_deg(R)
    print(f"{method}: {len(ptsL)} matches, rotation {rot:.2f} deg, t = {np.round(t, 3)}; "
          f"disparities {dmin:.0f}-{dmax:.0f} px")
    cv2.imwrite(os.path.join(out, f"{name}_frame1.jpg"), f1, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(out, f"{name}_frame2.jpg"), f2, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {"rp": rp, "f1": f1, "f2": f2, "s": s, "size": size, "d_range": (dmin, dmax),
            "parallel": parallel,
            "info": {"video": video, "t1_s": t1, "t2_s": t2, "baseline_mm": a.baseline_mm,
                     "pose_method": method, "rotation_deg": rot, "t_unit": t, "f_px": K[0, 0],
                     "intrinsics": ksrc}}


def click_and_match(a, ctx, name, prompt, min_pts, max_pts, labels=None, points=None):
    """Clicks in the first frame, automatic matching in the last frame, manual fix."""
    rp, size = ctx["rp"], ctx["size"]
    if points is not None:
        pts = points * ctx["s"]
    else:
        # the scene moves left by about the disparity: a strip on the left of the
        # first frame is not in the last frame, so it is shaded
        shown = ctx["f1"].copy()
        if rp.feat_left is not None and len(rp.feat_left):
            strip = int(np.median(rp.feat_left[:, 0] - rp.feat_right[:, 0]))
            if 0 < strip < size[0]:
                shown[:, :strip] = (0.45 * shown[:, :strip]).astype(np.uint8)
                cv2.putText(shown, "not in the last frame", (10, size[1] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.7, size[0] / 1600), (0, 200, 255), 2)
        pts = sc.collect_points(shown, f"{name}: {prompt}", min_pts=min_pts, max_pts=max_pts,
                                labels=labels)
        if pts is None:
            sys.exit("Cancelled.")
    half = max(9, int(round(max(size) / 70)))           # bigger window: walls have little texture
    band = max(3, int(round(0.012 * max(size)))) if ctx["parallel"] else 3
    rows = sc.triangulate_clicks(rp, pts, ctx["d_range"], inward=False, use_features=False,
                                 half=half, band=band)
    if points is None:
        auto = np.float64([r["right_px"] if r.get("ok") else [np.nan, np.nan] for r in rows])
        if not sc.confirm_matches(ctx["f2"], auto, f"{name}: matches in the last frame"):
            man = sc.collect_points(ctx["f2"], f"{name}: click the SAME points in the same order",
                                    min_pts=len(pts), max_pts=len(pts), labels=labels)
            rows = sc.triangulate_clicks(rp, pts, ctx["d_range"], ptsR_manual=man, inward=False)
    return pts, rows


def _label(img, text, org, scale=1.0):
    fs = max(0.7, img.shape[1] / 1400) * scale
    th = max(2, img.shape[1] // 600)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 4)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), th)


# ---------------------------------------------------------------------------
# Method 1: distance from the camera to a wall, and the height
# ---------------------------------------------------------------------------

def wall_distance(a, video, name):
    """Perpendicular distance from the camera to the wall's plane."""
    print(f"\n=============== {name} wall: {video} ===============")
    ctx = stereo_from_video(a, video, name)
    rp = ctx["rp"]
    pts, rows = click_and_match(a, ctx, name,
                                "click 3-8 points ON THE WALL (outlet, switch, frame corners...), ENTER",
                                3, 8)
    ok = [r for r in rows if r.get("ok")]
    if len(ok) < 1:
        sys.exit("No point could be matched; re-run and press m to click them yourself.")

    # The wall is a plane, so in the rectified pair its disparity is d = a x + b y + c.
    # (1) fit it to the feature points on the wall inside the clicked area (RANSAC),
    #     if at least half of the clicked points agree with it (furniture check);
    # (2) else fit it robustly (RANSAC) to the clicked points themselves;
    # (3) with fewer than 3 points: median depth (assumes the phone faced the wall squarely).
    matched = [r for r in ok if not r["source"].startswith("predicted")]
    dist, how, c = None, None, None
    if len(matched) >= 3:
        xy = np.float64([r["rect_left"] for r in matched])
        d = np.float64([r["disparity_px"] for r in matched])
        cf, n_feat = sc.object_disparity_plane(rp, xy, shrink=0.0)
        if cf is not None:
            res = np.abs(np.column_stack([xy, np.ones(len(d))]) @ cf - d)
            if np.mean(res <= 2.0 + 0.02 * np.median(d)) >= 0.5:
                c, how = cf, f"plane fitted to {n_feat} feature points on the wall"
        if c is None:
            cp, inl = sc.fit_disparity_plane(xy, d, lambda m: 0.03 * abs(m) + 2.0)
            if cp is not None and inl.sum() >= 3:
                c = cp
                how = f"plane through {int(inl.sum())} of the {len(d)} matched clicked points"
    normal = None
    if c is not None:
        # disparity plane d = a x + b y + c  ->  3-D plane  n . X = f B,  distance = f B / |n|
        nvec = np.array([c[0] * rp.f, c[1] * rp.f, c[0] * rp.cx + c[1] * rp.cy + c[2]])
        dist = rp.f * rp.B / np.linalg.norm(nvec)
        normal = nvec / np.linalg.norm(nvec)
    else:
        use = matched or ok
        dist = float(np.median([r["Z_mm"] for r in use]))
        how = (f"median depth of {len(use)} point(s) (assumes the phone faced the wall squarely; "
               "click 3+ points for a plane)")
    facing = float(np.degrees(np.arccos(min(1.0, abs(normal[2]))))) if normal is not None else None

    vis = ctx["f1"].copy()
    for i, r in enumerate(ok):
        p = tuple(int(v) for v in r["left_px"])
        cv2.circle(vis, p, max(5, vis.shape[1] // 250), (0, 0, 255), -1)
        _label(vis, f"{r['Z_mm'] / 1000:.2f} m", (p[0] + 10, p[1] - 10), 0.8)
    _label(vis, f"{name} wall: distance {dist / 1000:.3f} m", (20, int(vis.shape[0] * 0.08)), 1.4)
    cv2.imwrite(os.path.join(a.out_dir, f"{name}_measured.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(a.out_dir, f"{name}_rectified_pair.jpg"), sc.draw_rectified_pair(rp, rows),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    try:
        sc.depth_map_figure(rp, ctx["d_range"], os.path.join(a.out_dir, f"{name}_depth_map.png"))
    except Exception as ex:
        print(f"(depth map skipped: {ex})")

    out = {"name": name, "kind": "wall_distance", **ctx["info"], "distance_mm": float(dist), "method": how,
           "angle_to_wall_normal_deg": facing, "points": rows}
    sc.save_json(out, os.path.join(a.out_dir, f"{name}.json"))
    for r in ok:
        print(f"  point {r['index']}: Z = {r['Z_mm']:8.1f} mm   d = {r['disparity_px']:7.2f} px   ({r['source']})")
    print(f"  -> distance to the {name} wall: {dist:.0f} mm  [{how}]"
          + (f"; phone was {facing:.1f} deg off square" if facing is not None else ""))
    return out


def height_from_video(a, video, name="height"):
    """Floor-to-ceiling distance from 1 or 2 vertical lines (bottom, top, [bottom, top])."""
    print(f"\n=============== height: {video} ===============")
    if a.height_baseline_mm:
        a = argparse.Namespace(**{**vars(a), "baseline_mm": a.height_baseline_mm})
    ctx = stereo_from_video(a, video, name)
    labels = ["bottom (floor)", "top (ceiling)", "2nd line bottom", "2nd line top"]
    pts, rows = click_and_match(a, ctx, name, "click BOTTOM then TOP of a vertical line, ENTER", 2, 4,
                                labels=labels)
    if len(rows) % 2 or not all(r.get("ok") for r in rows):
        sys.exit("Click bottom/top pairs, and make sure every point is matched (press m to fix).")
    # A vertical line in 3-D: its inverse depth, and so its disparity, changes
    # linearly along the line. Match ~30 points along each clicked line, fit
    # d(s) = d0 + (d1 - d0) s robustly (bad matches on plain wall/ceiling are
    # ignored) and use the fitted disparities at the two ends.
    rp = ctx["rp"]
    hs, line_info = [], []
    for i in range(0, len(rows), 2):
        b0, t0 = np.float64(rows[i]["left_px"]), np.float64(rows[i + 1]["left_px"])
        ss = np.linspace(0, 1, 31)
        rect = rp.left_to_rect(b0 + np.outer(ss, t0 - b0))
        half = max(9, int(round(max(ctx["size"]) / 90)))
        band = max(3, int(round(0.012 * max(ctx["size"])))) if ctx["parallel"] else 3
        S, Dd = [], []
        for sv, (x, y) in zip(ss, rect):
            m = rp.match_point(x, y, ctx["d_range"], half=half, band=band)
            if m is not None and m[2] > 0.6:
                S.append(sv)
                Dd.append(x - m[0])
        S, Dd = np.float64(S), np.float64(Dd)
        fit = None
        if len(S) >= 6:
            best = None
            for j in range(len(S)):                       # RANSAC over pairs of samples
                for k in range(j + 1, len(S)):
                    if S[k] - S[j] < 0.2:
                        continue
                    sl = (Dd[k] - Dd[j]) / (S[k] - S[j])
                    inl = np.abs(Dd[j] + sl * (S - S[j]) - Dd) < 1.5 + 0.01 * np.median(Dd)
                    if best is None or inl.sum() > best.sum():
                        best = inl
            if best is not None and best.sum() >= max(6, 0.4 * len(S)):
                fit = np.polyfit(S[best], Dd[best], 1)
        if fit is not None:
            ends = []
            for sv, (x, y) in zip((0.0, 1.0), rp.left_to_rect(np.vstack([b0, t0]))):
                P3, _ = rp.rect_point_to_3d(x, y, x - np.polyval(fit, sv))
                ends.append(P3)
            hs.append(float(np.linalg.norm(ends[1] - ends[0])))
            line_info.append(f"{int(best.sum())} of {len(ss)} points along the line")
        else:
            P = np.float64([[r["X_mm"], r["Y_mm"], r["Z_mm"]] for r in rows[i:i + 2]])
            hs.append(float(np.linalg.norm(P[1] - P[0])))
            line_info.append("the two clicked ends only (few matches along the line)")
        print(f"  line {i // 2 + 1}: {hs[-1]:.0f} mm  [{line_info[-1]}]")
    H = float(np.mean(hs))
    vis = ctx["f1"].copy()
    for i in range(0, len(pts), 2):
        a_, b_ = tuple(int(v) for v in rows[i]["left_px"]), tuple(int(v) for v in rows[i + 1]["left_px"])
        cv2.line(vis, a_, b_, (0, 255, 0), max(2, vis.shape[1] // 400))
        _label(vis, f"{hs[i // 2] / 1000:.3f} m", (a_[0] + 12, (a_[1] + b_[1]) // 2))
    cv2.imwrite(os.path.join(a.out_dir, f"{name}_measured.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(a.out_dir, f"{name}_rectified_pair.jpg"), sc.draw_rectified_pair(ctx["rp"], rows),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    out = {"name": name, "kind": "height", **ctx["info"], "heights_mm": hs, "height_mm": H,
           "method": line_info, "points": rows}
    sc.save_json(out, os.path.join(a.out_dir, f"{name}.json"))
    print(f"  -> room height: {H:.0f} mm" + (f" (lines: {', '.join(f'{h:.0f}' for h in hs)})" if len(hs) > 1 else ""))
    return out


def run_distances(a):
    def done(name):
        pth = os.path.join(a.out_dir, f"{name}.json")
        if a.reuse and os.path.exists(pth):
            print(f"\n{name}: reusing {pth}")
            return json.load(open(pth))
        return None
    walls = {k: done(k) or wall_distance(a, getattr(a, k), k) for k in ("front", "back", "left", "right")}
    hgt = (done("height") or height_from_video(a, a.height)) if a.height else None
    L = walls["front"]["distance_mm"] + walls["back"]["distance_mm"] + a.offset_mm
    W = walls["left"]["distance_mm"] + walls["right"]["distance_mm"] + a.offset_mm
    s = {"method": "distances from one spot", "length_mm": L, "width_mm": W,
         "floor_area_m2": L * W / 1e6,
         "captures": [{"name": k, "distance_mm": v["distance_mm"], "method": v["method"],
                       "baseline_mm": v["baseline_mm"]} for k, v in walls.items()]}
    lines = ["Room dimensions from stereo video (distances from one spot)",
             "============================================================"]
    for k, v in walls.items():
        lines.append(f"distance to {k:5s} wall: {v['distance_mm']:7.0f} mm   ({v['method']})")
    lines += ["", f"Length = front + back{' + offset' if a.offset_mm else ''} = {L:.0f} mm",
              f"Width  = left + right{' + offset' if a.offset_mm else ''} = {W:.0f} mm"]
    if hgt:
        s["height_mm"] = hgt["height_mm"]
        s["volume_m3"] = L * W * hgt["height_mm"] / 1e9
        s["captures"].append({"name": "height", "height_mm": hgt["height_mm"], "baseline_mm": hgt["baseline_mm"]})
        lines.append(f"Height                = {hgt['height_mm']:.0f} mm")
    lines.append(f"Floor area: {s['floor_area_m2']:.2f} m^2" + (f",  volume: {s['volume_m3']:.2f} m^3" if hgt else ""))
    finish_summary(a, s, lines)


# ---------------------------------------------------------------------------
# Method 2: corners of whole walls
# ---------------------------------------------------------------------------

def measure_wall(a):
    print(f"\n=============== {a.name}: {a.video} ===============")
    ctx = stereo_from_video(a, a.video, a.name)
    pts_given = (np.float64([[float(v) for v in p.split(",")] for p in a.points.split(";")])
                 if a.points else None)
    pts, rows = click_and_match(a, ctx, a.name, "click the 4 wall corners, ENTER", 4, 4,
                                labels=CORNERS, points=pts_given)
    if not all(r.get("ok") for r in rows):
        sys.exit("A corner could not be matched; re-run and press m to click it yourself.")
    P = np.float64([[r["X_mm"], r["Y_mm"], r["Z_mm"]] for r in rows])
    res = sc.measure_shape(P, "rectangle")
    e = res["edges_mm"]
    ang = []
    for i in range(4):
        u, v = P[i - 1] - P[i], P[(i + 1) % 4] - P[i]
        ang.append(float(np.degrees(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))))
    wall = {"name": a.name, "kind": "wall_corners", **ctx["info"], "corners": dict(zip(CORNERS, rows)),
            "floor_edge_mm": e[0], "right_corner_height_mm": e[1], "ceiling_edge_mm": e[2],
            "left_corner_height_mm": e[3], "wall_width_mm": (e[0] + e[2]) / 2,
            "room_height_mm": (e[1] + e[3]) / 2, "corner_depths_mm": P[:, 2].tolist(),
            "corner_angles_deg": ang}
    sc.save_json(wall, os.path.join(a.out_dir, f"{a.name}.json"))
    cv2.imwrite(os.path.join(a.out_dir, f"{a.name}_measured.jpg"), sc.draw_measurement(ctx["f1"], pts, res),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(os.path.join(a.out_dir, f"{a.name}_rectified_pair.jpg"), sc.draw_rectified_pair(ctx["rp"], rows),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    try:
        sc.depth_map_figure(ctx["rp"], ctx["d_range"], os.path.join(a.out_dir, f"{a.name}_depth_map.png"))
    except Exception as ex:
        print(f"(depth map skipped: {ex})")
    for c, r in zip(CORNERS, rows):
        print(f"  {c:14s} Z = {r['Z_mm']:8.1f} mm   d = {r['disparity_px']:7.2f} px   ({r['source']})")
    print(f"  floor edge {e[0]:.0f} mm, ceiling edge {e[2]:.0f} mm  ->  wall width  {wall['wall_width_mm']:.0f} mm")
    print(f"  corner heights {e[3]:.0f} / {e[1]:.0f} mm        ->  room height {wall['room_height_mm']:.0f} mm")


def summarize(a):
    walls = [json.load(open(p)) for p in a.summarize]
    if len(walls) < 2:
        sys.exit("Give the JSON files of two perpendicular walls.")
    A, B = walls[0], walls[1]
    L, W = A["wall_width_mm"], B["wall_width_mm"]
    H = float(np.mean([w["room_height_mm"] for w in walls]))
    s = {"method": "wall corners", "length_mm": L, "width_mm": W, "height_mm": H,
         "floor_area_m2": L * W / 1e6, "volume_m3": L * W * H / 1e9,
         "walls": [{"name": w["name"], "wall_width_mm": w["wall_width_mm"],
                    "room_height_mm": w["room_height_mm"], "baseline_mm": w["baseline_mm"],
                    "mean_depth_mm": float(np.mean(w["corner_depths_mm"]))} for w in walls]}
    lines = ["Room dimensions from stereo video (wall corners)", "================================================"]
    for w in s["walls"]:
        lines.append(f"{w['name']}: width {w['wall_width_mm']:.0f} mm, height {w['room_height_mm']:.0f} mm "
                     f"(B = {w['baseline_mm']:.0f} mm, mean depth {w['mean_depth_mm']:.0f} mm)")
    lines += ["", f"Length (wall {A['name']}): {L:.0f} mm", f"Width  (wall {B['name']}): {W:.0f} mm",
              f"Height (mean):         {H:.0f} mm", f"Floor area: {s['floor_area_m2']:.2f} m^2",
              f"Volume:     {s['volume_m3']:.2f} m^3"]
    finish_summary(a, s, lines)


def finish_summary(a, s, lines):
    if a.true:
        tl, tw, th = [float(v) for v in a.true.split(",")]
        s["true"] = {"length_mm": tl, "width_mm": tw, "height_mm": th}
        s["errors"] = {}
        lines.append("")
        for k, tv in s["true"].items():
            if k not in s:
                continue
            ev = s[k]
            s["errors"][k] = {"error_mm": ev - tv, "pct_error": 100 * abs(ev - tv) / tv}
            lines.append(f"{k:10s} true {tv:.0f}  est {ev:.0f}  error {ev - tv:+.0f} mm "
                         f"({100 * abs(ev - tv) / tv:.2f} %)")
    os.makedirs(a.out_dir, exist_ok=True)
    sc.save_json(s, os.path.join(a.out_dir, "room_summary.json"))
    with open(os.path.join(a.out_dir, "room_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n=============== ROOM ===============")
    print("\n".join(lines))
    print(f"\nSaved to {a.out_dir}/room_summary.txt")


def run_room(a):
    """Method 2 in one command: wall A (length) and wall B (width), then the room."""
    jsons = []
    for name, video in (("wallA", a.room[0]), ("wallB", a.room[1])):
        b = argparse.Namespace(**vars(a))
        b.video, b.name, b.points = video, name, None
        measure_wall(b)
        jsons.append(os.path.join(a.out_dir, f"{name}.json"))
    b = argparse.Namespace(**vars(a))
    b.summarize = jsons
    summarize(b)


def main():
    ap = argparse.ArgumentParser(description="Room dimensions from stereo video")
    g = ap.add_argument_group("method 1: distances from one spot (default)")
    for k in ("front", "back", "left", "right"):
        g.add_argument(f"--{k}", help=f"video facing the {k} wall")
    g.add_argument("--height", help="video of a vertical line from floor to ceiling")
    g.add_argument("--height_baseline_mm", type=float,
                   help="slide used in the height video, if different from --baseline_mm")
    g.add_argument("--reuse", action="store_true",
                   help="keep walls already measured in room_output/ and only do the missing ones")
    g.add_argument("--offset_mm", type=float, default=0.0,
                   help="add to length and width: lens offset when facing opposite walls")
    ap.add_argument("--room", nargs=2, metavar=("WALL_A_VIDEO", "WALL_B_VIDEO"),
                    help="method 2: two whole walls in view -> length x width x height")
    ap.add_argument("--video", help="method 2, one wall")
    ap.add_argument("--summarize", nargs="+", help="method 2: wall JSON files (length wall, width wall)")
    ap.add_argument("--baseline_mm", type=float, help="how far the phone slid, in mm")
    ap.add_argument("--calib", default="video_calibration.npz", help="from calibrate_video.py")
    ap.add_argument("--photo_calib", default="../module2/camera_calibration.npz",
                    help="used to approximate the video calibration if --calib does not exist")
    ap.add_argument("--parallel", action="store_true",
                    help="assume a straight sideways slide (for plain walls with little texture)")
    ap.add_argument("--min_matches", type=int, default=60,
                    help="fewer feature matches than this -> assume a straight slide")
    ap.add_argument("--t1", type=float, help="time (s) of the left frame (default: automatic)")
    ap.add_argument("--t2", type=float, help="time (s) of the right frame (default: automatic)")
    ap.add_argument("--name", default="wall")
    ap.add_argument("--points", help='method 2: 4 corners in frame 1 (full-res px) "x,y;..."')
    ap.add_argument("--true", help="tape-measured L,W,H in mm (optional, for the errors)")
    ap.add_argument("--out_dir", default="room_output")
    ap.add_argument("--max_dim", type=int, default=1920)
    a = ap.parse_args()
    sc.ensure_dir(a.out_dir)
    need_b = lambda: a.baseline_mm or sys.exit("Give --baseline_mm (how far you slid the phone, in mm).")
    if a.front or a.back or a.left or a.right:
        if not (a.front and a.back and a.left and a.right):
            sys.exit("Give all four: --front --back --left --right (and --height).")
        need_b()
        run_distances(a)
    elif a.room:
        need_b()
        run_room(a)
    elif a.summarize:
        summarize(a)
    elif a.video:
        need_b()
        measure_wall(a)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
