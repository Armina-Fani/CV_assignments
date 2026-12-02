"""
================================================================================
Computer Vision, Module 7 

 README:
 -------------------------------------------------------------------------
 This file is imported by stereo_measure.py (Problem 1) and
 room_dimensions.py (Problem 3). 

 The pipeline it implements:

   1. Intrinsics K and lens distortion D come from the Module 2 calibration
      (module2/camera_calibration.npz) or from calibrate_video.py.
   2. Extrinsics between the two views (rotation R, translation T):
        a) from stereo_calibrate.py (chessboard pairs, T is already in mm), or
        b) from the images themselves: SIFT matches -> essential matrix
           E = [t]x R (calibrated, because K is known) -> recoverPose gives R
           and the DIRECTION of t; the measured baseline B gives its length,
           T = B * t.
   3. Rectification (cv2.stereoRectify) rotates both views so that matching
      points lie on the same image row.
   4. For each clicked point in the left view, the matching point in the right
      view is found automatically by normalised cross-correlation along that
      row (or clicked by hand).
   5. Depth from disparity:   d = x_L - x_R,   Z = f * B / d
      then  X = (x_L - c_x) * Z / f,   Y = (y_L - c_y) * Z / f
   6. Object size = 3-D distances between the triangulated points:
        rectangle -> width and height (mean of opposite sides)
        circle    -> diameter (3-D circle fit through rim points)
        polygon   -> every edge length (+ perimeter and area)
================================================================================
"""

import json
import os

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Loading images and calibration
# ---------------------------------------------------------------------------

def load_image(path, max_dim=2400):
    """Reads an image and shrinks it so its longer side is at most max_dim.
    Returns (image, scale) where scale = working size / original size."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(
            f"Could not read {path}. (iPhone HEIC photos must be exported as JPEG first.)")
    h, w = img.shape[:2]
    s = min(1.0, max_dim / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img, s


def scale_K(K, from_size, to_size):
    """Rescales an intrinsic matrix from the calibration resolution (w, h) to a
    new resolution. Valid only if the aspect ratio and orientation match."""
    sx = to_size[0] / from_size[0]
    sy = to_size[1] / from_size[1]
    if abs(sx - sy) / max(sx, sy) > 0.02:
        raise ValueError(
            f"Image size {to_size} has a different aspect ratio/orientation from the "
            f"calibration size {from_size}. Use photos with the same orientation, "
            f"zoom and format as the calibration.")
    K2 = K.astype(np.float64).copy()
    K2[0, 0] *= sx
    K2[0, 2] *= sx
    K2[1, 1] *= sy
    K2[1, 2] *= sy
    return K2


def load_intrinsics(calib_path, image_size):
    """Loads K and distortion from a Module 2 style .npz and scales K to image_size (w, h)."""
    data = np.load(calib_path)
    K = data["camera_matrix"].astype(np.float64)
    D = data["dist_coeffs"].astype(np.float64).ravel()
    calib_size = tuple(int(v) for v in np.asarray(data["image_size"]).ravel()[:2])
    return scale_K(K, calib_size, image_size), D, calib_size


# ---------------------------------------------------------------------------
# Extrinsics (R, T) between the two views
# ---------------------------------------------------------------------------

def match_features(imgL, imgR, max_features=8000, ratio=0.75):
    """SIFT + Lowe ratio test. Returns matched pixel coordinates (N, 2) each."""
    sift = cv2.SIFT_create(nfeatures=max_features)
    gL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    gR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)
    kL, dL = sift.detectAndCompute(gL, None)
    kR, dR = sift.detectAndCompute(gR, None)
    if dL is None or dR is None or len(kL) < 8 or len(kR) < 8:
        raise RuntimeError("Too few features. Use a textured scene with good lighting.")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dL, dR, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    ptsL = np.float64([kL[m.queryIdx].pt for m in good])
    ptsR = np.float64([kR[m.trainIdx].pt for m in good])
    return ptsL, ptsR


def pose_from_essential(ptsL, ptsR, K, D, refine=True):
    """Calibrated relative pose from point matches.

    Points are first undistorted to normalised coordinates x = K^-1 [u v 1]^T,
    so the epipolar constraint is x_R^T E x_L = 0 with E = [t]x R.
    Returns R, t (unit vector), inlier mask, number of inliers.
    Convention: X_R = R X_L + t  (a point in left-camera coordinates mapped
    into right-camera coordinates)."""
    nL = cv2.undistortPoints(ptsL.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    nR = cv2.undistortPoints(ptsR.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    thr = 1.0 / K[0, 0]                                 # 1 pixel in normalised units
    E, mask = cv2.findEssentialMat(nL, nR, focal=1.0, pp=(0.0, 0.0),
                                   method=cv2.RANSAC, prob=0.999, threshold=thr)
    if E is None:
        raise RuntimeError("Essential matrix estimation failed.")
    f = K[0, 0]
    ransac_inl = mask.ravel() > 0

    # Every candidate motion: 4 per essential-matrix solution (R1/R2, +t/-t),
    # plus a refinement started from an ideal sideways slide. Each is refined on
    # the Sampson error, which cannot tell +t from -t, so the direction is then
    # decided by cheirality: how many points end up in front of BOTH cameras.
    cands = []
    for k in range(0, E.shape[0], 3):
        R1, R2, tt = cv2.decomposeEssentialMat(E[k:k + 3])
        for Rc in (R1, R2):
            for tc in (tt.ravel(), -tt.ravel()):
                cands.append((Rc, tc / np.linalg.norm(tc)))
    cands.append((np.eye(3), np.array([-1.0, 0.0, 0.0])))
    results = []
    for Rc, tc in cands:
        if rotation_deg(Rc) > 30:                       # the "twisted" solutions turn ~180 deg
            continue
        ii = ransac_inl.copy()
        if not refine or ii.sum() < 15:
            ii = np.abs(sampson(skew(tc) @ Rc, nL, nR) * f) < 12
        if refine and ii.sum() >= 15:
            Rc, tc, ii = refine_pose(Rc, tc, nL, nR, ii, f)
        front = count_in_front(Rc, tc, nL[ii], nR[ii])
        results.append({"R": Rc, "t": tc, "inl": ii, "front": front,
                        "moved_right": camera2_centre(Rc, tc)[0] > 0})
    if not results:
        raise RuntimeError("Could not estimate the camera motion (rotation looks larger than 30 deg).")
    best_any = max(results, key=lambda r: r["front"])
    right = [r for r in results if r["moved_right"]]
    best_right = max(right, key=lambda r: r["front"]) if right else None
    if best_right is None or best_right["front"] < 0.6 * best_any["front"]:
        n = len(ptsL)
        shift = np.median(ptsR[:, 0] - ptsL[:, 0])
        raise RuntimeError(
            "The photos look swapped: the camera seems to have moved LEFT between --left and --right.\n"
            f"  points in front of both cameras: moved-left {best_any['front']}, "
            f"moved-right {0 if best_right is None else best_right['front']} (of {n} matches)\n"
            f"  median horizontal shift of the matched features: {shift:+.1f} px "
            "(negative is expected when the phone moved right, unless it was also turned)\n"
            "  If you are sure the order is right, the scene may have too little texture or "
            "depth variation; try again with more things in view behind/around the object.")
    R, t, inl = best_right["R"], best_right["t"], best_right["inl"]
    if not plausible_slide(R, t):
        print(f"WARNING: the estimated motion t = {np.round(t, 3)} is not mostly sideways "
              f"(rotation {rotation_deg(R):.1f} deg). Check the results.")
    E = skew(t) @ R
    return R, t, inl, int(inl.sum()), E


def rotation_deg(R):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))


def count_in_front(R, t, a, b):
    """Number of matches triangulated in front of both cameras (cheirality)."""
    if len(a) == 0:
        return 0
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, t.reshape(3, 1)])
    X = cv2.triangulatePoints(P1, P2, a.T.astype(np.float64), b.T.astype(np.float64))
    X = X[:3] / X[3]
    z2 = (R @ X + t.reshape(3, 1))[2]
    return int(np.sum((X[2] > 0) & (z2 > 0)))


def plausible_slide(R, t):
    return abs(t[0]) > 0.85 and rotation_deg(R) < 10


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)


def sampson(E, a, b):
    """Sampson (first-order geometric) distance of matches a <-> b to x_b^T E x_a = 0."""
    x1 = np.column_stack([a, np.ones(len(a))])
    x2 = np.column_stack([b, np.ones(len(b))])
    Ex1 = x1 @ E.T
    Etx2 = x2 @ E
    num = np.sum(x2 * Ex1, axis=1)
    return num / np.sqrt(Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2)


def refine_pose(R, t, nL, nR, inl, f, rounds=3):
    """Non-linear refinement of (R, t) by minimising the Sampson error of all
    inliers (5-point RANSAC only uses 5 points per hypothesis). With small
    baselines a little yaw and a sideways slide look alike, and this step
    removes most of that error. R: 3 parameters (rotation vector), t: 2 angles
    on the unit sphere (scale comes later from the baseline)."""
    from scipy.optimize import least_squares

    def unpack(x):
        Rx = cv2.Rodrigues(x[:3])[0]
        th, ph = x[3], x[4]
        return Rx, np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])

    tt = t / np.linalg.norm(t)
    x0 = np.concatenate([cv2.Rodrigues(R)[0].ravel(), [np.arccos(np.clip(tt[2], -1, 1)), np.arctan2(tt[1], tt[0])]])
    for _ in range(rounds):
        a, b = nL[inl], nR[inl]
        fun = lambda x: sampson(skew(unpack(x)[1]) @ unpack(x)[0], a, b) * f
        x0 = least_squares(fun, x0, loss="huber", f_scale=1.0).x
        Rr, tr = unpack(x0)
        inl = np.abs(sampson(skew(tr) @ Rr, nL, nR) * f) < 1.5
    return Rr, tr, inl


def camera2_centre(R, T):
    """Centre of the second camera in left-camera coordinates: C = -R^T T."""
    return -R.T @ np.asarray(T, dtype=np.float64).ravel()


# ---------------------------------------------------------------------------
# Rectification
# ---------------------------------------------------------------------------

class RectifiedPair:
    """Holds a rectified stereo pair and everything needed to triangulate."""

    def __init__(self, imgL, imgR, K, D, R, T, K2=None, D2=None):
        h, w = imgL.shape[:2]
        K2 = K if K2 is None else K2
        D2 = D if D2 is None else D2
        self.K, self.D, self.K2, self.D2 = K, D, K2, D2
        self.R = np.asarray(R, dtype=np.float64)
        self.T = np.asarray(T, dtype=np.float64).reshape(3, 1)
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K, D, K2, D2, (w, h), self.R, self.T,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=1)   # alpha=1: keep every pixel
        if abs(P2[1, 3]) > abs(P2[0, 3]):
            raise RuntimeError(
                "The camera moved mostly up/down between the two shots. Move it sideways "
                "(left photo first, then slide the phone to the right).")
        self.R1, self.R2, self.P1, self.P2, self.Q = R1, R2, P1, P2, Q
        self.f = float(P1[0, 0])
        self.cx = float(P1[0, 2])
        self.cy = float(P1[1, 2])
        self.B = float(-P2[0, 3] / P2[0, 0])            # rectified baseline (mm), >0 if R is right of L
        m1 = cv2.initUndistortRectifyMap(K, D, R1, P1, (w, h), cv2.CV_32FC1)
        m2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (w, h), cv2.CV_32FC1)
        self.rectL = cv2.remap(imgL, m1[0], m1[1], cv2.INTER_LINEAR)
        self.rectR = cv2.remap(imgR, m2[0], m2[1], cv2.INTER_LINEAR)
        self.grayL = cv2.cvtColor(self.rectL, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.grayR = cv2.cvtColor(self.rectR, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.size = (w, h)
        self.feat_left = self.feat_right = None
        self.last_plane = None
        self.d_range = None

    # --- coordinate conversions -------------------------------------------
    def left_to_rect(self, pts):
        p = np.float64(pts).reshape(-1, 1, 2)
        return cv2.undistortPoints(p, self.K, self.D, R=self.R1, P=self.P1).reshape(-1, 2)

    def right_to_rect(self, pts):
        p = np.float64(pts).reshape(-1, 1, 2)
        return cv2.undistortPoints(p, self.K2, self.D2, R=self.R2, P=self.P2).reshape(-1, 2)

    def rect_to_original(self, pts, which="L"):
        """Maps rectified pixels back to the original (distorted) image."""
        Rk, Pk, K, D = ((self.R1, self.P1, self.K, self.D) if which == "L"
                        else (self.R2, self.P2, self.K2, self.D2))
        pts = np.float64(pts).reshape(-1, 2)
        rays = np.column_stack([(pts[:, 0] - Pk[0, 2]) / Pk[0, 0],
                                (pts[:, 1] - Pk[1, 2]) / Pk[1, 1],
                                np.ones(len(pts))])
        rays = (Rk.T @ rays.T).T                         # back to the unrectified camera
        out, _ = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
        return out.reshape(-1, 2)

    def rect_point_to_3d(self, xl, yl, xr):
        """Depth from disparity, then X and Y (rectified left-camera frame, mm)."""
        d = xl - xr
        if d <= 0:
            return None, d
        Z = self.f * self.B / d
        X = (xl - self.cx) * Z / self.f
        Y = (yl - self.cy) * Z / self.f
        return np.array([X, Y, Z]), d

    def project_rect_left(self, P):
        P = np.atleast_2d(P)
        return np.column_stack([self.f * P[:, 0] / P[:, 2] + self.cx,
                                self.f * P[:, 1] / P[:, 2] + self.cy])

    # --- matching ------------------------------------------------------------
    def match_point(self, xl, yl, d_range, half=None, band=3, toward=None):
        """Finds the right-image match of rectified left point (xl, yl) by
        normalised cross-correlation along the same row.
        d_range = (d_min, d_max) disparities to search.
        toward  = (x, y) inside the object (e.g. the centroid of the clicked
                  shape). A corner or rim point sits on a depth edge, so a
                  window centred on it is half background and can lock onto
                  the background. The window is therefore moved inward so it
                  covers the object's own surface; the disparity found there
                  is applied to the clicked point.
        Returns (xr, yr, score)."""
        w, h = self.size
        if half is None:
            half = max(7, int(round(max(w, h) / 110)))
        ox = oy = 0.0
        if toward is not None:
            v = np.array([toward[0] - xl, toward[1] - yl])
            n = np.linalg.norm(v)
            if n > 1e-6:
                step = min(1.2 * half, 0.8 * n)
                ox, oy = v / n * step
        xl, yl = xl + ox, yl + oy
        xi, yi = int(round(xl)), int(round(yl))
        hx = min(half, xi, w - 1 - xi)
        hy = min(half, yi, h - 1 - yi)
        if hx < 3 or hy < 3:
            return None
        tpl = self.grayL[yi - hy:yi + hy + 1, xi - hx:xi + hx + 1]
        x0 = max(0, int(np.floor(xl - d_range[1])) - hx)
        x1 = min(w, int(np.ceil(xl - d_range[0])) + hx + 1)
        y0 = max(0, yi - hy - band)
        y1 = min(h, yi + hy + band + 1)
        if x1 - x0 < 2 * hx + 1 or y1 - y0 < 2 * hy + 1:
            return None                     # the match would be outside the right image
        strip = self.grayR[y0:y1, x0:x1]
        if strip.shape[0] < tpl.shape[0] or strip.shape[1] < tpl.shape[1]:
            return None
        res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (bx, by) = cv2.minMaxLoc(res)
        sx = _parabola(res[by, bx - 1], res[by, bx], res[by, bx + 1]) if 0 < bx < res.shape[1] - 1 else 0.0
        sy = _parabola(res[by - 1, bx], res[by, bx], res[by + 1, bx]) if 0 < by < res.shape[0] - 1 else 0.0
        xr = x0 + bx + sx + hx + (xl - xi) - ox
        yr = y0 + by + sy + hy + (yl - yi) - oy
        return float(xr), float(yr), float(score)


def _parabola(a, b, c):
    """Sub-pixel peak offset of three samples (−1, 0, +1)."""
    den = a - 2 * b + c
    return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def disparity_range_from_matches(rp, ptsL, ptsR, inliers):
    """Uses the SIFT inliers (in rectified coordinates) to set a sensible
    disparity search range for the NCC matcher and for SGBM."""
    rl = rp.left_to_rect(ptsL[inliers])
    rr = rp.right_to_rect(ptsR[inliers])
    good = (np.abs(rl[:, 1] - rr[:, 1]) < 2.0) & (rl[:, 0] - rr[:, 0] > 0)
    rp.feat_left, rp.feat_right = rl[good], rr[good]      # used by object_disparity_plane()
    d = rl[:, 0] - rr[:, 0]
    d = d[d > 0]
    if len(d) < 10:
        w = rp.size[0]
        rp.d_range = (1.0, 0.6 * w)
        return 1.0, 0.6 * w, None
    lo, hi = np.percentile(d, [1, 99])
    row_err = np.median(np.abs(rl[:, 1] - rr[:, 1]))
    rp.d_range = (max(1.0, 0.6 * lo), 1.4 * hi + 10)
    return rp.d_range[0], rp.d_range[1], float(row_err)


# ---------------------------------------------------------------------------
# Shape measurements in 3-D
# ---------------------------------------------------------------------------

def fit_plane(P):
    c = P.mean(axis=0)
    _, s, Vt = np.linalg.svd(P - c)
    return c, Vt[0], Vt[1], Vt[2], s


def fit_circle_3d(P):
    """Plane fit (SVD) then algebraic (Kasa) circle fit in that plane.
    Returns centre (3,), radius, plane normal, rms distance of points from the circle."""
    c, u, v, n, _ = fit_plane(P)
    q = np.column_stack([(P - c) @ u, (P - c) @ v])
    A = np.column_stack([2 * q[:, 0], 2 * q[:, 1], np.ones(len(q))])
    b = (q ** 2).sum(axis=1)
    (a0, b0, c0), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = float(np.sqrt(c0 + a0 ** 2 + b0 ** 2))
    centre = c + a0 * u + b0 * v
    rms = float(np.sqrt(np.mean((np.linalg.norm(q - [a0, b0], axis=1) - r) ** 2)))
    return centre, r, (u, v, n), rms


def measure_shape(P, shape):
    """P: (N, 3) points in mm, in the order they were clicked."""
    P = np.asarray(P, dtype=np.float64)
    N = len(P)
    edges = [float(np.linalg.norm(P[(i + 1) % N] - P[i])) for i in range(N)]
    out = {"shape": shape, "n_points": N}
    if shape == "rectangle":
        if N != 4:
            raise ValueError("A rectangle needs exactly 4 corners, clicked in order around it.")
        out["edges_mm"] = edges
        out["dimensions"] = {"width_mm": (edges[0] + edges[2]) / 2,
                             "height_mm": (edges[1] + edges[3]) / 2}
    elif shape == "circle":
        if N < 2:
            raise ValueError("A circle needs 2 points (diameter ends) or 3+ rim points.")
        if N == 2:
            out["dimensions"] = {"diameter_mm": edges[0]}
        else:
            centre, r, _, rms = fit_circle_3d(P)
            out["dimensions"] = {"diameter_mm": 2 * r}
            out["circle_centre_mm"] = centre.tolist()
            out["circle_fit_rms_mm"] = rms
    elif shape == "polygon":
        if N < 3:
            raise ValueError("A polygon needs at least 3 vertices.")
        out["edges_mm"] = edges
        out["dimensions"] = {f"edge_{i + 1}-{(i + 1) % N + 1}_mm": e for i, e in enumerate(edges)}
        c, u, v, n, _ = fit_plane(P)
        q = np.column_stack([(P - c) @ u, (P - c) @ v])
        area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
        out["perimeter_mm"] = float(sum(edges))
        out["area_mm2"] = float(area)
    else:
        raise ValueError(f"Unknown shape {shape}")
    return out


# ---------------------------------------------------------------------------
# Interactive clicking (same style as module2/objects/measureObject.py)
# ---------------------------------------------------------------------------

def collect_points(img, title, min_pts=1, max_pts=None, existing=None, max_display=1000,
                   labels=None):
    """Click points on an image.  Left click = add, 'u' = undo,
    ENTER or 'q' = done, ESC = cancel.  Returns full-resolution (N, 2) floats."""
    h, w = img.shape[:2]
    s = min(1.0, max_display / max(h, w))
    disp = cv2.resize(img, (round(w * s), round(h * s))) if s < 1 else img.copy()
    pts = []

    def cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and (max_pts is None or len(pts) < max_pts):
            pts.append((x / s, y / s))

    win = title
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, cb)
    while True:
        vis = disp.copy()
        if existing is not None:
            for i, (x, y) in enumerate(existing):
                cv2.drawMarker(vis, (int(x * s), int(y * s)), (0, 200, 255), cv2.MARKER_CROSS, 14, 2)
        for i, (x, y) in enumerate(pts):
            p = (int(x * s), int(y * s))
            cv2.circle(vis, p, 5, (0, 0, 255), -1)
            txt = str(i + 1) if labels is None or i >= len(labels) else f"{i + 1}:{labels[i]}"
            cv2.putText(vis, txt, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(pts) > 1:
            cv2.polylines(vis, [np.int32([(x * s, y * s) for x, y in pts])], False, (0, 255, 0), 1)
        if labels is not None and len(pts) < len(labels):
            cv2.putText(vis, f"Click: {labels[len(pts)]}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("u") and pts:
            pts.pop()
        elif k in (13, 10, ord("q")) and len(pts) >= min_pts:
            break
        elif k == 27:
            cv2.destroyWindow(win)
            return None
    cv2.destroyWindow(win)
    return np.float64(pts)


def confirm_matches(imgR, ptsR, title):
    """Shows the automatic matches in the right image.
    ENTER = accept, 'm' = click all right-image points by hand instead."""
    h, w = imgR.shape[:2]
    s = min(1.0, 1000 / max(h, w))
    vis = cv2.resize(imgR, (round(w * s), round(h * s))) if s < 1 else imgR.copy()
    for i, (x, y) in enumerate(ptsR):
        if np.isnan(x):
            continue
        p = (int(x * s), int(y * s))
        cv2.circle(vis, p, 5, (0, 255, 0), -1)
        cv2.putText(vis, str(i + 1), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(vis, "ENTER = matches OK   m = click them myself", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow(title, vis)
    while True:
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10, ord("q")):
            cv2.destroyWindow(title)
            return True
        if k == ord("m"):
            cv2.destroyWindow(title)
            return False


# ---------------------------------------------------------------------------
# Triangulating a list of clicked points
# ---------------------------------------------------------------------------

def fit_disparity_plane(xy, d, tol):
    """Robust fit of d = a x + b y + c. Returns (coeffs, inlier mask) or (None, None)."""
    n = len(d)
    if n < 3:
        return None, None
    if n == 3:
        med = np.median(d)
        return np.array([0.0, 0.0, med]), np.abs(d - med) <= tol(med)
    best = None
    A = np.column_stack([xy, np.ones(n)])
    import itertools
    for idx in itertools.combinations(range(n), 3):
        try:
            c = np.linalg.solve(A[list(idx)], d[list(idx)])
        except np.linalg.LinAlgError:
            continue
        inl = np.abs(A @ c - d) <= tol(np.median(d))
        if best is None or inl.sum() > best[1].sum():
            best = (c, inl)
    if best is None or best[1].sum() < 3:
        med = np.median(d)
        return np.array([0.0, 0.0, med]), np.abs(d - med) <= tol(med)
    c, inl = best
    c, *_ = np.linalg.lstsq(A[inl], d[inl], rcond=None)
    return c, np.abs(A @ c - d) <= tol(np.median(d))


def object_disparity_plane(rp, poly, shrink=0.15, min_feats=10, tol=1.0, iters=400):
    """RANSAC fit of d = a x + b y + c to the SIFT matches that fall inside the
    clicked shape (shrunk towards its centre so edge features on the
    background are excluded). Returns (coeffs, n_inliers) or (None, n)."""
    if rp.feat_left is None or len(poly) < 3:
        return None, 0
    poly = np.float64(poly)
    c0 = poly.mean(axis=0)
    hull = cv2.convexHull(np.float32(c0 + (1 - shrink) * (poly - c0))).reshape(-1, 2)
    inside = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), False) > 0
                       for x, y in rp.feat_left], bool)
    xy = rp.feat_left[inside]
    d = xy[:, 0] - rp.feat_right[inside][:, 0]
    # extra support: corners inside the shape matched with a small window
    mask = np.zeros(rp.grayL.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round(hull)), 255)
    corners = cv2.goodFeaturesToTrack(rp.grayL.astype(np.uint8), 300, 0.01, 3, mask=mask)
    if corners is not None and rp.d_range is not None:
        half = max(5, int(round(max(rp.size) / 220)))
        ex_xy, ex_d = [], []
        for x, y in corners.reshape(-1, 2):
            m = rp.match_point(float(x), float(y), rp.d_range, half=half, band=2)
            if m is not None and m[2] > 0.85 and abs(m[1] - y) < 1.5:
                ex_xy.append((x, y))
                ex_d.append(x - m[0])
        if ex_xy:
            xy = np.vstack([xy, np.float64(ex_xy)])
            d = np.concatenate([d, np.float64(ex_d)])
    if len(d) < min_feats:
        return None, int(len(d))
    A = np.column_stack([xy, np.ones(len(d))])
    rng = np.random.default_rng(0)
    best = None
    for _ in range(iters):
        idx = rng.choice(len(d), 3, replace=False)
        try:
            c = np.linalg.solve(A[idx], d[idx])
        except np.linalg.LinAlgError:
            continue
        inl = np.abs(A @ c - d) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < max(min_feats, 0.4 * len(d)):
        return None, 0 if best is None else int(best.sum())
    c, *_ = np.linalg.lstsq(A[best], d[best], rcond=None)
    return c, int(best.sum())


def fix_outliers(rp, rows, centre, use_features=True):
    ok = [r for r in rows if r.get("ok")]
    if len(ok) < 3:
        return
    xy = np.float64([r["rect_left"] for r in ok])
    d = np.float64([r["rect_left"][0] - r["rect_right"][0] for r in ok])
    tol = lambda m: 0.04 * abs(m) + 1.5
    c, n_feat = object_disparity_plane(rp, xy) if use_features else (None, 0)
    if c is not None:
        rp.last_plane = {"coeffs": c.tolist(), "sift_inliers": n_feat}
        inl = np.abs(np.column_stack([xy, np.ones(len(d))]) @ c - d) <= 0.015 * np.median(d) + 1.0
    else:
        rp.last_plane = None
        c, inl = fit_disparity_plane(xy, d, tol)
        if c is None or inl.sum() < max(3, (len(ok) + 1) // 2):
            return                               # no consistent majority: leave as is
    for r, good in zip(ok, inl):
        if good:
            continue
        xl, yl = r["rect_left"]
        pred = c[0] * xl + c[1] * yl + c[2]
        m = None if rp.last_plane else rp.match_point(xl, yl, (pred - tol(pred), pred + tol(pred)), toward=centre)
        if rp.last_plane:
            r["rect_right"] = [xl - pred, yl]
            r["ncc_disparity_px"] = float(d[ok.index(r)])
            r["source"] = (f"object disparity plane from {rp.last_plane['sift_inliers']} feature matches "
                           f"(NCC disagreed)")
        elif m is not None and m[2] >= 0.7:
            r["rect_right"] = [m[0], m[1]]
            r["ncc"] = m[2]
            r["source"] = "auto (NCC, re-matched near the object's disparity plane)"
        else:
            r["rect_right"] = [xl - pred, yl]
            r["ncc"] = float("nan")
            r["source"] = "predicted from the object's disparity plane (no reliable match)"


def snap_to_plane(rp, rows, use_features=True):
    """Puts every clicked point on ONE plane through the object.

    Depth from one point is much noisier than its sideways position
    (dZ ~ Z^2/(f B) per pixel of disparity, dX ~ Z/f), so a 3-D circle or
    polygon fitted to separately triangulated points can come out tilted and
    far too big. For a flat object the disparity is d = a x + b y + c in the
    rectified image. That plane is fitted to the many feature points inside
    the object (or, if there are too few, robustly to the clicked points),
    and each clicked point gets the disparity of the plane at its pixel --
    i.e. its viewing ray is intersected with the object's plane."""
    ok = [r for r in rows if r.get("ok")]
    if len(ok) < 3:
        return rows, None
    xy = np.float64([r["rect_left"] for r in ok])
    d = np.float64([r["disparity_px"] for r in ok])
    c, n_feat = object_disparity_plane(rp, xy) if use_features else (None, 0)
    if c is not None:
        src = f"{n_feat} feature points inside the object"
    else:
        c, keep = fit_disparity_plane(xy, d, lambda m: 0.01 * abs(m) + 1.0)
        if c is None or keep.sum() < 3:
            return rows, None
        src = f"{int(keep.sum())} of {len(d)} clicked points that agree on one plane"
    for r in ok:
        xl, yl = r["rect_left"]
        dn = float(c[0] * xl + c[1] * yl + c[2])
        P, _ = rp.rect_point_to_3d(xl, yl, xl - dn)
        if P is None:
            continue
        r["disparity_matched_px"] = r["disparity_px"]
        r["disparity_px"] = dn
        r["rect_right"] = [xl - dn, r["rect_right"][1]]
        r["right_px"] = rp.rect_to_original([[xl - dn, yl]], "R")[0].tolist()
        r["X_mm"], r["Y_mm"], r["Z_mm"] = (float(v) for v in P)
    return rows, {"source": src, "coeffs": c.tolist()}


def triangulate_clicks(rp, ptsL, d_range, ptsR_manual=None, inward=True, use_features=True, half=None, band=3):
    """ptsL: clicked points in the ORIGINAL left image.
    inward       : move each matching window towards the shape's centre (objects
                   in front of a background). Use False for room corners, which
                   are concave (no depth jump) and whose texture is AT the corner.
    use_features : allow the feature-based disparity plane of the object to
                   overrule points that disagree with it (flat objects).
    If ptsR_manual is given (clicked in the original right image) those are used,
    otherwise the match is found automatically along the rectified row.
    Returns a list of dicts with every intermediate value."""
    rectL = rp.left_to_rect(ptsL)
    rectR_manual = rp.right_to_rect(ptsR_manual) if ptsR_manual is not None else None
    centre = rectL.mean(axis=0) if (inward and len(rectL) >= 2) else None
    rows = []
    for i, (xl, yl) in enumerate(rectL):
        if rectR_manual is not None:
            xr, yr = rectR_manual[i]
            score = float("nan")
            source = "manual"
        else:
            m = rp.match_point(xl, yl, d_range, half=half, toward=centre, band=band)
            if m is None:
                rows.append({"ok": False, "index": i + 1})
                continue
            xr, yr, score = m
            source = "auto (NCC)"
        rows.append({"ok": True, "index": i + 1, "source": source, "rect_left": [float(xl), float(yl)],
                     "rect_right": [float(xr), float(yr)], "ncc": score})

    # Consistency check. For a flat object the disparity in a rectified pair is
    # an affine function of image position, d = a x + b y + c (a plane maps to a
    # plane in (x, y, d) space). The plane is fitted robustly to the matched
    # points; a point that disagrees (usually a low-texture patch that locked
    # onto the background) is searched again close to the predicted disparity,
    # or, if that still fails, given the predicted disparity.
    if rectR_manual is None:
        fix_outliers(rp, rows, centre, use_features)

    out = []
    for r, (xl, yl), i in zip(rows, rectL, range(len(rows))):
        if not r.get("ok"):
            out.append(r)
            continue
        xr, yr = r["rect_right"]
        score, source = r["ncc"], r["source"]
        P, d = rp.rect_point_to_3d(xl, yl, xr)
        origR = rp.rect_to_original([[xr, yr]], "R")[0]
        out.append({
            "ok": P is not None, "index": i + 1, "source": source,
            "left_px": [float(ptsL[i][0]), float(ptsL[i][1])],
            "right_px": [float(origR[0]), float(origR[1])],
            "rect_left": [float(xl), float(yl)], "rect_right": [float(xr), float(yr)],
            "row_difference_px": float(yr - yl), "ncc": score,
            "disparity_px": float(d),
            "X_mm": None if P is None else float(P[0]),
            "Y_mm": None if P is None else float(P[1]),
            "Z_mm": None if P is None else float(P[2]),
        })
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def draw_measurement(img, ptsL, result, P3d=None, rp=None, colour=(0, 255, 0)):
    """Draws the clicked shape with each edge length (mm) on the left image."""
    vis = img.copy()
    h, w = vis.shape[:2]
    th = max(2, w // 500)
    fs = max(0.6, w / 1600)
    pts = np.int32(np.round(ptsL))
    shape = result["shape"]
    if shape in ("rectangle", "polygon"):
        cv2.polylines(vis, [pts], True, colour, th)
        for i, e in enumerate(result["edges_mm"]):
            a, b = ptsL[i], ptsL[(i + 1) % len(ptsL)]
            mid = (int((a[0] + b[0]) / 2), int((a[1] + b[1]) / 2))
            _label(vis, f"{e:.0f} mm", mid, fs, th)
    elif shape == "circle" and rp is not None and P3d is not None and len(P3d) >= 3:
        centre, r, (u, v, n), _ = fit_circle_3d(np.asarray(P3d))
        ang = np.linspace(0, 2 * np.pi, 120)
        ring = centre + r * (np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v))
        ring_px = rp.rect_to_original(rp.project_rect_left(ring), "L")
        cv2.polylines(vis, [np.int32(np.round(ring_px))], True, colour, th)
        c_px = rp.rect_to_original(rp.project_rect_left(centre[None]), "L")[0]
        _label(vis, f"D = {2 * r:.0f} mm", (int(c_px[0]), int(c_px[1])), fs, th)
    elif shape == "circle":
        cv2.line(vis, tuple(pts[0]), tuple(pts[1]), colour, th)
        _label(vis, f"D = {result['dimensions']['diameter_mm']:.0f} mm",
               tuple(((pts[0] + pts[1]) // 2).tolist()), fs, th)
    for i, p in enumerate(pts):
        cv2.circle(vis, tuple(p), 3 * th, (0, 0, 255), -1)
        cv2.putText(vis, str(i + 1), (p[0] + 4 * th, p[1] - 4 * th), cv2.FONT_HERSHEY_SIMPLEX,
                    fs, (0, 0, 255), th)
    return vis


def _label(img, text, org, fs, th):
    cv2.putText(img, text, (org[0] + 6, org[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 3)
    cv2.putText(img, text, (org[0] + 6, org[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), th)


def draw_rectified_pair(rp, rows, max_width=1800):
    """Side-by-side rectified views with horizontal lines (matches lie on the
    same row) and the matched points."""
    pair = np.hstack([rp.rectL, rp.rectR])
    w = rp.size[0]
    th = max(1, w // 600)
    for y in np.linspace(0, rp.size[1] - 1, 25).astype(int):
        cv2.line(pair, (0, y), (pair.shape[1], y), (255, 200, 0), th)
    for r in rows:
        if not r.get("ok"):
            continue
        a = tuple(np.int32(np.round(r["rect_left"])))
        b = (int(round(r["rect_right"][0])) + w, int(round(r["rect_right"][1])))
        cv2.circle(pair, a, 4 * th, (0, 0, 255), -1)
        cv2.circle(pair, b, 4 * th, (0, 255, 0), -1)
        cv2.line(pair, a, b, (0, 255, 255), th)
    s = min(1.0, max_width / pair.shape[1])
    if s < 1:
        pair = cv2.resize(pair, (round(pair.shape[1] * s), round(pair.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return pair


def depth_map_figure(rp, d_range, out_path, work_width=900):
    """Dense disparity (SGBM) -> depth Z = f B / d, saved with a colour bar in mm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = min(1.0, work_width / rp.size[0])
    gl = cv2.resize(rp.rectL, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gr = cv2.resize(rp.rectR, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gl = cv2.cvtColor(gl, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(gr, cv2.COLOR_BGR2GRAY)
    dmin = int(max(0, np.floor(d_range[0] * s)))
    ndisp = int(np.ceil((d_range[1] * s - dmin) / 16.0) * 16)
    ndisp = max(16, min(ndisp, 16 * 40))
    bs = 7
    sgbm = cv2.StereoSGBM_create(minDisparity=dmin, numDisparities=ndisp, blockSize=bs,
                                 P1=8 * bs * bs, P2=32 * bs * bs, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    valid = disp > dmin
    Z = np.full(disp.shape, np.nan, np.float32)
    Z[valid] = (rp.f * s) * rp.B / disp[valid]
    lo, hi = np.nanpercentile(Z, [0.5, 99.5]) if valid.any() else (0, 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.5 * gl.shape[0] / gl.shape[1] + 0.6))
    ax[0].imshow(cv2.cvtColor(cv2.resize(rp.rectL, None, fx=s, fy=s), cv2.COLOR_BGR2RGB))
    ax[0].set_title("Rectified left view")
    im = ax[1].imshow(Z, cmap="turbo", vmin=lo, vmax=hi)
    ax[1].set_title("Depth Z = f B / d  (mm)")
    for a in ax:
        a.axis("off")
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.02, label="Z (mm)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def save_json(obj, path):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p
