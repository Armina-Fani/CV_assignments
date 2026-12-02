/* ============================================================================
   CSc 8830 - Computer Vision | Module 7 (web demos)
     Problem 1: object size from calibrated stereo (two photos)
     Problem 3: room dimensions from a stereo video (two frames of a slide)

   Browser version of stereo_core.py / stereo_measure.py / room_dimensions.py.
   Plain JavaScript (no OpenCV.js):
     1. corners in both images, matched by normalised cross-correlation (NCC)
     2. calibrated relative pose: RANSAC 8-point on normalised coordinates
        -> essential matrix E = [t]x R -> 4 (R, t) candidates -> cheirality,
        then a non-linear refinement of R, t on the Sampson error
     3. |t| = measured baseline B (scale)
     4. each clicked point is searched along its epipolar line, which is
        parameterised by inverse depth rho = 1/Z:
            x_R ~ R x_L + rho t      ->  best NCC gives rho, so Z = 1/rho
        then X = x Z, Y = y Z (x, y = undistorted normalised coordinates)
     5. 3-D distances -> rectangle / circle / polygon sizes, or room walls
   Convention (same as OpenCV): X_R = R X_L + t.
   ========================================================================== */

"use strict";

const M7 = (() => {

// ---------------------------------------------------------------------------
// Small linear algebra
// ---------------------------------------------------------------------------
const LA = {
  mul(A, B) {                                   // general matrix product
    const n = A.length, m = B[0].length, k = B.length;
    const C = Array.from({ length: n }, () => new Array(m).fill(0));
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
      let s = 0; for (let r = 0; r < k; r++) s += A[i][r] * B[r][j]; C[i][j] = s;
    }
    return C;
  },
  mv(A, v) { return A.map(r => r.reduce((s, a, i) => s + a * v[i], 0)); },
  T(A) { return A[0].map((_, j) => A.map(r => r[j])); },
  dot(a, b) { return a.reduce((s, v, i) => s + v * b[i], 0); },
  cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; },
  norm(a) { return Math.sqrt(LA.dot(a, a)); },
  sub(a, b) { return a.map((v, i) => v - b[i]); },
  add(a, b) { return a.map((v, i) => v + b[i]); },
  scale(a, s) { return a.map(v => v * s); },
  det3(M) {
    return M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
      M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  },
  skew(t) { return [[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]; },
  eye(n) { return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => +(i === j))); },
  // Jacobi eigen-decomposition of a symmetric matrix: values ascending, vectors as columns
  eigSym(S) {
    const n = S.length, A = S.map(r => r.slice()), V = LA.eye(n);
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
      if (off < 1e-22) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
        }
      }
    }
    const idx = [...Array(n).keys()].sort((a, b) => A[a][a] - A[b][b]);
    return { values: idx.map(i => A[i][i]), vectors: V.map(r => idx.map(i => r[i])) };
  },
  // SVD of a 3x3 matrix: M = U diag(S) V^T, S descending
  svd3(M) {
    const { values, vectors } = LA.eigSym(LA.mul(LA.T(M), M));
    const order = [2, 1, 0];
    const V = vectors.map(r => order.map(i => r[i]));
    const S = order.map(i => Math.sqrt(Math.max(0, values[i])));
    const Vc = [0, 1, 2].map(j => V.map(r => r[j]));
    const Uc = [];
    for (let j = 0; j < 2; j++) {
      const u = LA.mv(M, Vc[j]);
      const n = LA.norm(u);
      Uc.push(n > 1e-12 ? LA.scale(u, 1 / n) : (j === 0 ? [1, 0, 0] : [0, 1, 0]));
    }
    Uc.push(LA.cross(Uc[0], Uc[1]));
    return { U: LA.T(Uc), S, V };
  },
  solve(A, b) {                                 // Gaussian elimination with pivoting
    const n = A.length, M = A.map((r, i) => r.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      if (Math.abs(M[c][c]) < 1e-300) return null;
      for (let r = c + 1; r < n; r++) {
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) {
      let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r];
    }
    return x;
  },
  lstsq(A, b) { const At = LA.T(A); return LA.solve(LA.mul(At, A), LA.mv(At, b)); },
  rodrigues(r) {
    const th = LA.norm(r);
    if (th < 1e-12) return LA.eye(3);
    const k = LA.scale(r, 1 / th), K = LA.skew(k), K2 = LA.mul(K, K), s = Math.sin(th), c = 1 - Math.cos(th);
    return [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) + s * K[i][j] + c * K2[i][j]));
  },
  rotVec(R) {
    const c = Math.max(-1, Math.min(1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2)), th = Math.acos(c);
    if (th < 1e-9) return [0, 0, 0];
    const v = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]];
    return LA.scale(v, th / (2 * Math.sin(th)));
  },
};
const deg = r => r * 180 / Math.PI;

// ---------------------------------------------------------------------------
// Camera model (pinhole + Brown-Conrady distortion, same as OpenCV)
// ---------------------------------------------------------------------------
class Camera {
  constructor({ fx, fy, cx, cy, dist }) {
    Object.assign(this, { fx, fy, cx, cy });
    this.d = (dist || [0, 0, 0, 0, 0]).concat([0, 0, 0, 0, 0]).slice(0, 5);
  }
  distort(x, y) {
    const [k1, k2, p1, p2, k3] = this.d, r2 = x * x + y * y;
    const rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
    return [x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y];
  }
  // pixel -> undistorted normalised coordinates (iterative, like cv2.undistortPoints)
  norm(u, v) {
    const xd = (u - this.cx) / this.fx, yd = (v - this.cy) / this.fy;
    let x = xd, y = yd;
    const [k1, k2, p1, p2, k3] = this.d;
    for (let i = 0; i < 20; i++) {
      const r2 = x * x + y * y, rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
      const dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x), dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
      x = (xd - dx) / rad; y = (yd - dy) / rad;
    }
    return [x, y];
  }
  pix(x, y) { const [a, b] = this.distort(x, y); return [this.fx * a + this.cx, this.fy * b + this.cy]; }
  projectPoint(X) { return this.pix(X[0] / X[2], X[1] / X[2]); }
}

// ---------------------------------------------------------------------------
// Grey images, sampling, NCC
// ---------------------------------------------------------------------------
function grayFromCanvas(c) {
  const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
  const g = new Float32Array(c.width * c.height);
  for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = 0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2];
  return { w: c.width, h: c.height, data: g };
}
function drawScaled(src, w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, w, h);
  return c;
}
function bil(g, x, y) {
  if (x < 0 || y < 0 || x > g.w - 1.001 || y > g.h - 1.001) return NaN;
  const x0 = x | 0, y0 = y | 0, ax = x - x0, ay = y - y0, i = y0 * g.w + x0, D = g.data;
  return (D[i] * (1 - ax) + D[i + 1] * ax) * (1 - ay) + (D[i + g.w] * (1 - ax) + D[i + g.w + 1] * ax) * ay;
}
function template(g, x, y, half) {
  const n = (2 * half + 1) ** 2, t = new Float32Array(n);
  let k = 0, s = 0, s2 = 0;
  for (let dy = -half; dy <= half; dy++) for (let dx = -half; dx <= half; dx++) {
    const v = bil(g, x + dx, y + dy);
    if (Number.isNaN(v)) return null;
    t[k++] = v; s += v; s2 += v * v;
  }
  const m = s / n, sd = Math.sqrt(Math.max(1e-9, s2 / n - m * m));
  for (let i = 0; i < n; i++) t[i] = (t[i] - m) / sd;
  return { t, half, sd };
}
function ncc(tpl, g, x, y) {
  const h = tpl.half, n = tpl.t.length;
  let s = 0, s2 = 0, st = 0, k = 0;
  for (let dy = -h; dy <= h; dy++) for (let dx = -h; dx <= h; dx++) {
    const v = bil(g, x + dx, y + dy);
    if (Number.isNaN(v)) return -2;
    s += v; s2 += v * v; st += v * tpl.t[k++];
  }
  const m = s / n, sd = Math.sqrt(Math.max(1e-9, s2 / n - m * m));
  return st / (n * sd);                    // sum(t) = 0, so the mean of the window drops out
}
const parab = (a, b, c) => { const d = a - 2 * b + c; return Math.abs(d) < 1e-12 ? 0 : Math.max(-0.5, Math.min(0.5, 0.5 * (a - c) / d)); };

// Shi-Tomasi corners with a grid so they spread over the image
function corners(g, grid = 20, perCell = 4) {
  const { w, h, data: D } = g, n = w * h;
  const xx = new Float32Array(n), yy = new Float32Array(n), xy = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    const gx = (D[i - w + 1] + 2 * D[i + 1] + D[i + w + 1]) - (D[i - w - 1] + 2 * D[i - 1] + D[i + w - 1]);
    const gy = (D[i + w - 1] + 2 * D[i + w] + D[i + w + 1]) - (D[i - w - 1] + 2 * D[i - w] + D[i - w + 1]);
    xx[i] = gx * gx; yy[i] = gy * gy; xy[i] = gx * gy;
  }
  const box = a => {                        // 5x5 box sum (separable)
    const t = new Float32Array(n), o = new Float32Array(n);
    for (let y = 0; y < h; y++) for (let x = 2; x < w - 2; x++) { const i = y * w + x; t[i] = a[i - 2] + a[i - 1] + a[i] + a[i + 1] + a[i + 2]; }
    for (let y = 2; y < h - 2; y++) for (let x = 0; x < w; x++) { const i = y * w + x; o[i] = t[i - 2 * w] + t[i - w] + t[i] + t[i + w] + t[i + 2 * w]; }
    return o;
  };
  const A = box(xx), B = box(yy), C = box(xy), S = new Float32Array(n);
  let mx = 0;
  for (let i = 0; i < n; i++) {
    const a = A[i], b = B[i], c = C[i];
    S[i] = (a + b) / 2 - Math.sqrt(((a - b) / 2) ** 2 + c * c);
    if (S[i] > mx) mx = S[i];
  }
  const cw = w / grid, ch = h / grid, cells = Array.from({ length: grid * grid }, () => []);
  const m = 12;
  for (let y = m; y < h - m; y++) for (let x = m; x < w - m; x++) {
    const i = y * w + x, s = S[i];
    if (s < 0.005 * mx) continue;
    if (s < S[i - 1] || s < S[i + 1] || s < S[i - w] || s < S[i + w] || s < S[i - w - 1] || s < S[i - w + 1] || s < S[i + w - 1] || s < S[i + w + 1]) continue;
    cells[Math.min(grid - 1, (y / ch) | 0) * grid + Math.min(grid - 1, (x / cw) | 0)].push({ x, y, s });
  }
  const out = [];
  for (const c of cells) { c.sort((a, b) => b.s - a.s); out.push(...c.slice(0, perCell)); }
  return out;
}

// ---------------------------------------------------------------------------
// Two-view geometry
// ---------------------------------------------------------------------------
function eightPoint(a, b, idx) {               // E from normalised matches: x_b^T E x_a = 0
  const M = Array.from({ length: 9 }, () => new Array(9).fill(0));
  for (const i of idx) {
    const [x1, y1] = a[i], [x2, y2] = b[i];
    const r = [x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1];
    for (let p = 0; p < 9; p++) for (let q = 0; q < 9; q++) M[p][q] += r[p] * r[q];
  }
  const { vectors } = LA.eigSym(M);
  const f = vectors.map(r => r[0]);
  const E = [[f[0], f[1], f[2]], [f[3], f[4], f[5]], [f[6], f[7], f[8]]];
  const { U, V } = LA.svd3(E);
  return LA.mul(LA.mul(U, [[1, 0, 0], [0, 1, 0], [0, 0, 0]]), LA.T(V));
}
function sampson(E, p, q) {                    // first-order geometric error (normalised units)
  const x1 = [p[0], p[1], 1], x2 = [q[0], q[1], 1];
  const Ex1 = LA.mv(E, x1), Etx2 = LA.mv(LA.T(E), x2);
  const num = LA.dot(x2, Ex1);
  return num / Math.sqrt(Ex1[0] ** 2 + Ex1[1] ** 2 + Etx2[0] ** 2 + Etx2[1] ** 2 + 1e-30);
}
function triangulateN(R, t, p, q) {            // least squares, X_L in left-camera coordinates
  const A = [[1, 0, -p[0]], [0, 1, -p[1]],
    [R[0][0] - q[0] * R[2][0], R[0][1] - q[0] * R[2][1], R[0][2] - q[0] * R[2][2]],
    [R[1][0] - q[1] * R[2][0], R[1][1] - q[1] * R[2][1], R[1][2] - q[1] * R[2][2]]];
  const b = [0, 0, q[0] * t[2] - t[0], q[1] * t[2] - t[1]];
  return LA.lstsq(A, b);
}
function decomposeE(E, a, b, idx) {
  const { U, V } = LA.svd3(E);
  const W = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];
  let best = null;
  for (const Wm of [W, LA.T(W)]) {
    let R = LA.mul(LA.mul(U, Wm), LA.T(V));
    if (LA.det3(R) < 0) R = R.map(r => r.map(v => -v));
    for (const sgn of [1, -1]) {
      const t = [U[0][2] * sgn, U[1][2] * sgn, U[2][2] * sgn];
      let good = 0;
      for (const i of idx) {
        const X = triangulateN(R, t, a[i], b[i]);
        if (!X) continue;
        const Xr = LA.add(LA.mv(R, X), t);
        if (X[2] > 0 && Xr[2] > 0) good++;
      }
      if (!best || good > best.good) best = { R, t, good };
    }
  }
  return best;
}
function poseParams(R, t) {
  const r = LA.rotVec(R), tt = LA.scale(t, 1 / LA.norm(t));
  return [...r, Math.acos(Math.max(-1, Math.min(1, tt[2]))), Math.atan2(tt[1], tt[0])];
}
function poseFrom(x) {
  const R = LA.rodrigues(x.slice(0, 3));
  return { R, t: [Math.sin(x[3]) * Math.cos(x[4]), Math.sin(x[3]) * Math.sin(x[4]), Math.cos(x[3])] };
}
// Levenberg-Marquardt on the Huber-weighted Sampson error (5 parameters)
function refinePose(R, t, a, b, idx, f) {
  let x = poseParams(R, t);
  const resid = x => { const p = poseFrom(x), E = LA.mul(LA.skew(p.t), p.R); return idx.map(i => sampson(E, a[i], b[i]) * f); };
  const cost = r => r.reduce((s, v) => s + (Math.abs(v) <= 1 ? v * v : 2 * Math.abs(v) - 1), 0);
  let r = resid(x), c = cost(r), lam = 1e-3;
  for (let it = 0; it < 40; it++) {
    const w = r.map(v => (Math.abs(v) <= 1 ? 1 : 1 / Math.abs(v)));
    const J = [];
    for (let k = 0; k < 5; k++) {
      const xp = x.slice(); xp[k] += 1e-6;
      const rp = resid(xp);
      J.push(rp.map((v, i) => (v - r[i]) / 1e-6));
    }
    const H = [0, 1, 2, 3, 4].map(p => [0, 1, 2, 3, 4].map(q => J[p].reduce((s, v, i) => s + w[i] * v * J[q][i], 0)));
    const g = [0, 1, 2, 3, 4].map(p => J[p].reduce((s, v, i) => s + w[i] * v * r[i], 0));
    let accepted = false, gain = 0;
    for (let tries = 0; tries < 8; tries++) {
      const Hd = H.map((row, i) => row.map((v, j) => v + (i === j ? lam * (H[i][i] + 1e-12) : 0)));
      const dx = LA.solve(Hd, g.map(v => -v));
      if (!dx) break;
      const xn = x.map((v, i) => v + dx[i]), rn = resid(xn), cn = cost(rn);
      if (cn < c) { gain = (c - cn) / c; x = xn; r = rn; c = cn; lam = Math.max(1e-7, lam / 5); accepted = true; break; }
      lam *= 10;
    }
    if (!accepted || gain < 1e-9) break;
  }
  return poseFrom(x);
}

// ---------------------------------------------------------------------------
// Stereo pair: pose + point matching along epipolar lines
// ---------------------------------------------------------------------------
class StereoPair {
  constructor(cam, cvL, cvR) {
    this.cam = cam;
    this.gL = grayFromCanvas(cvL); this.gR = grayFromCanvas(cvR);
    this.W = cvL.width; this.H = cvL.height;
    const s = Math.min(1, 640 / Math.max(this.W, this.H));
    this.sSmall = s;
    this.sL = grayFromCanvas(drawScaled(cvL, Math.round(this.W * s), Math.round(this.H * s)));
    this.sR = grayFromCanvas(drawScaled(cvR, Math.round(this.W * s), Math.round(this.H * s)));
    this.half = Math.max(7, Math.round(Math.max(this.W, this.H) / 110));
  }

  // --- feature matches (small images, refined at full working size) --------
  matchFeatures() {
    const cL = corners(this.sL), cR = corners(this.sR), r = 5;
    const desc = (g, c) => template(g, c.x, c.y, r);
    const dL = cL.map(c => desc(this.sL, c)), dR = cR.map(c => desc(this.sR, c));
    const w = this.sL.w, h = this.sL.h;
    const best = cL.map(() => ({ j: -1, s: -1, s2: -1 })), bestR = cR.map(() => ({ i: -1, s: -1 }));
    for (let i = 0; i < cL.length; i++) {
      if (!dL[i]) continue;
      for (let j = 0; j < cR.length; j++) {
        if (!dR[j]) continue;
        const dx = cR[j].x - cL[i].x, dy = cR[j].y - cL[i].y;
        if (dx < -0.6 * w || dx > 0.25 * w || Math.abs(dy) > 0.12 * h) continue;
        let s = 0; const a = dL[i].t, b = dR[j].t;
        for (let k = 0; k < a.length; k++) s += a[k] * b[k];
        s /= a.length;
        const B = best[i];
        if (s > B.s) { B.s2 = B.s; B.s = s; B.j = j; } else if (s > B.s2) B.s2 = s;
        if (s > bestR[j].s) bestR[j] = { i, s };
      }
    }
    const S = this.sSmall, m = [];
    for (let i = 0; i < cL.length; i++) {
      const B = best[i];
      if (B.j < 0 || B.s < 0.8 || B.s - B.s2 < 0.03 || bestR[B.j].i !== i) continue;
      // refine at working resolution: local NCC search +-4 px, then sub-pixel
      const xl = cL[i].x / S, yl = cL[i].y / S, x0 = cR[B.j].x / S, y0 = cR[B.j].y / S;
      const tpl = template(this.gL, xl, yl, 7);
      if (!tpl || tpl.sd < 3) continue;
      let bs = -2, bx = 0, by = 0; const R = Math.ceil(2 / S) + 2, grid = {};
      for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
        const v = ncc(tpl, this.gR, Math.round(x0) + dx, Math.round(y0) + dy);
        grid[dx + "," + dy] = v;
        if (v > bs) { bs = v; bx = dx; by = dy; }
      }
      if (bs < 0.8 || Math.abs(bx) === R || Math.abs(by) === R) continue;
      const g = (dx, dy) => grid[dx + "," + dy];
      const xr = Math.round(x0) + bx + parab(g(bx - 1, by), bs, g(bx + 1, by));
      const yr = Math.round(y0) + by + parab(g(bx, by - 1), bs, g(bx, by + 1));
      m.push({ xl, yl, xr, yr });
    }
    this.corners = cL.map(c => ({ x: c.x / S, y: c.y / S }));
    return m;
  }

  // --- relative pose -----------------------------------------------------------
  estimatePose(baseline, parallel) {
    const m = this.matchFeatures();
    this.matches = m;
    const a = m.map(p => this.cam.norm(p.xl, p.yl)), b = m.map(p => this.cam.norm(p.xr, p.yr));
    this.na = a; this.nb = b;
    const f = this.cam.fx, thr = 1.5 / f;
    let R, t, inl;
    if (parallel) {
      R = LA.eye(3); t = [-1, 0, 0];
      const E = LA.mul(LA.skew(t), R);
      inl = m.map((_, i) => i).filter(i => Math.abs(sampson(E, a[i], b[i])) < 4 * thr);
      this.method = "ideal sideways slide (R = I, t = [-B, 0, 0])";
    } else {
      if (m.length < 12) throw new Error(`only ${m.length} feature matches: use a more textured scene`);
      const all = m.map((_, i) => i);
      const count = (R, t, th) => { const E = LA.mul(LA.skew(t), R); return all.filter(i => Math.abs(sampson(E, a[i], b[i])) < th); };
      // The photos are taken by sliding the phone sideways, so the motion is
      // close to R = I, t = (-1, 0, 0). Scenes that are nearly one plane (an
      // object against a wall) make the linear 8-point method ambiguous, so
      // hypotheses that are not mostly sideways are rejected, and a robust
      // refinement started from the sideways prior is always tried as well.
      const plausible = (R, t) => Math.abs(t[0]) > 0.7 && deg(LA.norm(LA.rotVec(R))) < 20;
      const front = (R, t, ii) => ii.filter(i => {           // cheirality: in front of both cameras
        const X = triangulateN(R, t, a[i], b[i]);
        return X && X[2] > 0 && LA.add(LA.mv(R, X), t)[2] > 0;
      }).length;
      const cands = [];
      {                                                   // (a) from the sideways prior
        let R = LA.eye(3), t = [-1, 0, 0];
        for (const th of [12, 6, 3, 1.5]) {
          const ii = count(R, t, th / f);
          if (ii.length >= 8) ({ R, t } = refinePose(R, t, a, b, ii, f));
        }
        cands.push({ R, t });
      }
      let seed = 12345; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
      let best = null;                                    // (b) RANSAC 8-point
      for (let it = 0; it < 500; it++) {
        const s = new Set(); while (s.size < 8) s.add((rnd() * m.length) | 0);
        const E = eightPoint(a, b, [...s]);
        const ii = all.filter(i => Math.abs(sampson(E, a[i], b[i])) < thr);
        if (ii.length < 10 || (best && ii.length <= best.ii.length)) continue;
        const pose = decomposeE(E, a, b, ii);
        if (plausible(pose.R, pose.t)) best = { ii, pose };
      }
      if (best) {
        let { R, t } = refinePose(best.pose.R, best.pose.t, a, b, best.ii, f);
        cands.push({ R, t });
      }
      let win = null, swapped = 0;
      for (const c of cands) {
        let { R, t } = c, inlC = count(R, t, thr);
        for (let round = 0; round < 2 && inlC.length >= 8; round++) {
          ({ R, t } = refinePose(R, t, a, b, inlC, f));
          inlC = count(R, t, thr);
        }
        if (!plausible(R, t)) continue;
        // the Sampson error cannot tell +t from -t: cheirality decides the direction
        const negT = LA.scale(t, -1), fp = front(R, t, inlC), fn = front(R, negT, inlC);
        const moved = fn > fp ? { t: negT, f: fn, other: fp } : { t, f: fp, other: fn };
        const right = LA.mv(LA.T(R), moved.t)[0] < 0;          // camera centre -R^T t has x > 0
        if (right && (!win || inlC.length > win.inl.length)) win = { R, t: moved.t, inl: inlC };
        if (!right && moved.f > 0.6 * inlC.length) swapped = Math.max(swapped, moved.f);
      }
      if (!win || win.inl.length < 10)
        throw new Error(swapped ? "the camera seems to have moved LEFT between the left and right photo: swap them"
          : "could not find a consistent sideways camera motion");
      ({ R, t } = win); inl = win.inl;
      this.method = "essential matrix (8-point RANSAC + non-linear refinement, sideways-slide prior) and measured baseline";
    }
    const C2 = LA.scale(LA.mv(LA.T(R), t), -1);           // right camera centre
    if (C2[0] < 0) throw new Error("the RIGHT photo was taken to the LEFT of the left one: swap them");
    this.R = R; this.tUnit = t; this.B = baseline; this.t = LA.scale(t, baseline);
    this.inliers = inl;
    // inverse-depth range from the triangulated inliers
    const rhos = [];
    for (const i of inl) {
      const X = triangulateN(R, this.t, a[i], b[i]);
      if (X && X[2] > 0) rhos.push(1 / X[2]);
    }
    rhos.sort((x, y) => x - y);
    const q = p => rhos[Math.min(rhos.length - 1, Math.max(0, Math.round(p * (rhos.length - 1))))];
    this.rhoRange = rhos.length > 5 ? [0.6 * q(0.01), 1.5 * q(0.99)] : [1 / 20000, 1 / 200];
    this.rotationDeg = deg(LA.norm(LA.rotVec(R)));
    return this;
  }

  // a new baseline only rescales t (the motion itself is unchanged)
  setBaseline(B) {
    const k = this.B / B;
    this.B = B; this.t = LA.scale(this.tUnit, B);
    this.rhoRange = this.rhoRange.map(r => r * k);
  }

  // right-image pixel of left normalised point p at inverse depth rho
  rightPix(p, rho) {
    const v = LA.add(LA.mv(this.R, [p[0], p[1], 1]), LA.scale(this.t, rho));
    return this.cam.pix(v[0] / v[2], v[1] / v[2]);
  }
  pixPerRho() { return this.cam.fx * Math.hypot(this.t[0], this.t[1]) + 1e-9; }

  // epipolar search for left pixel (u, v)
  match(u, v, { toward = null, half = this.half, rhoRange = this.rhoRange, band = 2 } = {}) {
    let ox = 0, oy = 0;
    if (toward) {
      const dx = toward[0] - u, dy = toward[1] - v, n = Math.hypot(dx, dy);
      if (n > 1e-6) { const st = Math.min(1.2 * half, 0.8 * n); ox = dx / n * st; oy = dy / n * st; }
    }
    const tpl = template(this.gL, u + ox, v + oy, half);
    if (!tpl) return null;
    const pc = this.cam.norm(u + ox, v + oy);
    const [r0, r1] = rhoRange;
    const pa = this.rightPix(pc, r0), pb = this.rightPix(pc, r1);
    const steps = Math.max(8, Math.ceil(Math.hypot(pb[0] - pa[0], pb[1] - pa[1]) / 0.75));
    const dir = [pb[0] - pa[0], pb[1] - pa[1]], dl = Math.hypot(...dir) || 1, nrm = [-dir[1] / dl, dir[0] / dl];
    let best = { s: -2 }, scores = new Float32Array(steps + 1);
    for (let k = 0; k <= steps; k++) {
      const rho = r0 + (r1 - r0) * k / steps, [x, y] = this.rightPix(pc, rho);
      let sk = -2, off = 0;
      for (let o = -band; o <= band; o++) {
        const s = ncc(tpl, this.gR, x + o * nrm[0], y + o * nrm[1]);
        if (s > sk) { sk = s; off = o; }
      }
      scores[k] = sk;
      if (sk > best.s) best = { s: sk, k, off };
    }
    if (best.s < -1) return null;
    const k = best.k, sub = k > 0 && k < steps ? parab(scores[k - 1], scores[k], scores[k + 1]) : 0;
    const rho = r0 + (r1 - r0) * (k + sub) / steps;
    const p = this.cam.norm(u, v), [ur, vr] = this.rightPix(p, rho);
    return { rho, ur, vr, score: best.s, segment: [this.rightPix(p, r0), this.rightPix(p, r1)] };
  }

  point(u, v, rho) {                         // depth first, then X and Y
    const [x, y] = this.cam.norm(u, v), Z = 1 / rho;
    return [x * Z, y * Z, Z];
  }
  triangulatePix(u, v, ur, vr) {             // manual match: least-squares triangulation
    return triangulateN(this.R, this.t, this.cam.norm(u, v), this.cam.norm(ur, vr));
  }
}

// ---------------------------------------------------------------------------
// Robust "object plane": 1/Z is affine in (x, y) for points on a plane
// ---------------------------------------------------------------------------
function fitRhoPlane(xs, ys, rhos, tolFn, minIn = 3) {
  const n = rhos.length;
  if (n < 3) return null;
  let best = null;
  const tries = n <= 12 ? null : 300;
  const triples = [];
  if (tries === null) { for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) for (let k = j + 1; k < n; k++) triples.push([i, j, k]); }
  else { let seed = 7; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648; for (let q = 0; q < tries; q++) { const s = new Set(); while (s.size < 3) s.add((rnd() * n) | 0); triples.push([...s]); } }
  const med = [...rhos].sort((a, b) => a - b)[n >> 1];
  for (const tr of triples) {
    const c = LA.solve(tr.map(i => [xs[i], ys[i], 1]), tr.map(i => rhos[i]));
    if (!c) continue;
    const inl = rhos.map((r, i) => Math.abs(c[0] * xs[i] + c[1] * ys[i] + c[2] - r) <= tolFn(med));
    const cnt = inl.filter(Boolean).length;
    if (!best || cnt > best.cnt) best = { c, inl, cnt };
  }
  if (!best || best.cnt < minIn) return null;
  const idx = best.inl.map((v, i) => (v ? i : -1)).filter(i => i >= 0);
  const c = LA.lstsq(idx.map(i => [xs[i], ys[i], 1]), idx.map(i => rhos[i])) || best.c;
  return { c, inl: rhos.map((r, i) => Math.abs(c[0] * xs[i] + c[1] * ys[i] + c[2] - r) <= tolFn(med)), cnt: best.cnt };
}
function insidePoly(poly, x, y) {
  let ins = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) ins = !ins;
  }
  return ins;
}
function convexHull(P) {
  const p = P.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.reverse()) { while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

// Matches every clicked point and applies the consistency checks.
function solvePoints(sp, pts, opts) {
  const cen = pts.length >= 2 ? [pts.reduce((s, p) => s + p.u, 0) / pts.length, pts.reduce((s, p) => s + p.v, 0) / pts.length] : null;
  for (const p of pts) {
    if (p.manual) { p.X = sp.triangulatePix(p.u, p.v, p.ur, p.vr); p.source = "clicked by hand"; p.rho = p.X ? 1 / p.X[2] : NaN; continue; }
    const m = sp.match(p.u, p.v, { toward: opts.inward ? cen : null, half: opts.half });
    if (!m) { p.X = null; continue; }
    Object.assign(p, { ur: m.ur, vr: m.vr, rho: m.rho, score: m.score, segment: m.segment, source: "auto (NCC along epipolar line)" });
  }
  const auto = pts.filter(p => !p.manual && p.rho > 0);
  if (auto.length >= 3) {
    const onePx = 1 / sp.pixPerRho();
    let plane = null, label = "";
    if (opts.features && pts.length >= 3) {
      // support from features inside the clicked shape (shrunk 15 % towards its centre)
      const hull = convexHull(pts.map(p => [cen[0] + 0.85 * (p.u - cen[0]), cen[1] + 0.85 * (p.v - cen[1])]));
      const xs = [], ys = [], rs = [];
      for (const i of sp.inliers) {
        const m = sp.matches[i];
        if (!insidePoly(hull, m.xl, m.yl)) continue;
        const X = triangulateN(sp.R, sp.t, sp.na[i], sp.nb[i]);
        if (X && X[2] > 0) { xs.push(sp.na[i][0]); ys.push(sp.na[i][1]); rs.push(1 / X[2]); }
      }
      let extra = 0;
      for (const c of sp.corners) {
        if (extra >= 40 || !insidePoly(hull, c.x, c.y)) continue;
        const m = sp.match(c.x, c.y, { half: Math.max(5, Math.round(sp.half / 2)), band: 1 });
        if (m && m.score > 0.85) { const q = sp.cam.norm(c.x, c.y); xs.push(q[0]); ys.push(q[1]); rs.push(m.rho); extra++; }
      }
      if (rs.length >= 10) {
        plane = fitRhoPlane(xs, ys, rs, () => onePx, Math.max(10, 0.4 * rs.length));
        if (plane) label = `object plane from ${plane.cnt} feature points`;
      }
    }
    let tol = r => 0.015 * r + onePx;
    if (!plane) {
      const q = auto.map(p => sp.cam.norm(p.u, p.v));
      plane = fitRhoPlane(q.map(v => v[0]), q.map(v => v[1]), auto.map(p => p.rho), r => 0.04 * r + 1.5 * onePx,
        Math.max(3, Math.ceil(auto.length / 2)));
      label = "plane through the other clicked points";
      tol = r => 0.04 * r + 1.5 * onePx;
    }
    if (plane) {
      for (const p of auto) {
        const [x, y] = sp.cam.norm(p.u, p.v), pred = plane.c[0] * x + plane.c[1] * y + plane.c[2];
        if (Math.abs(pred - p.rho) <= tol(pred) || pred <= 0) continue;
        const m = sp.match(p.u, p.v, { toward: opts.inward ? cen : null, half: opts.half, rhoRange: [pred - tol(pred), pred + tol(pred)] });
        if (m && m.score >= 0.7 && !label.startsWith("object")) Object.assign(p, { ur: m.ur, vr: m.vr, rho: m.rho, score: m.score, source: "re-matched near " + label });
        else {
          const [ur, vr] = sp.rightPix([x, y], pred);
          Object.assign(p, { rho: pred, ur, vr, source: `from ${label} (NCC disagreed)` });
        }
      }
      // Flat object: put every point on the plane (one point's depth is ~10x noisier
      // than its sideways position, so separate depths would tilt a circle fit).
      if (opts.features) for (const p of auto) {
        const [x, y] = sp.cam.norm(p.u, p.v), pred = plane.c[0] * x + plane.c[1] * y + plane.c[2];
        if (pred <= 0) continue;
        const [ur, vr] = sp.rightPix([x, y], pred);
        if (!p.source.startsWith("from")) p.source += `; placed on ${label}`;
        Object.assign(p, { rho: pred, ur, vr });
      }
    }
  }
  for (const p of pts) if (!p.manual && p.rho > 0) p.X = sp.point(p.u, p.v, p.rho);
}

// ---------------------------------------------------------------------------
// Shape measurements
// ---------------------------------------------------------------------------
function fitPlane3(P) {
  const c = [0, 1, 2].map(k => P.reduce((s, p) => s + p[k], 0) / P.length);
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const p of P) { const d = LA.sub(p, c); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) S[i][j] += d[i] * d[j]; }
  const { vectors } = LA.eigSym(S);
  const col = j => vectors.map(r => r[j]);
  return { c, n: col(0), v: col(1), u: col(2) };
}
function measureShape(P, shape) {
  const N = P.length, e = P.map((p, i) => LA.norm(LA.sub(P[(i + 1) % N], p)));
  if (shape === "rectangle") return { edges: e, dims: { "Width (edges 1-2, 3-4)": (e[0] + e[2]) / 2, "Height / length (edges 2-3, 4-1)": (e[1] + e[3]) / 2 } };
  if (shape === "circle") {
    if (N === 2) return { dims: { Diameter: e[0] } };
    const { c, u, v } = fitPlane3(P);
    const q = P.map(p => [LA.dot(LA.sub(p, c), u), LA.dot(LA.sub(p, c), v)]);
    const s = LA.lstsq(q.map(([x, y]) => [2 * x, 2 * y, 1]), q.map(([x, y]) => x * x + y * y));
    const r = Math.sqrt(s[2] + s[0] ** 2 + s[1] ** 2);
    return { dims: { Diameter: 2 * r }, circle: { centre: LA.add(c, LA.add(LA.scale(u, s[0]), LA.scale(v, s[1]))), r, u, v } };
  }
  const dims = {};
  e.forEach((x, i) => { dims[`Edge ${i + 1}-${(i + 1) % N + 1}`] = x; });
  const { c, u, v } = fitPlane3(P);
  const q = P.map(p => [LA.dot(LA.sub(p, c), u), LA.dot(LA.sub(p, c), v)]);
  let A = 0; for (let i = 0; i < N; i++) { const j = (i + 1) % N; A += q[i][0] * q[j][1] - q[j][0] * q[i][1]; }
  return { edges: e, dims, perimeter: e.reduce((s, x) => s + x, 0), area: Math.abs(A) / 2 };
}

// ---------------------------------------------------------------------------
// Demo (shared by Problem 1 and Problem 3)
// ---------------------------------------------------------------------------
const PHOTO_CAL = { w: 4284, h: 5712, fx: 4421.4254, fy: 4432.1984, cx: 2169.3365, cy: 2786.7045,
  dist: [0.206442444, -0.899492530, -0.005947129, -0.000197481, 0.956453360] };
const ROOM_LABELS = ["floor-left", "floor-right", "ceiling-right", "ceiling-left"];

function demo(p, mode) {
  const $ = id => document.getElementById(`${p}_${id}`);
  if (!$("canvasL")) return null;
  const S = { imgL: null, imgR: null, sp: null, pts: [], sel: -1, result: null };
  const cvL = $("canvasL"), cvR = $("canvasR");
  const status = t => { if ($("status")) $("status").textContent = t; };

  function workingSize(w, h) { const s = Math.min(1, 1600 / Math.max(w, h)); return [Math.round(w * s), Math.round(h * s)]; }

  function camera(W, H) {
    if (mode === "object") {
      const c = PHOTO_CAL, sx = W / c.w, sy = H / c.h;
      const warn = Math.abs(sx - sy) / Math.max(sx, sy) > 0.03;
      if ($("warning")) {
        $("warning").style.display = warn ? "block" : "none";
        $("warning").textContent = warn ? "Warning: these photos have a different orientation or aspect ratio from the 4284 × 5712 calibration photos (Module 2). Use portrait photos at 1× zoom from the same phone." : "";
      }
      return new Camera({ fx: c.fx * sx, fy: c.fy * sy, cx: c.cx * sx, cy: c.cy * sy, dist: c.dist });
    }
    const g = k => Number($(k).value);
    const sx = W / g("calW"), sy = H / g("calH");
    return new Camera({ fx: g("fx") * sx, fy: g("fy") * sy, cx: g("cx") * sx, cy: g("cy") * sy,
      dist: ["k1", "k2", "p1", "p2", "k3"].map(g) });
  }

  function setImages(srcL, srcR, wL, hL, wR, hR) {
    if (wL !== wR || hL !== hR) { status("The two images must have the same size and orientation."); return; }
    const [W, H] = workingSize(wL, hL);
    for (const [cv, src] of [[cvL, srcL], [cvR, srcR]]) {
      cv.width = W; cv.height = H; cv.style.display = "block";
      cv.getContext("2d").drawImage(src, 0, 0, W, H);
    }
    S.base = [drawScaled(cvL, W, H), drawScaled(cvR, W, H)];
    S.pts = []; S.sel = -1; S.result = null; S.sp = null;
    status("Estimating the camera motion between the two views…");
    setTimeout(estimate, 30);
  }

  function estimate() {
    if (!S.base) return;
    const B = Number($("baseline").value);
    if (!(B > 0)) { status("Enter the baseline B (mm) first."); return; }
    try {
      const t0 = performance.now();
      const sp = new StereoPair(camera(S.base[0].width, S.base[0].height), S.base[0], S.base[1]);
      sp.estimatePose(B, $("parallel") && $("parallel").checked);
      S.sp = sp;
      const tt = sp.tUnit.map(v => v.toFixed(3)).join(", ");
      $("pose").innerHTML =
        `<b>Stereo geometry</b> (${((performance.now() - t0) / 1000).toFixed(1)} s): ${sp.method}<br>` +
        `${sp.matches.length} feature matches, ${sp.inliers.length} consistent with one camera motion.<br>` +
        `Rotation between the views: <b>${sp.rotationDeg.toFixed(2)}°</b>; direction of t = (${tt}); ` +
        `B = ${B} mm; f = ${sp.cam.fx.toFixed(1)} px (scaled to ${sp.W}×${sp.H}).`;
      status(mode === "object" ? clickHint() : `Click the 4 wall corners: ${ROOM_LABELS[0]} first.`);
      if (S.pts.length) recompute();
      redraw();
    } catch (e) {
      S.sp = null; status("Pose estimation failed: " + e.message); $("pose").innerHTML = "";
    }
  }

  function clickHint() {
    const sh = $("shape").value, n = S.pts.length;
    if (sh === "rectangle") return n < 4 ? `Click corner ${n + 1} of 4 (start top-left, go clockwise).` : "Done. Undo or reset to measure again.";
    if (sh === "circle") return n < 3 ? `Click points on the rim (${n} so far; 6–8 around the rim is best).` : "Keep clicking rim points to refine, or reset.";
    return n < 3 ? `Click the vertices in order (${n} so far).` : "Keep clicking vertices; the polygon closes from the last point to the first.";
  }

  function canvasXY(cv, ev) {
    const r = cv.getBoundingClientRect();
    return [(ev.clientX - r.left) * cv.width / r.width, (ev.clientY - r.top) * cv.height / r.height];
  }

  cvL.addEventListener("click", ev => {
    if (!S.sp) return;
    const max = mode === "room" || $("shape").value === "rectangle" ? 4 : 50;
    if (S.pts.length >= max) return;
    const [u, v] = canvasXY(cvL, ev);
    S.pts.push({ u, v, manual: false });
    S.sel = S.pts.length - 1;
    recompute();
  });
  cvR.addEventListener("click", ev => {
    if (!S.sp || S.sel < 0) return;
    const [ur, vr] = canvasXY(cvR, ev);
    Object.assign(S.pts[S.sel], { ur, vr, manual: true });
    recompute();
  });

  function recompute() {
    const room = mode === "room";
    solvePoints(S.sp, S.pts, room ? { inward: false, features: false, half: Math.max(9, Math.round(Math.max(S.sp.W, S.sp.H) / 70)) }
      : { inward: true, features: true });
    S.result = null;
    const shape = room ? "rectangle" : $("shape").value, need = { rectangle: 4, circle: 2, polygon: 3 }[shape];
    const ok = S.pts.every(q => q.X && q.X[2] > 0);
    if (S.pts.length >= need && ok && !(shape === "rectangle" && S.pts.length !== 4)) {
      S.result = measureShape(S.pts.map(q => q.X), shape);
      S.result.shape = shape;
    }
    status(room ? (S.pts.length < 4 ? `Click ${ROOM_LABELS[S.pts.length]}.` : "Done. Check the matches on the right; click a row then the right image to fix one.") : clickHint());
    redraw(); report();
  }

  function report() {
    const box = $("result"), tbl = $("table");
    if (!S.result) { box.style.display = "none"; }
    else {
      box.style.display = "block";
      const Zs = S.pts.map(q => q.X[2]), mz = Zs.reduce((a, b) => a + b, 0) / Zs.length;
      let h = "";
      if (mode === "room") {
        const e = S.result.edges;
        S.wall = { width: (e[0] + e[2]) / 2, height: (e[1] + e[3]) / 2, depth: mz };
        h = `<b>Wall width:</b> ${(S.wall.width / 1000).toFixed(3)} m (floor edge ${(e[0] / 1000).toFixed(3)}, ceiling edge ${(e[2] / 1000).toFixed(3)})<br>` +
          `<b>Room height:</b> ${(S.wall.height / 1000).toFixed(3)} m (corners ${(e[3] / 1000).toFixed(3)} and ${(e[1] / 1000).toFixed(3)})<br>` +
          `<small>Mean depth of the corners Z = ${(mz / 1000).toFixed(3)} m.</small>`;
      } else {
        h = Object.entries(S.result.dims).map(([k, v]) => `<b>${k}:</b> ${v.toFixed(1)} mm (${(v / 10).toFixed(2)} cm)`).join("<br>");
        if (S.result.area) h += `<br><b>Perimeter:</b> ${S.result.perimeter.toFixed(1)} mm, <b>area:</b> ${(S.result.area / 100).toFixed(1)} cm²`;
        h += `<br><small>Estimated depth Z of the clicked points: ${Math.min(...Zs).toFixed(0)}–${Math.max(...Zs).toFixed(0)} mm (mean ${mz.toFixed(0)} mm).</small>`;
      }
      box.innerHTML = h;
    }
    const sp = S.sp;
    let rows = "<tr><th>#</th><th>left (u, v) px</th><th>right (u, v) px</th><th>disparity px</th><th>Z mm</th><th>X mm</th><th>Y mm</th><th>NCC</th><th>match</th></tr>";
    S.pts.forEach((q, i) => {
      const X = q.X;
      rows += `<tr data-i="${i}" style="cursor:pointer;${i === S.sel ? "background:#e3ebff" : ""}">` +
        `<td>${i + 1}${mode === "room" ? " " + ROOM_LABELS[i] : ""}</td><td>${q.u.toFixed(1)}, ${q.v.toFixed(1)}</td>` +
        `<td>${q.ur != null ? q.ur.toFixed(1) + ", " + q.vr.toFixed(1) : "–"}</td>` +
        `<td>${q.ur != null ? (q.u - q.ur).toFixed(2) : "–"}</td>` +
        `<td>${X ? X[2].toFixed(1) : "–"}</td><td>${X ? X[0].toFixed(1) : "–"}</td><td>${X ? X[1].toFixed(1) : "–"}</td>` +
        `<td>${q.score != null && !q.manual ? q.score.toFixed(2) : "–"}</td><td>${q.source || "no match"}</td></tr>`;
    });
    tbl.innerHTML = S.pts.length ? rows : "";
    tbl.querySelectorAll("tr[data-i]").forEach(tr => tr.addEventListener("click", () => { S.sel = +tr.dataset.i; redraw(); report(); }));
    if ($("download")) $("download").disabled = !S.result;
    if (S.pts.length && sp) {
      const q = S.pts[0];
      if (q.X && !q.manual) {
        const [x, y] = sp.cam.norm(q.u, q.v);
        $("worked").textContent =
          `Worked example, point 1:\n` +
          `  undistorted normalised coordinates (x, y) = (${x.toFixed(5)}, ${y.toFixed(5)})   [x ≈ (u − cx)/fx before distortion removal]\n` +
          `  epipolar search: x_R ~ R x_L + ρ t  ->  best NCC ${q.score != null ? q.score.toFixed(3) : "–"} at ρ = 1/Z = ${q.rho.toExponential(5)} mm⁻¹\n` +
          `  Z = 1/ρ = ${q.X[2].toFixed(2)} mm\n` +
          `  X = x Z = ${q.X[0].toFixed(2)} mm,  Y = y Z = ${q.X[1].toFixed(2)} mm\n` +
          (sp.rotationDeg < 0.3
            ? `  check with the simple-stereo formula: d = ${(q.u - q.ur).toFixed(2)} px, Z = f B / d = ${(sp.cam.fx * sp.B / (q.u - q.ur)).toFixed(1)} mm`
            : `  (the raw horizontal shift ${(q.u - q.ur).toFixed(2)} px also contains the ${sp.rotationDeg.toFixed(2)}° rotation, so Z ≠ f B / d here; ` +
              `with the rotation removed (rectified) the disparity would be f B / Z = ${(sp.cam.fx * sp.B / q.X[2]).toFixed(2)} px)`);
      } else $("worked").textContent = "";
    } else $("worked").textContent = "";
  }

  function redraw() {
    if (!S.base) return;
    const cL = cvL.getContext("2d"), cR = cvR.getContext("2d");
    cL.drawImage(S.base[0], 0, 0); cR.drawImage(S.base[1], 0, 0);
    const W = cvL.width, lw = Math.max(2, W / 450), rad = Math.max(4, W / 180), fs = Math.max(14, W / 45);
    cL.font = cR.font = `bold ${fs}px Arial`;
    const label = (ctx, txt, x, y, col) => { ctx.lineWidth = 4; ctx.strokeStyle = "black"; ctx.strokeText(txt, x, y); ctx.fillStyle = col; ctx.fillText(txt, x, y); };
    const sp = S.sp, P = S.pts;
    // shape outline + edge lengths
    if (S.result && S.result.circle && sp) {
      const { centre, r, u, v } = S.result.circle;
      cL.beginPath();
      for (let k = 0; k <= 96; k++) {
        const a = 2 * Math.PI * k / 96, X = LA.add(centre, LA.add(LA.scale(u, r * Math.cos(a)), LA.scale(v, r * Math.sin(a))));
        const [x, y] = sp.cam.projectPoint(X);
        k ? cL.lineTo(x, y) : cL.moveTo(x, y);
      }
      cL.strokeStyle = "#00d000"; cL.lineWidth = lw; cL.stroke();
      const [x, y] = sp.cam.projectPoint(centre);
      label(cL, `D = ${(2 * r).toFixed(0)} mm`, x - 3 * fs, y, "#00ff00");
    } else if (P.length > 1) {
      const closed = S.result && S.result.edges;
      cL.beginPath(); P.forEach((q, i) => (i ? cL.lineTo(q.u, q.v) : cL.moveTo(q.u, q.v)));
      if (closed) cL.closePath();
      cL.strokeStyle = "#00d000"; cL.lineWidth = lw; cL.stroke();
      if (closed) S.result.edges.forEach((e, i) => {
        const a = P[i], b = P[(i + 1) % P.length];
        label(cL, mode === "room" ? `${(e / 1000).toFixed(2)} m` : `${e.toFixed(0)} mm`, (a.u + b.u) / 2 + 6, (a.v + b.v) / 2 - 6, "#00ff00");
      });
    }
    P.forEach((q, i) => {
      const sel = i === S.sel;
      cL.beginPath(); cL.arc(q.u, q.v, rad, 0, 2 * Math.PI); cL.fillStyle = sel ? "#ffb400" : "red"; cL.fill();
      label(cL, String(i + 1), q.u + rad + 2, q.v - rad - 2, sel ? "#ffb400" : "#ff5050");
      if (sel && q.segment) {                // epipolar search segment in the right view
        cR.beginPath(); cR.moveTo(...q.segment[0]); cR.lineTo(...q.segment[1]);
        cR.strokeStyle = "rgba(255,220,0,0.9)"; cR.lineWidth = lw; cR.stroke();
      }
      if (q.ur != null) {
        cR.beginPath(); cR.arc(q.ur, q.vr, rad, 0, 2 * Math.PI); cR.fillStyle = q.manual ? "#00b0ff" : (sel ? "#ffb400" : "#00d000"); cR.fill();
        label(cR, String(i + 1), q.ur + rad + 2, q.vr - rad - 2, "#00ff00");
      }
    });
  }

  // --- controls -------------------------------------------------------------
  const loadImg = f => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = URL.createObjectURL(f); });
  if (mode === "object") {
    const both = async () => {
      const fL = $("left").files[0], fR = $("right").files[0];
      if (!fL || !fR) { status(fL || fR ? "Now choose the other photo." : "Choose the left and right photos."); return; }
      try {
        const [a, b] = await Promise.all([loadImg(fL), loadImg(fR)]);
        setImages(a, b, a.naturalWidth, a.naturalHeight, b.naturalWidth, b.naturalHeight);
      } catch (e) { status("Could not read the images (iPhone HEIC photos must be exported as JPEG)."); }
    };
    $("left").addEventListener("change", both);
    $("right").addEventListener("change", both);
    $("shape").addEventListener("change", () => { S.pts = []; S.sel = -1; S.result = null; redraw(); report(); if (S.sp) status(clickHint()); });
  }
  $("baseline").addEventListener("change", () => {
    const B = Number($("baseline").value);
    if (!S.base || !(B > 0)) return;
    if (!S.sp) { estimate(); return; }
    if (B === S.sp.B) return;
    S.sp.setBaseline(B);
    $("pose").innerHTML = $("pose").innerHTML.replace(/B = [\d.]+ mm/, `B = ${B} mm`);
    if (S.pts.length) recompute();
  });
  if ($("parallel")) $("parallel").addEventListener("change", () => S.base && estimate());
  $("undo").addEventListener("click", () => { S.pts.pop(); S.sel = S.pts.length - 1; if (S.sp) recompute(); });
  $("reset").addEventListener("click", () => { S.pts = []; S.sel = -1; S.result = null; redraw(); report(); if (S.sp) status(mode === "room" ? `Click ${ROOM_LABELS[0]}.` : clickHint()); });
  if ($("download")) $("download").addEventListener("click", () => {
    const a = document.createElement("a"); a.download = `${p}_stereo_measurement.png`; a.href = cvL.toDataURL("image/png"); a.click();
  });

  // --- room: video frames, calibration, two walls ----------------------------
  if (mode === "room") {
    const video = $("video");
    const seek = t => new Promise(r => { const d = () => { video.removeEventListener("seeked", d); r(); }; video.addEventListener("seeked", d); video.currentTime = Math.max(0, Math.min(t, video.duration - 0.01)); });
    const frame = () => { const c = document.createElement("canvas"); c.width = video.videoWidth; c.height = video.videoHeight; c.getContext("2d").drawImage(video, 0, 0); return c; };
    const sharpness = c => {
      const s = drawScaled(c, 320, Math.round(320 * c.height / c.width)), g = grayFromCanvas(s);
      let m = 0, m2 = 0, n = 0;
      for (let y = 1; y < g.h - 1; y++) for (let x = 1; x < g.w - 1; x++) {
        const i = y * g.w + x, l = 4 * g.data[i] - g.data[i - 1] - g.data[i + 1] - g.data[i - g.w] - g.data[i + g.w];
        m += l; m2 += l * l; n++;
      }
      return m2 / n - (m / n) ** 2;
    };
    async function bestFrame(t0, t1) {
      let best = null;
      for (let k = 0; k < 8; k++) {
        const t = t0 + (t1 - t0) * k / 7; await seek(t);
        const c = frame(), s = sharpness(c);
        if (!best || s > best.s) best = { s, c, t };
      }
      return best;
    }
    $("video_file").addEventListener("change", () => {
      const f = $("video_file").files[0]; if (!f) return;
      video.src = URL.createObjectURL(f);
      video.onloadedmetadata = () => {
        if (!$("calLoaded").dataset.loaded) {        // approximate video intrinsics until a calibration is loaded
          const W = video.videoWidth, H = video.videoHeight, f0 = PHOTO_CAL.fx * Math.max(W, H) / PHOTO_CAL.h;
          Object.entries({ calW: W, calH: H, fx: f0.toFixed(1), fy: f0.toFixed(1), cx: (W / 2).toFixed(1), cy: (H / 2).toFixed(1), k1: 0, k2: 0, p1: 0, p2: 0, k3: 0 })
            .forEach(([k, v]) => { $(k).value = v; });
          $("calLoaded").textContent = "Using APPROXIMATE video intrinsics (photo focal length scaled by the long side). Load video_calibration.json for accurate results.";
        }
        $("t1").value = 0; $("t2").value = Math.max(0, video.duration - 0.05).toFixed(2);
        status(`Video ${video.videoWidth}×${video.videoHeight}, ${video.duration.toFixed(1)} s. Click "Use these frames" (or "Find sharp still frames").`);
        $("grab").disabled = false; $("auto").disabled = false;
      };
    });
    $("auto").addEventListener("click", async () => {
      status("Looking for the sharpest frames at the start and the end…");
      const d = video.duration;
      const a = await bestFrame(0, Math.min(1, 0.2 * d)), b = await bestFrame(Math.max(d - 1, 0.8 * d), d - 0.05);
      $("t1").value = a.t.toFixed(2); $("t2").value = b.t.toFixed(2);
      setImages(a.c, b.c, a.c.width, a.c.height, b.c.width, b.c.height);
    });
    $("grab").addEventListener("click", async () => {
      await seek(Number($("t1").value)); const a = frame();
      await seek(Number($("t2").value)); const b = frame();
      setImages(a, b, a.width, a.height, b.width, b.height);
    });
    $("calfile").addEventListener("change", async () => {
      const f = $("calfile").files[0]; if (!f) return;
      try {
        const j = JSON.parse(await f.text());
        const d = j.dist || [0, 0, 0, 0, 0];
        Object.entries({ calW: j.width, calH: j.height, fx: j.fx, fy: j.fy, cx: j.cx, cy: j.cy, k1: d[0], k2: d[1], p1: d[2], p2: d[3], k3: d[4] || 0 })
          .forEach(([k, v]) => { $(k).value = (+v).toPrecision(8); });
        $("calLoaded").dataset.loaded = "1";
        $("calLoaded").textContent = `Loaded ${f.name}: ${j.width}×${j.height}, fx = ${(+j.fx).toFixed(1)} px.`;
        if (S.base) estimate();
      } catch (e) { $("calLoaded").textContent = "Could not read that JSON file."; }
    });
    ["fx", "fy", "cx", "cy", "calW", "calH", "k1", "k2", "p1", "p2", "k3"].forEach(k => $(k).addEventListener("change", () => S.base && estimate()));
    const walls = {};
    const summary = () => {
      const A = walls.A, B = walls.B;
      let h = "<tr><th></th><th>Wall width (m)</th><th>Height (m)</th><th>Corner depth (m)</th></tr>";
      for (const k of ["A", "B"]) if (walls[k]) h += `<tr><td>Wall ${k}</td><td>${(walls[k].width / 1000).toFixed(3)}</td><td>${(walls[k].height / 1000).toFixed(3)}</td><td>${(walls[k].depth / 1000).toFixed(2)}</td></tr>`;
      if (A && B) {
        const H = (A.height + B.height) / 2;
        h += `<tr><td><b>Room</b></td><td colspan="3"><b>${(A.width / 1000).toFixed(2)} m × ${(B.width / 1000).toFixed(2)} m × ${(H / 1000).toFixed(2)} m</b> ` +
          `(L × W × H); floor ${(A.width * B.width / 1e6).toFixed(2)} m², volume ${(A.width * B.width * H / 1e9).toFixed(2)} m³</td></tr>`;
      }
      $("summary").innerHTML = h;
    };
    $("saveA").addEventListener("click", () => { if (S.wall) { walls.A = { ...S.wall }; summary(); } });
    $("saveB").addEventListener("click", () => { if (S.wall) { walls.B = { ...S.wall }; summary(); } });
  }
  return S;
}

// ---------------------------------------------------------------------------
// Offline results (filled from the files the Python scripts write)
// ---------------------------------------------------------------------------
async function offline() {
  const box = document.getElementById("m7_offline");
  if (box) {
    try {
      const [csv, sum] = await Promise.all([fetch("module7/stereo_output/validation_results.csv").then(r => { if (!r.ok) throw 0; return r.text(); }),
        fetch("module7/stereo_output/validation_summary.json").then(r => (r.ok ? r.json() : null))]);
      const lines = csv.trim().split(/\r?\n/), hdr = lines[0].split(","), rows = lines.slice(1).map(l => l.split(","));
      const col = k => hdr.indexOf(k);
      let h = "";
      if (sum) h += `<table><tr><th>Objects / dimensions</th><td>${sum.objects} / ${sum.dimensions}</td></tr>` +
        `<tr><th>Mean depth Z (estimated)</th><td>${sum.mean_Z_mm.toFixed(0)} mm</td></tr>` +
        `<tr><th>Mean error</th><td>${sum.mean_error_mm.toFixed(2)} mm</td></tr><tr><th>Std of error</th><td>${sum.std_error_mm.toFixed(2)} mm</td></tr>` +
        `<tr><th>Mean absolute error</th><td>${sum.mean_abs_error_mm.toFixed(2)} mm</td></tr><tr><th>RMSE</th><td>${sum.rmse_mm.toFixed(2)} mm</td></tr>` +
        `<tr><th>Mean % error</th><td>${sum.mean_pct_error.toFixed(2)} %</td></tr><tr><th>Median % error</th><td>${sum.median_pct_error.toFixed(2)} %</td></tr></table>`;
      h += `<div class="m4-scroll"><table><tr><th>Object</th><th>Shape</th><th>Dimension</th><th>True (mm)</th><th>Estimated (mm)</th><th>Error (mm)</th><th>% error</th><th>Z (mm)</th></tr>` +
        rows.map(r => `<tr><td>${r[col("name")]}</td><td>${r[col("shape")]}</td><td>${r[col("dimension")].replace(/_mm$/, "")}</td><td>${(+r[col("true_mm")]).toFixed(1)}</td>` +
          `<td>${(+r[col("estimated_mm")]).toFixed(1)}</td><td>${(+r[col("error_mm")]).toFixed(1)}</td><td>${(+r[col("pct_error")]).toFixed(2)}</td><td>${(+r[col("mean_Z_mm")]).toFixed(0)}</td></tr>`).join("") +
        "</table></div>";
      const names = [...new Set(rows.map(r => r[col("name")]))].slice(0, 3);
      h += `<div class="canvas-grid">` + names.map(n => `<div class="canvas-cell"><img src="module7/stereo_output/${n}/measured.jpg" alt="${n}"><div class="cell-label">${n}: measured from the stereo pair</div></div>`).join("") + "</div>";
      if (names.length) h += `<div class="canvas-grid"><div class="canvas-cell"><img src="module7/stereo_output/${names[0]}/rectified_pair.jpg" alt="rectified"><div class="cell-label">Rectified pair: matching points lie on the same row</div></div>` +
        `<div class="canvas-cell"><img src="module7/stereo_output/${names[0]}/depth_map.png" alt="depth"><div class="cell-label">Dense depth Z = f B / d</div></div></div>` +
        `<p><a href="module7/stereo_output/${names[0]}/worked_example.txt">Worked example (${names[0]})</a> | <a href="module7/stereo_output/validation_results.csv">validation_results.csv</a></p>`;
      box.innerHTML = h;
    } catch (e) { /* no results yet: keep the placeholder text */ }
  }
  const rbox = document.getElementById("m7_room_offline");
  if (rbox) {
    try {
      const s = await fetch("module7/room_output/room_summary.json").then(r => { if (!r.ok) throw 0; return r.json(); });
      let h = `<table><tr><th></th><th>Estimated</th>${s.true ? "<th>Tape measure</th><th>Error</th>" : ""}</tr>`;
      for (const [k, lbl] of [["length_mm", "Length"], ["width_mm", "Width"], ["height_mm", "Height"]]) {
        if (s[k] == null) continue;
        const e = s.errors && s.errors[k];
        h += `<tr><th>${lbl}</th><td>${(s[k] / 1000).toFixed(3)} m</td>` +
          (s.true ? `<td>${(s.true[k] / 1000).toFixed(3)} m</td><td>${e ? `${e.error_mm.toFixed(0)} mm (${e.pct_error.toFixed(2)} %)` : ""}</td>` : "") + "</tr>";
      }
      h += `<tr><th>Floor area</th><td>${s.floor_area_m2.toFixed(2)} m²</td></tr>` +
        (s.volume_m3 != null ? `<tr><th>Volume</th><td>${s.volume_m3.toFixed(2)} m³</td></tr>` : "") + "</table>";
      if (s.captures) {                          // method 1: distances from one spot
        h += `<p class="m4-legend">Length = distance to the front wall + distance to the back wall; width = left + right; ` +
          `height from a vertical line from floor to ceiling.</p><div class="canvas-grid">` +
          s.captures.map(c => `<div class="canvas-cell"><img src="module7/room_output/${c.name}_measured.jpg" alt="${c.name}">` +
            `<div class="cell-label">${c.name === "height" ? `Height: ${(c.height_mm / 1000).toFixed(3)} m` :
              `${c.name} wall: ${(c.distance_mm / 1000).toFixed(3)} m away (${c.method})`} (B = ${c.baseline_mm} mm)</div></div>`).join("") + "</div>";
        rbox.innerHTML = h;
        return;
      }
      h += `<div class="canvas-grid">` + s.walls.map(w => `<div class="canvas-cell"><img src="module7/room_output/${w.name}_measured.jpg" alt="${w.name}"><div class="cell-label">${w.name}: ${(w.wall_width_mm / 1000).toFixed(2)} m wide, ${(w.room_height_mm / 1000).toFixed(2)} m high (B = ${w.baseline_mm} mm)</div></div>`).join("") + "</div>";
      if (s.walls.length) h += `<div class="canvas-grid"><div class="canvas-cell"><img src="module7/room_output/${s.walls[0].name}_depth_map.png" alt="depth"><div class="cell-label">Depth map of ${s.walls[0].name}</div></div></div>`;
      rbox.innerHTML = h;
    } catch (e) { /* no results yet */ }
  }
  const pdf = document.getElementById("m7_derivation");
  if (pdf) {
    fetch("module7/derivation/derivation.pdf", { method: "HEAD" }).then(r => {
      if (r.ok) pdf.innerHTML = `<object data="module7/derivation/derivation.pdf" type="application/pdf" style="width:100%;height:900px;border:1px solid #c9d6f2"></object>` +
        `<p><a href="module7/derivation/derivation.pdf">Open the handwritten derivation (PDF)</a></p>`;
    }).catch(() => {});
  }
}

let started = false;
function init() {
  if (started) return; started = true;
  demo("m7obj", "object");
  demo("m7room", "room");
  offline();
}
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();

return { LA, Camera, StereoPair, measureShape, solvePoints, init };
})();
