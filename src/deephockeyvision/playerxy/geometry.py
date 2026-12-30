"""3D pinhole camera recovery and flip-consistent geometry scalars for PlayerXY.

All geometry scalars are computed purely from inputs already available at
runtime inside :meth:`deephockeyvision.playerxy.infer.XyPointRefiner.prepare`
(``bbox``, ``frame_size``, ``h_rink_to_image``, ``h_image_to_rink``) evaluated
at the detection's raw footpoint ``(u, v)`` so training and inference share one
exact code path with zero train/serve skew and zero target leakage.
"""

from __future__ import annotations

import numpy as np

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink.projection import apply_homography, ground_px_per_inch, image_to_rink

RINK_LENGTH_IN = float(t_config.RINK_LENGTH_INCHES)
RINK_WIDTH_IN = float(t_config.RINK_WIDTH_INCHES)
GOAL_LINE_LEFT_IN = 132.0
GOAL_LINE_RIGHT_IN = RINK_LENGTH_IN - 132.0
RINK_MID_Y_IN = RINK_WIDTH_IN / 2.0

SCALAR_VERSION_V1 = "v1"
SCALAR_VERSION_V2 = "v2"
N_SCALARS_V1 = 4
N_SCALARS_V2 = 14

# Vertical reference height (5 ft = 60 in above ice, z < 0 in rink convention)
_VERT_REF_Z_IN = -60.0


def n_scalars_for_version(scalar_version: str) -> int:
    if scalar_version == SCALAR_VERSION_V1:
        return N_SCALARS_V1
    if scalar_version == SCALAR_VERSION_V2:
        return N_SCALARS_V2
    raise ValueError(f"Unknown scalar_version: {scalar_version!r}")


def recover_camera_3d_from_homography(
    h_rink_to_image: np.ndarray,
    image_width: float,
    image_height: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Recover ``(P_3x4, cam_center_3)`` from a pinhole ground-plane homography.

    Assumes standard pinhole intrinsics with principal point at
    ``(image_width/2, image_height/2)``, square pixels, zero skew, and ice plane
    at ``z = 0`` with camera at ``z < 0`` (matching ``rink.projection.look_at_homography``).
    Returns ``None`` if the homography is degenerate or non-pinhole.
    """
    H = np.asarray(h_rink_to_image, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None
    w = float(image_width)
    h = float(image_height)
    if w <= 1.0 or h <= 1.0:
        return None
    cx, cy = w / 2.0, h / 2.0
    T = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    Hc = T @ H
    h1, h2 = Hc[:, 0], Hc[:, 1]

    f2 = float("nan")
    denom = float(h1[2] * h2[2])
    if abs(denom) > 1e-12:
        f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / denom
    if not (np.isfinite(f2) and f2 > 1.0):
        dz = float(h1[2] ** 2 - h2[2] ** 2)
        if abs(dz) > 1e-12:
            f2 = -(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / dz
    if not (np.isfinite(f2) and f2 > 1.0):
        return None

    f = float(np.sqrt(f2))
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.array([[1.0 / f, 0.0, -cx / f], [0.0, 1.0 / f, -cy / f], [0.0, 0.0, 1.0]], dtype=np.float64)
    a1 = K_inv @ H[:, 0]
    a2 = K_inv @ H[:, 1]
    a3 = K_inv @ H[:, 2]
    s = 0.5 * (float(np.linalg.norm(a1)) + float(np.linalg.norm(a2)))
    if not np.isfinite(s) or s < 1e-12:
        return None

    # Enforce positive depth for rink center (1200, 510, 0)
    p_mid = a1 * (RINK_LENGTH_IN / 2.0) + a2 * RINK_MID_Y_IN + a3
    if p_mid[2] < 0.0:
        s = -s
    r1 = a1 / s
    r2 = a2 / s
    t = a3 / s
    r3 = np.cross(r1, r2)
    r3_norm = float(np.linalg.norm(r3))
    if not np.isfinite(r3_norm) or r3_norm < 1e-9:
        return None
    r3 = r3 / r3_norm

    R = np.column_stack([r1, r2, r3])
    C = -R.T @ t
    if C[2] > 0.0:
        r3 = -r3
        R = np.column_stack([r1, r2, r3])
        C = -R.T @ t
    if not np.all(np.isfinite(C)):
        return None
    P = K @ np.column_stack([r1, r2, r3, t])
    if not np.all(np.isfinite(P)):
        return None
    return P, C


class FrameGeometryContext:
    """Per-frame cached homography & recovered 3D camera geometry."""

    def __init__(
        self,
        h_rink_to_image: np.ndarray,
        h_image_to_rink: np.ndarray,
        image_width: int,
        image_height: int,
    ):
        self.h_r2i = np.asarray(h_rink_to_image, dtype=np.float64)
        self.h_i2r = np.asarray(h_image_to_rink, dtype=np.float64)
        self.image_width = max(int(image_width), 1)
        self.image_height = max(int(image_height), 1)
        recovered = recover_camera_3d_from_homography(self.h_r2i, self.image_width, self.image_height)
        if recovered is not None:
            self.P, self.cam_center = recovered
        else:
            self.P, self.cam_center = None, None
        self.near_board_y = self._resolve_near_board_y()
        # Unpack 3x3 / 3x4 coefficients as plain Python floats so per-detection
        # scalar construction avoids per-call NumPy allocation overhead.
        self._r2i = tuple(float(v) for v in self.h_r2i.reshape(9))
        self._i2r = tuple(float(v) for v in self.h_i2r.reshape(9))
        self._P = tuple(float(v) for v in self.P.reshape(12)) if self.P is not None else None
        self._C = tuple(float(v) for v in self.cam_center.reshape(3)) if self.cam_center is not None else None

    def _resolve_near_board_y(self) -> float:
        if self.cam_center is not None:
            return 0.0 if float(self.cam_center[1]) < RINK_MID_Y_IN else RINK_WIDTH_IN
        try:
            _, y = image_to_rink(self.h_i2r, self.image_width / 2.0, self.image_height * 0.98)
            return 0.0 if float(y) < RINK_MID_Y_IN else RINK_WIDTH_IN
        except (ValueError, np.linalg.LinAlgError):
            return RINK_WIDTH_IN

    def build_scalars_v2(
        self,
        bbox: list[float] | tuple[float, float, float, float],
        *,
        foot_uv: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Build 14 bounded, finite, flip-consistent geometry scalars for one detection."""
        import math

        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        bw = x2 - x1 if (x2 - x1) > 1.0 else 1.0
        bh = y2 - y1 if (y2 - y1) > 1.0 else 1.0
        w = float(self.image_width)
        h = float(self.image_height)
        if foot_uv is None:
            fu, fv = (x1 + x2) * 0.5, y2
        else:
            fu, fv = float(foot_uv[0]), float(foot_uv[1])

        m0, m1, m2, m3, m4, m5, m6, m7, m8 = self._i2r
        iw = m6 * fu + m7 * fv + m8
        if abs(iw) > 1e-12:
            fx = (m0 * fu + m1 * fv + m2) / iw
            fy = (m3 * fu + m4 * fv + m5) / iw
        else:
            fx, fy = RINK_LENGTH_IN * 0.5, RINK_MID_Y_IN
        if not (math.isfinite(fx) and math.isfinite(fy)):
            fx, fy = RINK_LENGTH_IN * 0.5, RINK_MID_Y_IN

        fx_c = -300.0 if fx < -300.0 else (RINK_LENGTH_IN + 300.0 if fx > RINK_LENGTH_IN + 300.0 else fx)
        fy_c = -300.0 if fy < -300.0 else (RINK_WIDTH_IN + 300.0 if fy > RINK_WIDTH_IN + 300.0 else fy)

        # Exact analytical Jacobian of ground homography H at (fx_c, fy_c) (zero allocations!)
        r0, r1, r2, r3, r4, r5, r6, r7, r8 = self._r2i
        den = r6 * fx_c + r7 * fy_c + r8
        if abs(den) > 1e-12:
            inv_den = 1.0 / den
            u0 = (r0 * fx_c + r1 * fy_c + r2) * inv_den
            v0 = (r3 * fx_c + r4 * fy_c + r5) * inv_den
            du_dx = (r0 - r6 * u0) * inv_den
            du_dy = (r1 - r7 * u0) * inv_den
            dv_dx = (r3 - r6 * v0) * inv_den
            dv_dy = (r4 - r7 * v0) * inv_den
            det_j = abs(du_dx * dv_dy - du_dy * dv_dx)
            px_per_ft = 12.0 * math.sqrt(det_j) if det_j > 0.0 else 6.0
            px_ft_x = 12.0 * math.hypot(du_dx, dv_dx)
            px_ft_y = 12.0 * math.hypot(du_dy, dv_dy)
            scale_aniso = px_ft_y / (px_ft_x if px_ft_x > 0.5 else 0.5)
        else:
            px_per_ft = 6.0
            scale_aniso = 0.5
        if not (math.isfinite(px_per_ft) and px_per_ft > 0.0):
            px_per_ft = 6.0
        if not math.isfinite(scale_aniso):
            scale_aniso = 0.5

        vert_du_per_h = 0.0
        vert_dv_per_h = -5.0 * px_per_ft / bh
        cam_elev_sin = 0.4
        if self._P is not None and self._C is not None:
            p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11 = self._P
            q0z = p8 * fx_c + p9 * fy_c + p11
            q1z = q0z + p10 * _VERT_REF_Z_IN
            if abs(q0z) > 1e-6 and abs(q1z) > 1e-6:
                q0x = p0 * fx_c + p1 * fy_c + p3
                q0y = p4 * fx_c + p5 * fy_c + p7
                pu0 = q0x / q0z
                pv0 = q0y / q0z
                pu1 = (q0x + p2 * _VERT_REF_Z_IN) / q1z
                pv1 = (q0y + p6 * _VERT_REF_Z_IN) / q1z
                du_v = (pu1 - pu0) / bh
                dv_v = (pv1 - pv0) / bh
                if math.isfinite(du_v) and math.isfinite(dv_v):
                    vert_du_per_h = du_v
                    vert_dv_per_h = dv_v
            dx_c = self._C[0] - fx_c
            dy_c = self._C[1] - fy_c
            dz_c = abs(self._C[2])
            dist_c = math.sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c)
            if dist_c > 1e-6 and math.isfinite(dist_c):
                cam_elev_sin = dz_c / dist_c

        near_board_ft = abs(fy_c - self.near_board_y) / 12.0
        end_board_ft = min(abs(fx_c), abs(RINK_LENGTH_IN - fx_c)) / 12.0
        dl = math.hypot(fx_c - GOAL_LINE_LEFT_IN, fy_c - RINK_MID_Y_IN)
        dr = math.hypot(fx_c - GOAL_LINE_RIGHT_IN, fy_c - RINK_MID_Y_IN)
        crease_dist_ft = (dl if dl < dr else dr) / 12.0

        cx = (x1 + x2) * 0.5 / w
        cy = (y1 + y2) * 0.5 / h
        bottom_margin = (h - y2) / h
        side_margin = min(x1, w - x2) / w

        def _clip(val: float, lo: float, hi: float) -> float:
            return lo if val < lo else (hi if val > hi else val)

        return np.asarray(
            [
                _clip(px_per_ft / 10.0, 0.05, 10.0),
                _clip(bh / h, 0.01, 1.5),
                _clip(cx, -0.25, 1.25),
                _clip(cy, -0.25, 1.25),
                _clip(bw / bh, 0.1, 4.0),
                _clip(vert_du_per_h, -3.0, 3.0),
                _clip(vert_dv_per_h, -4.0, 0.5),
                _clip(cam_elev_sin, 0.05, 0.95),
                _clip(scale_aniso, 0.1, 3.0),
                _clip(near_board_ft / 30.0, 0.0, 1.0),
                _clip(end_board_ft / 30.0, 0.0, 1.0),
                _clip(crease_dist_ft / 30.0, 0.0, 1.0),
                _clip(bottom_margin, -0.25, 1.0),
                _clip(side_margin * 2.0, -0.5, 1.0),
            ],
            dtype=np.float32,
        )


def flip_scalars_horizontal(scalars: np.ndarray, scalar_version: str = SCALAR_VERSION_V1) -> np.ndarray:
    """Transform geometry scalars consistently under horizontal image flip.

    - ``cx`` (index 2) mirrors to ``1.0 - cx`` in both v1 and v2.
    - ``vert_du_per_h`` (index 5 in v2) negates to ``-vert_du_per_h``.
    All other scalars are strictly invariant under horizontal reflection.
    """
    out = np.array(scalars, dtype=np.float32, copy=True)
    out[2] = 1.0 - out[2]
    if scalar_version == SCALAR_VERSION_V2 and out.shape[0] > 5:
        out[5] = -out[5]
    return out
