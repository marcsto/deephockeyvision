"""Differentiable pinhole camera for SAM-feature camera fitting (PyTorch).

Reproduces the project's look-at projection
(``rink.projection.look_at_homography``) in differentiable torch and adds an
explicit roll DOF. World coordinates are inches / top-left origin, ice at
``z = 0``; the active Unity/template branch has cameras at negative ``z``, so
physical height above the ice is negative ``z``. Pixels are native image pixels
with the principal point at the image center (Unity vertical-fov convention,
matching ``rink.projection.intrinsics_from_fov``).

Physical parameterization of the broadcast camera:
  * ``center = (cx, cy, cz)`` inches, ``cz < 0`` above the ice on this branch --
    the fixed mount position, shared across frames in a bundle solve.
  * ``target = (tx, ty)`` aim point on the ice (``z = 0``): together with the
    center this encodes pan + tilt.
  * ``roll`` about the optical axis (radians).
  * ``fov`` vertical field of view (radians) -- zoom.

Everything operates on single-frame tensors (no batch dim); the bundle solver
loops over frames and shares the ``center`` tensor, which keeps the geometry easy
to read and unit-test against the numpy reference.
"""

from __future__ import annotations

import torch

_EPS = 1e-8


def _normalize(vec: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return vec / vec.norm(dim=dim, keepdim=True).clamp_min(_EPS)


def look_at_rotation(center: torch.Tensor, target: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    """World->camera rotation (rows = camera axes in world) with roll.

    With ``roll = 0`` this matches ``rink.projection.look_at_rotation``: rows are
    ``[right, down, forward]`` for a camera at ``center`` aimed at ``(target, 0)``
    with world up ``(0, 0, 1)``. Roll then rotates the image plane axes
    ``(right, down)`` about the forward (optical) axis.
    """
    center = center.reshape(3)
    target3 = torch.stack([target[0], target[1], torch.zeros_like(target[0])])
    up = torch.tensor([0.0, 0.0, 1.0], dtype=center.dtype, device=center.device)

    forward = _normalize(target3 - center)
    right0 = _normalize(torch.linalg.cross(up, forward))
    down0 = torch.linalg.cross(forward, right0)

    cos_r = torch.cos(roll)
    sin_r = torch.sin(roll)
    right = cos_r * right0 + sin_r * down0
    down = -sin_r * right0 + cos_r * down0
    return torch.stack([right, down, forward], dim=0)


def focal_px(fov_rad: torch.Tensor, height: int) -> torch.Tensor:
    """Focal length in pixels from a vertical fov (square pixels)."""
    return (height / 2.0) / torch.tan(fov_rad / 2.0).clamp_min(_EPS)


def intrinsics(fov_rad: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Pinhole intrinsics ``K`` with principal point at the image center."""
    f = focal_px(fov_rad, height)
    zero = torch.zeros_like(f)
    one = torch.ones_like(f)
    cx = one * (width / 2.0)
    cy = one * (height / 2.0)
    return torch.stack(
        [
            torch.stack([f, zero, cx]),
            torch.stack([zero, f, cy]),
            torch.stack([zero, zero, one]),
        ],
        dim=0,
    )


def project_points(
    center: torch.Tensor,
    target: torch.Tensor,
    roll: torch.Tensor,
    fov_rad: torch.Tensor,
    world_points: torch.Tensor,
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project ``world_points`` (``[N, 2]`` or ``[N, 3]`` inches) to pixels.

    Two-column inputs are interpreted as rink-plane points with ``z = 0``. Three
    columns are true world ``(x, y, z)`` points, used for vertical board features
    such as the yellow kickplate. Returns ``(pixels[N, 2], depth[N])`` where
    ``depth`` is the camera-space ``z`` (positive in front of the camera).
    Differentiable w.r.t. every camera param.
    """
    rotation = look_at_rotation(center, target, roll)
    f = focal_px(fov_rad, height)

    if world_points.shape[-1] == 2:
        z = torch.zeros_like(world_points[:, 0:1])
        world_xyz = torch.cat([world_points, z], dim=1)
    elif world_points.shape[-1] == 3:
        world_xyz = world_points
    else:
        raise ValueError("world_points must have shape [N, 2] or [N, 3]")

    rel = world_xyz - center.reshape(1, 3)
    # camera coords: Pc = R @ (P - C)
    cam_x = rel @ rotation[0]
    cam_y = rel @ rotation[1]
    cam_z = rel @ rotation[2]

    safe_z = torch.where(cam_z.abs() < _EPS, torch.full_like(cam_z, _EPS), cam_z)
    inv_z = 1.0 / safe_z
    u = f * cam_x * inv_z + width / 2.0
    v = f * cam_y * inv_z + height / 2.0
    return torch.stack([u, v], dim=-1), cam_z


def homography_rink_to_image(
    center: torch.Tensor,
    target: torch.Tensor,
    roll: torch.Tensor,
    fov_rad: torch.Tensor,
    width: int,
    height: int,
) -> torch.Tensor:
    """Homography mapping rink XY (inches, ``z = 0``) to image pixels.

    ``H = K [r1 | r2 | -R C]`` for the ``z = 0`` plane (normalized so ``H[2,2]=1``),
    matching ``rink.projection.look_at_homography``.
    """
    rotation = look_at_rotation(center, target, roll)
    k = intrinsics(fov_rad, width, height)
    third = -rotation @ center.reshape(3)
    plane = torch.stack([rotation[:, 0], rotation[:, 1], third], dim=1)
    h = k @ plane
    return h / h[2, 2]
