"""Unit tests for fast Stage-2 sam_camera optimizations and bit-exact rollback."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from deephockeyvision.alignment.temporal import config as t_config
from deephockeyvision.rink import evidence_provider as ep
from deephockeyvision.rink.sam_camera import objective as obj
from deephockeyvision.rink.sam_camera.batched import (
    _build_fast_pack,
    _chunk_data_loss,
    _look_at_rot_np,
    _solve_packed,
    build_chunk_pack,
    solve_bundle_stage_b_batched,
    solve_frames_cold_batched,
    solve_frames_warm_batched,
)
from deephockeyvision.rink.sam_camera.dataset import build_frame_input
from deephockeyvision.rink.sam_camera.rink_primitives import focus_primitives
from deephockeyvision.rink.sam_camera.solver import (
    SamCameraSolverConfig,
    frame_passes_gate,
    solve_frame,
)

from .test_batched import _perturbed_prior
from .test_solver import HEIGHT, TRUE_FOV, WIDTH, _grid_reproj, _render_masks, _true_homography

GEOM = t_config.rink_geometry()


def test_fast_sam_camera_switch_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert obj.DEFAULT_FAST_SAM_CAMERA is True
    monkeypatch.delenv(obj._FAST_SAM_CAMERA_ENV, raising=False)
    assert obj.fast_sam_camera_enabled() is True
    assert obj.fast_sam_camera_enabled(True) is True
    assert obj.fast_sam_camera_enabled(False) is False

    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "1")
    assert obj.fast_sam_camera_enabled() is True
    assert obj.fast_sam_camera_enabled(False) is False

    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "0")
    assert obj.fast_sam_camera_enabled() is False
    assert obj.fast_sam_camera_enabled(True) is True


def test_zhang_suen_fast_bit_exact_on_varied_shapes() -> None:
    rng = np.random.default_rng(7)
    masks: list[np.ndarray] = []
    # Horizontal, vertical, diagonal bands, cross, ring, and random blobs
    m1 = np.zeros((60, 120), dtype=bool)
    m1[25:34, 10:110] = True
    masks.append(m1)

    m2 = np.zeros((80, 80), dtype=bool)
    for k in range(10, 70):
        m2[max(0, k - 3) : min(80, k + 4), max(0, k - 2) : min(80, k + 3)] = True
    masks.append(m2)

    m3 = np.zeros((70, 70), dtype=bool)
    m3[30:40, 8:62] = True
    m3[8:62, 30:40] = True
    masks.append(m3)

    # Border-touching mask (tests fallback inside _zhang_suen_fast directly)
    m4 = np.zeros((32, 32), dtype=bool)
    m4[0:6, 5:25] = True
    masks.append(m4)

    # Random binary mask
    m5 = rng.random((48, 64)) > 0.55
    masks.append(m5)

    for mask in masks:
        assert np.array_equal(obj.medial_axis(mask, fast=True), obj.medial_axis(mask, fast=False))
        assert np.array_equal(obj._zhang_suen(mask, fast=True), obj._zhang_suen(mask, fast=False))


def test_objective_helpers_bit_exact_fast_vs_legacy() -> None:
    h, w = 120, 180
    mask = np.zeros((h, w), dtype=bool)
    mask[30:42, 40:130] = True
    mask[75:83, 60:68] = True
    mask[0:5, 90:96] = True  # border blob

    assert np.array_equal(obj.build_distance_field(mask, fast=True), obj.build_distance_field(mask, fast=False))
    assert np.array_equal(
        obj.mask_boundary(mask, exclude_border_px=3, fast=True),
        obj.mask_boundary(mask, exclude_border_px=3, fast=False),
    )
    assert np.array_equal(
        obj.mask_boundary(mask, exclude_border_px=0, fast=True),
        obj.mask_boundary(mask, exclude_border_px=0, fast=False),
    )
    assert np.array_equal(obj.build_centroid_field(mask, fast=True), obj.build_centroid_field(mask, fast=False))
    assert np.array_equal(obj.build_skeleton_field(mask, fast=True), obj.build_skeleton_field(mask, fast=False))
    assert np.array_equal(obj.usable_weight_map(mask, dilate_px=6, fast=True), obj.usable_weight_map(mask, dilate_px=6, fast=False))
    assert np.array_equal(
        obj.usable_weight_map(np.zeros((h, w), dtype=bool), dilate_px=6, fast=True),
        obj.usable_weight_map(np.zeros((h, w), dtype=bool), dilate_px=6, fast=False),
    )


def test_build_frame_input_fast_exact_and_lazy_coarse(monkeypatch: pytest.MonkeyPatch) -> None:
    masks = _render_masks(_true_homography())
    occ = np.zeros((HEIGHT, WIDTH), dtype=bool)
    occ[120:180, 200:240] = True
    prior = _perturbed_prior()

    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "0")
    fi_leg = build_frame_input(
        feature_masks=masks,
        occluder_mask=occ,
        prior_homography=prior,
        width=WIDTH,
        height=HEIGHT,
        init_fov_deg=TRUE_FOV + 0.4,
        geometry=GEOM,
    )
    prims_leg = focus_primitives(prior, geometry=GEOM)

    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "1")
    fi_fast = build_frame_input(
        feature_masks=masks,
        occluder_mask=occ,
        prior_homography=prior,
        width=WIDTH,
        height=HEIGHT,
        init_fov_deg=TRUE_FOV + 0.4,
        geometry=GEOM,
    )
    prims_fast = focus_primitives(prior, geometry=GEOM)

    # Coarse faceoff_dot must be deferred before access
    assert isinstance(fi_fast.fields.fields, obj.LazyFieldDict)
    assert "faceoff_dot" in fi_fast.fields.fields._factories

    # Running a warm solve must NOT materialize the lazy coarse faceoff_dot field
    cfg_warm = SamCameraSolverConfig.warm_start()
    per_init = (fi_fast.init_target_xy, 0.0, math.radians(fi_fast.init_fov_deg))
    _ = solve_frames_warm_batched([fi_fast], [fi_fast.init_center], [per_init], cfg_warm)
    assert "faceoff_dot" in fi_fast.fields.fields._factories

    # Accessing coarse faceoff_dot materializes the bit-exact distance field
    assert fi_fast.has_evidence == fi_leg.has_evidence
    assert torch.equal(fi_fast.fields.usable, fi_leg.fields.usable)
    for feat in fi_leg.fields_fine.fields:
        assert torch.equal(fi_fast.fields_fine.fields[feat], fi_leg.fields_fine.fields[feat])
    for feat in fi_leg.fields.fields:
        assert torch.equal(fi_fast.fields.fields[feat], fi_leg.fields.fields[feat])
    for feat in prims_leg:
        assert np.array_equal(prims_fast[feat], prims_leg[feat])


def test_analytical_gradient_matches_pytorch_autograd(monkeypatch: pytest.MonkeyPatch) -> None:
    masks = _render_masks(_true_homography())
    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "1")
    fi = build_frame_input(
        feature_masks=masks,
        occluder_mask=None,
        prior_homography=_perturbed_prior(),
        width=WIDTH,
        height=HEIGHT,
        init_fov_deg=TRUE_FOV + 0.4,
        geometry=GEOM,
    )
    cfg = SamCameraSolverConfig.warm_start()
    pack_pt = build_chunk_pack([fi], cfg.feature_weights, fine=True)
    pk = _build_fast_pack([fi], cfg.feature_weights, fine=True)
    assert pack_pt is not None and pk is not None

    c_t = torch.tensor([list(fi.init_center)], dtype=torch.float32, requires_grad=True)
    t_t = torch.tensor([list(fi.init_target_xy)], dtype=torch.float32, requires_grad=True)
    r_t = torch.tensor([0.015], dtype=torch.float32, requires_grad=True)
    f_t = torch.tensor([math.radians(fi.init_fov_deg)], dtype=torch.float32, requires_grad=True)
    loss = _chunk_data_loss(c_t, t_t, r_t, f_t, pack_pt, 12.0)
    loss.backward()

    # Run 1-iter Adam step? Better: verify exact step-1 analytical gradient directly.
    W, H = pk.width, pk.height
    Wm1, Hm1 = np.float32(W - 1), np.float32(H - 1)
    half_W, half_H = np.float32(0.5 * W), np.float32(0.5 * H)
    c_arr = c_t.detach().numpy().copy()
    t_arr = t_t.detach().numpy().copy()
    r_arr = r_t.detach().numpy().copy()
    f_arr = f_t.detach().numpy().copy()
    rt, rot_cache = _look_at_rot_np(c_arr, t_arr, r_arr)
    d_norm, inv_ld, fx, fy, fz, c_norm, inv_lc, r0x, r0y, rx_r, ry_r, rz_r, dnx, dny, dnz, cr, sr = rot_cache
    tan_hf = np.tan(np.float32(0.5) * f_arr)
    tan_safe = np.maximum(tan_hf, np.float32(1e-8))
    focal = half_H / tan_safe
    df_dfov = np.float32(-0.5) * focal * (np.float32(1.0) + tan_hf * tan_hf) / tan_safe
    rel = pk.world - c_arr[:, None, :]
    cam = np.matmul(rel, rt)
    cz = cam[:, :, 2]
    inv_z = np.reciprocal(np.where(np.abs(cz) < 1e-8, np.float32(1e-8), cz))
    fiz = inv_z * focal[:, None]
    u = cam[:, :, 0] * fiz + half_W
    v = cam[:, :, 1] * fiz + half_H
    vi = np.flatnonzero(pk.valid & (cz > 1e-8) & (u >= -32.0) & (u <= Wm1 + 32.0) & (v >= -32.0) & (v <= Hm1 + 32.0))
    uv = u.ravel()[vi]
    vv = v.ravel()[vi]
    uc = np.clip(uv, np.float32(0.0), Wm1)
    vc = np.clip(vv, np.float32(0.0), Hm1)
    x0 = uc.astype(np.int32)
    y0 = vc.astype(np.int32)
    wxb, wyb = uc - x0, vc - y0
    omx, omy = np.float32(1.0) - wxb, np.float32(1.0) - wyb
    dxo = (x0 < W - 1).astype(np.int32)
    dyo = (y0 < H - 1).astype(np.int32) * W
    i00 = y0 * W + x0
    i01, i10, i11 = i00 + dxo, i00 + dyo, i00 + dyo + dxo
    bv = pk.pt_base_flat[vi]
    uf, fb = pk.frame_usables[0], pk.frame_bufs[0]
    occ = np.clip(omy * (omx * uf[i00] + wxb * uf[i01]) + wyb * (omx * uf[i10] + wxb * uf[i11]), np.float32(0.0), np.float32(1.0))
    a00, a01, a10, a11 = fb[bv + i00], fb[bv + i01], fb[bv + i10], fb[bv + i11]
    top, bot = omx * a00 + wxb * a01, omx * a10 + wxb * a11
    d = omy * top + wyb * bot
    ridx = pk.pt_row_flat[vi]
    wsum = np.bincount(ridx, weights=occ, minlength=pk.n_rows).astype(np.float32)
    t2 = np.float32(144.0)
    inv_wsum = np.where(wsum > 1e-8, pk.row_weight * np.float32(288.0) / np.maximum(wsum, np.float32(1e-8)), np.float32(0.0))
    den = d * d + t2
    dL_dd = (inv_wsum[ridx] * occ * d) / (den * den)
    gu = np.where((uv >= 0.0) & (uv <= Wm1), dL_dd * (omy * (a01 - a00) + wyb * (a11 - a10)), np.float32(0.0))
    gv = np.where((vv >= 0.0) & (vv <= Hm1), dL_dd * (bot - top), np.float32(0.0))
    cam_flat = cam.reshape(-1, 3)
    izv, fizv = inv_z.ravel()[vi], fiz.ravel()[vi]
    mix = gu * cam_flat[vi, 0] + gv * cam_flat[vi, 1]
    G_cam = np.zeros((pk.n_max, 3), dtype=np.float32)
    G_cam[vi, 0], G_cam[vi, 1], G_cam[vi, 2] = gu * fizv, gv * fizv, -mix * fizv * izv
    g_R = np.matmul(G_cam[None].transpose(0, 2, 1), rel)
    sg = G_cam.sum(axis=0)[None]
    g_c_dir = -np.matmul(rt, sg[:, :, None])[:, :, 0]
    dL_df = np.array([float(np.dot(mix, izv))], dtype=np.float32)
    grx, gry, grz = g_R[:, 0, 0], g_R[:, 0, 1], g_R[:, 0, 2]
    gdx, gdy, gdz = g_R[:, 1, 0], g_R[:, 1, 1], g_R[:, 1, 2]
    gfx, gfy, gfz = g_R[:, 2, 0], g_R[:, 2, 1], g_R[:, 2, 2]
    g_r = (grx * dnx + gry * dny + grz * dnz) - (gdx * rx_r + gdy * ry_r + gdz * rz_r)
    gr0x, gr0y = cr * grx - sr * gdx, cr * gry - sr * gdy
    gd0x, gd0y, gd0z = sr * grx + cr * gdx, sr * gry + cr * gdy, sr * grz + cr * gdz
    gfx, gfy, gfz = gfx + r0y * gd0z, gfy - r0x * gd0z, gfz + (r0x * gd0y - r0y * gd0x)
    gr0x, gr0y = gr0x + (gd0y * fz - gd0z * fy), gr0y + (gd0z * fx - gd0x * fz)
    dot_r0 = np.where(c_norm > 1e-8, gr0x * r0x + gr0y * r0y, np.float32(0.0))
    gc0x, gc0y = (gr0x - dot_r0 * r0x) * inv_lc, (gr0y - dot_r0 * r0y) * inv_lc
    gfx, gfy = gfx + gc0y, gfy - gc0x
    dot_f = np.where(d_norm > 1e-8, gfx * fx + gfy * fy + gfz * fz, np.float32(0.0))
    gdvx, gdvy, gdvz = (gfx - dot_f * fx) * inv_ld, (gfy - dot_f * fy) * inv_ld, (gfz - dot_f * fz) * inv_ld
    g_c = g_c_dir
    g_c[:, 0] -= gdvx
    g_c[:, 1] -= gdvy
    g_c[:, 2] -= gdvz
    g_t = np.stack([gdvx, gdvy], axis=1)
    g_f = dL_df * df_dfov

    for got, ref in ((g_c, c_t.grad.numpy()), (g_t, t_t.grad.numpy()), (g_r, r_t.grad.numpy()), (g_f, f_t.grad.numpy())):
        rel_err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-12))
        assert rel_err < 1e-4, f"relative gradient error too large: {rel_err}"


def test_fast_solver_modes_match_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    masks = _render_masks(_true_homography())
    fi = build_frame_input(
        feature_masks=masks,
        occluder_mask=None,
        prior_homography=_perturbed_prior(),
        width=WIDTH,
        height=HEIGHT,
        init_fov_deg=TRUE_FOV + 0.4,
        geometry=GEOM,
        fast=True,
    )
    cfg_warm = SamCameraSolverConfig.warm_start()
    cfg_cold = SamCameraSolverConfig(iters_per_stage=25)
    per_init = (fi.init_target_xy, 0.0, math.radians(fi.init_fov_deg))

    # 5-iter exact trajectory check across all 4 modes (incl. shared center + roll)
    cfg_5 = SamCameraSolverConfig(tau_schedule=(48.0,), iters_per_stage=5)
    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "0")
    b5_leg, bc5_leg = solve_bundle_stage_b_batched([fi] * 2, fi.init_center, [per_init] * 2, cfg_5)
    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "1")
    b5_fast, bc5_fast = solve_bundle_stage_b_batched([fi] * 2, fi.init_center, [per_init] * 2, cfg_5)
    assert np.allclose(bc5_leg, bc5_fast, atol=1e-2)
    assert np.allclose(b5_leg[0].target_xy_inches, b5_fast[0].target_xy_inches, atol=1e-2)
    assert abs(b5_leg[0].roll_deg - b5_fast[0].roll_deg) < 1e-3
    assert abs(b5_leg[0].fov_deg - b5_fast[0].fov_deg) < 1e-3

    # Full-solve parity across warm, cold, solo, and bundle Stage B
    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "0")
    w_leg = solve_frames_warm_batched([fi] * 3, [fi.init_center] * 3, [per_init] * 3, cfg_warm)
    c_leg = solve_frames_cold_batched([fi] * 2, cfg_cold)
    s_leg = solve_frame(fi, cfg=cfg_cold)
    b_leg, bc_leg = solve_bundle_stage_b_batched([fi] * 2, fi.init_center, [per_init] * 2, cfg_cold)

    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "1")
    w_fast = solve_frames_warm_batched([fi] * 3, [fi.init_center] * 3, [per_init] * 3, cfg_warm)
    c_fast = solve_frames_cold_batched([fi] * 2, cfg_cold)
    s_fast = solve_frame(fi, cfg=cfg_cold)
    b_fast, bc_fast = solve_bundle_stage_b_batched([fi] * 2, fi.init_center, [per_init] * 2, cfg_cold)

    h_true = _true_homography()
    for mode, leg_list, fast_list in (
        ("warm", w_leg, w_fast),
        ("cold", c_leg, c_fast),
        ("solo", [s_leg], [s_fast]),
        ("bundle", b_leg, b_fast),
    ):
        for a, b in zip(leg_list, fast_list):
            assert abs(a.median_residual_px - b.median_residual_px) <= 0.05
            assert frame_passes_gate(a, len(fi.has_evidence)) == frame_passes_gate(b, len(fi.has_evidence))
            assert _grid_reproj(a.homography_rink_to_image, h_true) < 2.0
            assert _grid_reproj(b.homography_rink_to_image, h_true) < 2.0
            if mode == "warm":
                assert _grid_reproj(a.homography_rink_to_image, b.homography_rink_to_image) < 0.5
            elif mode == "cold":
                # Free 6-DoF cold solve accumulates minor float32 FMA/BLAS drift along the
                # depth/FOV ridge across CPU platforms after 100+ Adam steps (exact 5-iter
                # step parity is checked above).
                assert _grid_reproj(a.homography_rink_to_image, b.homography_rink_to_image) < 2.5
    assert np.allclose(bc_leg, bc_fast, atol=3.0)


def test_fast_solver_handles_empty_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    empty_masks = {f: np.zeros((HEIGHT, WIDTH), dtype=bool) for f in _render_masks(_true_homography())}
    fi = build_frame_input(
        feature_masks=empty_masks,
        occluder_mask=None,
        prior_homography=_perturbed_prior(),
        width=WIDTH,
        height=HEIGHT,
        init_fov_deg=TRUE_FOV + 0.4,
        geometry=GEOM,
        fast=True,
    )
    cfg = SamCameraSolverConfig.warm_start()
    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "1")
    sol = solve_frame(fi, cfg=cfg)
    assert not math.isfinite(sol.median_residual_px)
    assert sol.num_primitive_points == 0
    assert sol.camera_confidence == 0.0


def test_evidence_unpack_fast_bit_exact_and_owns_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(123)
    h, w = 64, 96
    preds = [
        {
            "masks": {
                "a": rng.random((h, w)) > 0.7,
                "b": np.zeros((h, w), dtype=bool),
            },
            "feature_names": ["a", "b"],
            "pose": (1200.0, 510.0, 18.0),
            "width": w,
            "height": h,
        }
        for _ in range(2)
    ]
    buf = bytearray(2 * 2 * math.ceil(h * w / 8) + 64)
    mv = memoryview(buf)
    meta = ep._write_packed_predictions(preds, mv)

    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "0")
    out_leg = ep._read_packed_predictions(meta, mv)
    monkeypatch.setenv(obj._FAST_SAM_CAMERA_ENV, "1")
    out_fast = ep._read_packed_predictions(meta, mv)

    for a, b in zip(out_leg, out_fast):
        for k in ("a", "b"):
            assert np.array_equal(a["masks"][k], b["masks"][k])

    # Mutating the shared-memory buffer must NOT affect unpacked masks.
    snap = out_fast[0]["masks"]["a"].copy()
    buf[:] = b"\xff" * len(buf)
    assert np.array_equal(out_fast[0]["masks"]["a"], snap)
