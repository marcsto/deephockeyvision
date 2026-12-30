from __future__ import annotations

import cv2
import numpy as np
import torch

from deephockeyvision.rink.sam_camera import objective as obj


def test_distance_field_is_zero_on_mask_and_grows_off_it() -> None:
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    df = obj.build_distance_field(mask)
    assert df[2, 2] == 0.0
    assert np.isclose(df[2, 4], 2.0, atol=0.2)
    assert np.isclose(df[0, 0], np.sqrt(8), atol=0.3)


def test_empty_mask_yields_large_constant_field() -> None:
    df = obj.build_distance_field(np.zeros((8, 6), dtype=bool))
    assert np.all(df == 8.0)


def test_boundary_excludes_image_border() -> None:
    mask = np.zeros((20, 20), dtype=bool)
    mask[:10, :10] = True  # touches the top-left frame edges
    boundary = obj.mask_boundary(mask, exclude_border_px=3)
    assert not boundary[:3, :].any() and not boundary[:, :3].any()
    # The interior edge of the block survives.
    assert boundary[9, 5] or boundary[5, 9]


def test_usable_weight_drops_occluders() -> None:
    occ = np.zeros((10, 10), dtype=bool)
    occ[5, 5] = True
    weight = obj.usable_weight_map(occ, dilate_px=1)
    assert weight[5, 5] == 0.0
    assert weight[0, 0] == 1.0


def test_sample_field_returns_grid_values() -> None:
    field = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    pixels = torch.tensor([[2.0, 1.0], [4.0, 3.0]])  # (u=col, v=row)
    out = obj.sample_field(field, pixels, 5, 4)
    assert np.isclose(float(out[0]), field[1, 2])
    assert np.isclose(float(out[1]), field[3, 4])


def test_in_bounds_weight_rejects_behind_and_offscreen() -> None:
    pixels = torch.tensor([[10.0, 10.0], [-50.0, 10.0], [10.0, 10.0]])
    depth = torch.tensor([5.0, 5.0, -1.0])
    w = obj.in_bounds_weight(pixels, depth, 100, 100, margin=4.0)
    assert list(w.numpy()) == [1.0, 0.0, 0.0]


def test_robust_rho_saturates() -> None:
    tau = 8.0
    d = torch.tensor([0.0, tau, 1000.0])
    rho = obj.robust_rho(d, tau)
    assert np.isclose(float(rho[0]), 0.0)
    assert np.isclose(float(rho[1]), 0.5, atol=1e-6)
    assert 0.99 < float(rho[2]) < 1.0


def test_feature_chamfer_zero_on_mask_and_skips_occluded() -> None:
    h, w = 40, 60
    field = torch.from_numpy(obj.build_distance_field(np.zeros((h, w), bool).__or__(_row_mask(h, w, 20))))
    pixels = torch.tensor([[10.0, 20.0], [30.0, 20.0]])  # on the y=20 line
    depth = torch.ones(2)
    usable = torch.ones(h, w)
    term = obj.feature_chamfer(pixels, depth, field, usable, w, h, tau=8.0)
    assert term.median_px < 1e-3 and float(term.loss) < 1e-3 and term.n_visible == 2

    usable_occluded = torch.zeros(h, w)
    term2 = obj.feature_chamfer(pixels, depth, field, usable_occluded, w, h, tau=8.0)
    assert term2.n_visible == 0 and float(term2.loss) == 0.0


def _row_mask(h: int, w: int, row: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[row, :] = True
    return m


def test_medial_axis_is_thin_connected_centerline() -> None:
    mask = np.zeros((40, 100), dtype=bool)
    mask[18:25, 10:90] = True  # a 7px-tall horizontal band
    skel = obj.medial_axis(mask)
    assert skel.sum() < mask.sum() / 3  # much thinner than the band
    num, _l, _s, _c = cv2.connectedComponentsWithStats(skel.astype(np.uint8), connectivity=8)
    assert num - 1 <= 2  # one (maybe two) clean components, not speckle
    ys, _xs = np.nonzero(skel)
    assert 19.0 <= ys.mean() <= 23.0  # runs down the band center


def test_centroid_field_targets_centers_and_drops_border_blobs() -> None:
    m = np.zeros((60, 60), dtype=bool)
    m[28:33, 28:33] = True  # interior blob -> centroid ~ (30, 30)
    m[0:4, 40:45] = True  # blob touching the top border -> unreliable, dropped
    field = obj.build_centroid_field(m)
    assert field[30, 30] == 0.0  # interior centroid is the target
    assert field[2, 42] > 10.0  # edge blob's centroid is NOT a target


def test_centroid_field_falls_back_when_all_blobs_touch_the_border() -> None:
    m = np.zeros((40, 40), dtype=bool)
    m[0:4, 10:15] = True  # only an edge blob
    field = obj.build_centroid_field(m)
    assert field[1, 12] == 0.0  # falls back to the filled-mask distance transform
