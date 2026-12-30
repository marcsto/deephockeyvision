"""Factorized Space-Time Entity Transformer for puck ownership, release/reception
events, pass-origin pointer prediction, and continuous puck XY reconstruction.

Shared architecture for Phase 1 (``vis_dim=0``, kinematics + v012 puck/candidate
+ occupancy map features) and Phase 2 (``vis_dim>0``, adding stabilized
native-resolution player visual embeddings via gated fusion).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from deephockeyvision.puck_entity.features import GLOBAL_FEAT_DIM, MAX_PLAYERS, PLAYER_FEAT_DIM

MAX_REL_T = 40
PTR_LOOKBACK = 36  # up to 3.6 s before query
FREE_GRID_H = 34
FREE_GRID_W = 80
FREE_GRID_CELL_IN = 30.0


@dataclass(frozen=True)
class ModelConfig:
    player_feat_dim: int = PLAYER_FEAT_DIM
    global_feat_dim: int = GLOBAL_FEAT_DIM
    vis_dim: int = 0
    vis_bottleneck: int = 0
    vis_frame_center: bool = False
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    dropout: float = 0.15
    d_ptr: int = 128
    free_grid: bool = False
    spacetime_grid: bool = False
    grid_feedback: bool = False
    grid_feedback_layers: int = 2
    ctrl_head: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class PlayerSplattedGridHead(nn.Module):
    """Lightweight 2D spatial puck-density decoder on a 34x80 (30 in) rink grid.

    Bilinearly splats contextualized player tokens and ownership/event cues onto
    a 17x40 coarse rink canvas, fuses global scene context and rink geometry
    channels, and decodes a full (B, T, 34, 80) log-density map without MSE
    mean-collapse.
    """

    COARSE_H = 17
    COARSE_W = 40
    COARSE_CELL_IN = 60.0

    def __init__(self, d_model: int, dropout: float = 0.15) -> None:
        super().__init__()
        c_p = 32
        c_g = 32
        self.player_proj = nn.Linear(d_model, c_p)
        self.global_proj = nn.Linear(d_model, c_g)

        # Static rink geometry channels: (x_norm, y_norm, near_left_net, near_right_net, board_dist)
        xs = (torch.arange(self.COARSE_W, dtype=torch.float32) + 0.5) * self.COARSE_CELL_IN
        ys = (torch.arange(self.COARSE_H, dtype=torch.float32) + 0.5) * self.COARSE_CELL_IN
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        d_left = torch.exp(-torch.hypot(xx - 132.0, yy - 510.0) / 360.0)
        d_right = torch.exp(-torch.hypot(xx - 2268.0, yy - 510.0) / 360.0)
        d_board = torch.minimum(
            torch.minimum(xx, 2400.0 - xx),
            torch.minimum(yy, 1020.0 - yy),
        ) / 510.0
        coords = torch.stack([xx / 2400.0, yy / 1020.0, d_left, d_right, d_board], dim=0).unsqueeze(0)
        self.register_buffer("coord_map", coords, persistent=False)

        in_ch = (c_p + 5) + c_g + 5
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 48, kernel_size=3, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Dropout2d(dropout * 0.5),
        )
        self.res_block = nn.Sequential(
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=1),
            nn.GroupNorm(8, 48),
        )
        self.out_head = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(
        self,
        h: torch.Tensor,               # (B, T, K+1, D)
        owner_logits: torch.Tensor,    # (B, T, K+1)
        release_logits: torch.Tensor,  # (B, T, K)
        receive_logits: torch.Tensor,  # (B, T, K)
        player_xy: torch.Tensor,       # (B, T, K, 2)
        player_present: torch.Tensor,  # (B, T, K) bool
        player_team: torch.Tensor,     # (B, K)
    ) -> torch.Tensor:
        B, T, K, _ = player_xy.shape
        BT = B * T
        S = self.COARSE_H * self.COARSE_W

        h_glob = h[:, :, 0, :]
        h_pl = h[:, :, 1:, :]
        own_p = torch.softmax(owner_logits, dim=-1)[:, :, 1:]
        rel_p = torch.sigmoid(release_logits)
        rec_p = torch.sigmoid(receive_logits)
        is_home = (player_team == 0)[:, None, :].expand(B, T, K).to(h.dtype)
        is_away = (player_team == 1)[:, None, :].expand(B, T, K).to(h.dtype)

        p_feat = torch.cat(
            [
                self.player_proj(h_pl),
                own_p.unsqueeze(-1),
                rel_p.unsqueeze(-1),
                rec_p.unsqueeze(-1),
                is_home.unsqueeze(-1),
                is_away.unsqueeze(-1),
            ],
            dim=-1,
        )  # (B, T, K, 37)
        C_s = p_feat.shape[-1]

        gx = (player_xy[..., 0] / self.COARSE_CELL_IN - 0.5).clamp(0.0, self.COARSE_W - 1.0 - 1e-4)
        gy = (player_xy[..., 1] / self.COARSE_CELL_IN - 0.5).clamp(0.0, self.COARSE_H - 1.0 - 1e-4)
        x0 = gx.long()
        y0 = gy.long()
        x1 = (x0 + 1).clamp(max=self.COARSE_W - 1)
        y1 = (y0 + 1).clamp(max=self.COARSE_H - 1)
        fx = gx - x0.to(gx.dtype)
        fy = gy - y0.to(gy.dtype)
        pres_f = player_present.to(gx.dtype)

        w00 = ((1.0 - fx) * (1.0 - fy) * pres_f).to(p_feat.dtype)
        w10 = (fx * (1.0 - fy) * pres_f).to(p_feat.dtype)
        w01 = ((1.0 - fx) * fy * pres_f).to(p_feat.dtype)
        w11 = (fx * fy * pres_f).to(p_feat.dtype)

        pf_flat = p_feat.reshape(BT, K, C_s)
        canvas = p_feat.new_zeros((BT, S, C_s))
        for yi, xi, wi in ((y0, x0, w00), (y0, x1, w10), (y1, x0, w01), (y1, x1, w11)):
            idx = (yi * self.COARSE_W + xi).reshape(BT, K, 1).expand(BT, K, C_s)
            canvas.scatter_add_(1, idx, pf_flat * wi.reshape(BT, K, 1))
        splat = canvas.permute(0, 2, 1).reshape(BT, C_s, self.COARSE_H, self.COARSE_W)

        g_feat = self.global_proj(h_glob).reshape(BT, -1, 1, 1).expand(BT, -1, self.COARSE_H, self.COARSE_W)
        coords = self.coord_map.to(dtype=splat.dtype).expand(BT, -1, -1, -1)
        u = self.stem(torch.cat([splat, g_feat, coords], dim=1))
        u = F.gelu(u + self.res_block(u))
        u = F.interpolate(u, size=(FREE_GRID_H, FREE_GRID_W), mode="bilinear", align_corners=False)
        return self.out_head(u).reshape(B, T, FREE_GRID_H, FREE_GRID_W)


class _SpaceTimeConv2d1dBlock(nn.Module):
    """Factorized 2D spatial residual conv + bidirectional temporal Conv1d along T."""

    def __init__(self, channels: int, *, t_dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        g = 8 if channels % 8 == 0 else 4
        self.s_conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.s_norm1 = nn.GroupNorm(g, channels)
        self.s_conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.s_norm2 = nn.GroupNorm(g, channels)
        self.drop = nn.Dropout2d(dropout * 0.5) if dropout > 0 else nn.Identity()

        pad_t = 2 * int(t_dilation)  # kernel_size=5 -> symmetric +/- 2*dilation steps
        self.t_dw = nn.Conv1d(
            channels, channels, kernel_size=5, padding=pad_t, dilation=int(t_dilation), groups=channels
        )
        self.t_pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.t_norm = nn.GroupNorm(g, channels)

    def forward(self, x: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W), time_mask: (B, T) bool
        B, T, C, H, W = x.shape
        bt = x.reshape(B * T, C, H, W)
        s = F.gelu(self.s_norm1(self.s_conv1(bt)))
        s = self.drop(s)
        s = self.s_norm2(self.s_conv2(s))
        u = F.gelu(bt + s).reshape(B, T, C, H, W)
        tm = time_mask[:, :, None, None, None].to(u.dtype)
        u = u * tm

        # Temporal Conv1d over (B * H * W, C, T)
        t_in = u.permute(0, 3, 4, 2, 1).reshape(B * H * W, C, T)
        t_out = self.t_pw(F.gelu(self.t_dw(t_in)))
        t_out = self.t_norm(t_out).reshape(B, H, W, C, T).permute(0, 4, 3, 1, 2)
        return F.gelu(u + t_out) * tm


class SpaceTimeGridHead(nn.Module):
    """Multi-scale 2D+Time neural puck-density decoder on the 34x80 (30 in) rink grid.

    Fuses four complementary rink-space signals directly on a shared 2D+Time canvas:
      1. Full-resolution 34x80 evidence: occupancy smoother map + raw 30 Hz puck
         candidates (>=0.02) + carried stick-blade probability splats + tracked/coasted
         puck anchor & velocity splats (masked by puck blackout during training).
      2. Player-splatted contextualized entity tokens + ownership/release/reception cues
         on a 17x40 coarse canvas.
      3. Multi-scale 2D U-Net (17x40 -> 9x20 -> 5x10 full-rink bottleneck -> 17x40 -> 34x80)
         interleaved with dilated bidirectional temporal Conv1d blocks (d=1,2,4 -> +/-1.5 s).
      4. High-resolution 34x80 skip connection preserving exact 30-in detector/stick peaks.
    """

    COARSE_H = 17
    COARSE_W = 40
    COARSE_CELL_IN = 60.0

    def __init__(self, d_model: int, dropout: float = 0.15) -> None:
        super().__init__()
        c_p = 32
        c_g = 24
        self.player_proj = nn.Linear(d_model, c_p)
        self.global_proj = nn.Linear(d_model, c_g)

        xs = (torch.arange(self.COARSE_W, dtype=torch.float32) + 0.5) * self.COARSE_CELL_IN
        ys = (torch.arange(self.COARSE_H, dtype=torch.float32) + 0.5) * self.COARSE_CELL_IN
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        d_left = torch.exp(-torch.hypot(xx - 132.0, yy - 510.0) / 360.0)
        d_right = torch.exp(-torch.hypot(xx - 2268.0, yy - 510.0) / 360.0)
        d_board = torch.minimum(
            torch.minimum(xx, 2400.0 - xx),
            torch.minimum(yy, 1020.0 - yy),
        ) / 510.0
        coords = torch.stack([xx / 2400.0, yy / 1020.0, d_left, d_right, d_board], dim=0).unsqueeze(0)
        self.register_buffer("coord_map", coords, persistent=False)

        # High-res 34x80 stem: [occ_grid, cand_grid, stick_own, trk_splat, cst_splat, pvx_splat, pvy_splat] = 7 ch
        self.hi_stem = nn.Sequential(
            nn.Conv2d(7, 12, kernel_size=3, padding=1),
            nn.GroupNorm(4, 12),
            nn.GELU(),
        )
        self.hi_down = nn.Sequential(
            nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )

        # Scale 1: 17x40 (32 ch)
        in_c1 = (c_p + 5) + 16 + c_g + 5
        self.enc1_in = nn.Sequential(
            nn.Conv2d(in_c1, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.enc1_st = _SpaceTimeConv2d1dBlock(32, t_dilation=1, dropout=dropout)

        # Scale 2: 9x20 (48 ch)
        self.down2 = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.enc2_st = _SpaceTimeConv2d1dBlock(48, t_dilation=2, dropout=dropout)

        # Bottleneck: 5x10 (64 ch) — full-rink spatial RF + +/-1.5 s temporal RF
        self.down3 = nn.Sequential(
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.bot_st1 = _SpaceTimeConv2d1dBlock(64, t_dilation=1, dropout=dropout)
        self.bot_st2 = _SpaceTimeConv2d1dBlock(64, t_dilation=4, dropout=dropout)

        # Decoder: 5x10 -> 9x20 -> 17x40 -> 34x80
        self.dec2_proj = nn.Sequential(
            nn.Conv2d(64 + 48, 48, kernel_size=3, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.dec2_st = _SpaceTimeConv2d1dBlock(48, t_dilation=1, dropout=dropout)

        self.dec1_proj = nn.Sequential(
            nn.Conv2d(48 + 32, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.dec1_st = _SpaceTimeConv2d1dBlock(32, t_dilation=2, dropout=dropout)
        self.dec1_to_hi = nn.Conv2d(32, 16, kernel_size=1)

        self.out_head = nn.Sequential(
            nn.Conv2d(16 + 12, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    @staticmethod
    def _bilinear_splat(
        xy: torch.Tensor,        # (B, T, M, 2) in rink inches
        feats: torch.Tensor,     # (B, T, M, C)
        mask: torch.Tensor,      # (B, T, M) float/bool
        H: int,
        W: int,
        cell_in: float,
    ) -> torch.Tensor:
        B, T, M, C = feats.shape
        BT = B * T
        gx = (xy[..., 0] / cell_in - 0.5).clamp(0.0, W - 1.0 - 1e-4)
        gy = (xy[..., 1] / cell_in - 0.5).clamp(0.0, H - 1.0 - 1e-4)
        x0 = gx.long()
        y0 = gy.long()
        x1 = (x0 + 1).clamp(max=W - 1)
        y1 = (y0 + 1).clamp(max=H - 1)
        fx = gx - x0.to(gx.dtype)
        fy = gy - y0.to(gy.dtype)
        mf = mask.to(gx.dtype)
        w00 = ((1.0 - fx) * (1.0 - fy) * mf).to(feats.dtype)
        w10 = (fx * (1.0 - fy) * mf).to(feats.dtype)
        w01 = ((1.0 - fx) * fy * mf).to(feats.dtype)
        w11 = (fx * fy * mf).to(feats.dtype)
        f_flat = feats.reshape(BT, M, C)
        canvas = feats.new_zeros((BT, H * W, C))
        for yi, xi, wi in ((y0, x0, w00), (y0, x1, w10), (y1, x0, w01), (y1, x1, w11)):
            idx = (yi * W + xi).reshape(BT, M, 1).expand(BT, M, C)
            canvas.scatter_add_(1, idx, f_flat * wi.reshape(BT, M, 1))
        return canvas.permute(0, 2, 1).reshape(BT, C, H, W)

    def forward(
        self,
        h: torch.Tensor,                       # (B, T, K+1, D)
        owner_logits: torch.Tensor,            # (B, T, K+1)
        release_logits: torch.Tensor,          # (B, T, K)
        receive_logits: torch.Tensor,          # (B, T, K)
        stick_offset: torch.Tensor,            # (B, T, K, 2)
        global_feat: torch.Tensor,             # (B, T, 24)
        player_xy: torch.Tensor,               # (B, T, K, 2)
        player_present: torch.Tensor,          # (B, T, K) bool
        player_team: torch.Tensor,             # (B, K)
        time_mask: torch.Tensor,               # (B, T) bool
        grid_evidence: torch.Tensor | None = None,  # (B, T, 2, 34, 80) float in [0, 1]
        return_feat: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T, K, _ = player_xy.shape
        BT = B * T
        dtype = h.dtype

        h_glob = h[:, :, 0, :]
        h_pl = h[:, :, 1:, :]
        own_p = torch.softmax(owner_logits, dim=-1)[:, :, 1:]
        rel_p = torch.sigmoid(release_logits)
        rec_p = torch.sigmoid(receive_logits)
        is_home = (player_team == 0)[:, None, :].expand(B, T, K).to(dtype)
        is_away = (player_team == 1)[:, None, :].expand(B, T, K).to(dtype)

        # 1. Full-res 34x80 evidence: occ + cand + carried stick-blade + tracked/coasted puck anchors
        if grid_evidence is not None:
            ev_bt = grid_evidence.to(dtype=dtype).reshape(BT, 2, FREE_GRID_H, FREE_GRID_W)
        else:
            ev_bt = h.new_zeros((BT, 2, FREE_GRID_H, FREE_GRID_W))

        stick_xy = torch.stack(
            [
                (player_xy[..., 0] + stick_offset[..., 0]).clamp(0.0, 2400.0),
                (player_xy[..., 1] + stick_offset[..., 1]).clamp(0.0, 1020.0),
            ],
            dim=-1,
        )
        stick_splat = self._bilinear_splat(
            stick_xy, own_p.unsqueeze(-1).to(dtype), player_present, FREE_GRID_H, FREE_GRID_W, FREE_GRID_CELL_IN
        )

        # Tracked / coasted puck anchor + velocity splat from global_feat (already respects blackout & symmetries!)
        is_trk = (global_feat[..., 0] > 0.5).to(dtype)
        is_cst = (global_feat[..., 1] > 0.5).to(dtype)
        has_pk = ((is_trk + is_cst) > 0.5) & time_mask
        pk_xy = torch.stack(
            [(global_feat[..., 4] * 2400.0).clamp(0.0, 2400.0), (global_feat[..., 5] * 1020.0).clamp(0.0, 1020.0)],
            dim=-1,
        ).unsqueeze(2)  # (B, T, 1, 2)
        pk_feats = torch.stack(
            [is_trk, is_cst, global_feat[..., 6].to(dtype), global_feat[..., 7].to(dtype)],
            dim=-1,
        ).unsqueeze(2)  # (B, T, 1, 4)
        pk_splat = self._bilinear_splat(
            pk_xy, pk_feats, has_pk.unsqueeze(2), FREE_GRID_H, FREE_GRID_W, FREE_GRID_CELL_IN
        )

        hi_in = torch.cat([ev_bt, stick_splat, pk_splat], dim=1)  # (BT, 7, 34, 80)

        # 2. Coarse 17x40 player splat + global scene + rink coords
        p_feat = torch.cat(
            [
                self.player_proj(h_pl),
                own_p.unsqueeze(-1),
                rel_p.unsqueeze(-1),
                rec_p.unsqueeze(-1),
                is_home.unsqueeze(-1),
                is_away.unsqueeze(-1),
            ],
            dim=-1,
        )  # (B, T, K, 37)
        p_splat = self._bilinear_splat(
            player_xy, p_feat, player_present, self.COARSE_H, self.COARSE_W, self.COARSE_CELL_IN
        )
        g_feat = self.global_proj(h_glob).reshape(BT, -1, 1, 1).expand(BT, -1, self.COARSE_H, self.COARSE_W)
        coords = self.coord_map.to(dtype=dtype).expand(BT, -1, -1, -1)

        def _run_unet(hi_x: torch.Tensor, p_x: torch.Tensor, g_x: torch.Tensor, c_x: torch.Tensor) -> torch.Tensor:
            hi_skip = self.hi_stem(hi_x)   # (BT, 12, 34, 80)
            hi_down = self.hi_down(hi_skip)  # (BT, 16, 17, 40)

            e1 = self.enc1_in(torch.cat([p_x, hi_down, g_x, c_x], dim=1))
            e1_st = self.enc1_st(e1.reshape(B, T, 32, self.COARSE_H, self.COARSE_W), time_mask)

            e2 = self.down2(e1_st.reshape(BT, 32, self.COARSE_H, self.COARSE_W))
            H2, W2 = e2.shape[-2], e2.shape[-1]
            e2_st = self.enc2_st(e2.reshape(B, T, 48, H2, W2), time_mask)

            b3 = self.down3(e2_st.reshape(BT, 48, H2, W2))
            H3, W3 = b3.shape[-2], b3.shape[-1]
            b3_st = self.bot_st1(b3.reshape(B, T, 64, H3, W3), time_mask)
            b3_st = self.bot_st2(b3_st, time_mask)

            u2 = F.interpolate(b3_st.reshape(BT, 64, H3, W3), size=(H2, W2), mode="bilinear", align_corners=False)
            d2 = self.dec2_proj(torch.cat([u2, e2_st.reshape(BT, 48, H2, W2)], dim=1))
            d2_st = self.dec2_st(d2.reshape(B, T, 48, H2, W2), time_mask)

            u1 = F.interpolate(
                d2_st.reshape(BT, 48, H2, W2), size=(self.COARSE_H, self.COARSE_W), mode="bilinear", align_corners=False
            )
            d1 = self.dec1_proj(torch.cat([u1, e1_st.reshape(BT, 32, self.COARSE_H, self.COARSE_W)], dim=1))
            d1_st = self.dec1_st(d1.reshape(B, T, 32, self.COARSE_H, self.COARSE_W), time_mask)

            d1_hi = self.dec1_to_hi(d1_st.reshape(BT, 32, self.COARSE_H, self.COARSE_W))
            u0 = F.interpolate(d1_hi, size=(FREE_GRID_H, FREE_GRID_W), mode="bilinear", align_corners=False)
            feat_hi = self.out_head[2](self.out_head[1](self.out_head[0](torch.cat([u0, hi_skip], dim=1))))
            logits_bt = self.out_head[3](feat_hi)
            if return_feat:
                return logits_bt, feat_hi
            return logits_bt

        if self.training and torch.is_grad_enabled():
            res = torch.utils.checkpoint.checkpoint(_run_unet, hi_in, p_splat, g_feat, coords, use_reentrant=False)
        else:
            res = _run_unet(hi_in, p_splat, g_feat, coords)
        if return_feat:
            logits, feat_hi = res
            return (
                logits.reshape(B, T, FREE_GRID_H, FREE_GRID_W),
                feat_hi.reshape(B, T, -1, FREE_GRID_H, FREE_GRID_W),
            )
        return res.reshape(B, T, FREE_GRID_H, FREE_GRID_W)


class SpatialAttentionBlock(nn.Module):
    """Multi-head self-attention across E = K+1 entities at each timestep with
    pairwise geometric attention bias ``[dx, dy, dist, same_team]``.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.geom_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )

    def forward(
        self,
        x: torch.Tensor,            # (B, T, E, D)
        geom_pair: torch.Tensor,    # (B, T, E, E, 4)
        ent_valid: torch.Tensor,    # (B, T, E) bool
    ) -> torch.Tensor:
        B, T, E, D = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(B * T, E, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (BT, H, E, dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        gbias = self.geom_mlp(geom_pair).permute(0, 1, 4, 2, 3).reshape(B * T, self.n_heads, E, E)
        scores = scores + gbias

        key_mask = ent_valid.reshape(B * T, 1, 1, E)
        scores = scores.masked_fill(~key_mask, -1e4)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, E, D)
        out = self.resid_drop(self.proj(out))
        return x + out * ent_valid.unsqueeze(-1).to(x.dtype)


class TemporalAttentionBlock(nn.Module):
    """Multi-head self-attention along T per persistent entity with relative
    time-offset bias.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.rel_t_bias = nn.Embedding(2 * MAX_REL_T + 1, n_heads)

    def forward(
        self,
        x: torch.Tensor,            # (B, T, E, D)
        ent_valid: torch.Tensor,    # (B, T, E) bool
    ) -> torch.Tensor:
        B, T, E, D = x.shape
        h = self.norm(x).permute(0, 2, 1, 3).reshape(B * E, T, D)
        qkv = self.qkv(h).view(B * E, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (BE, H, T, dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        idx = torch.arange(T, device=x.device)
        rel = (idx[:, None] - idx[None, :]).clamp(-MAX_REL_T, MAX_REL_T) + MAX_REL_T
        rbias = self.rel_t_bias(rel).permute(2, 0, 1).unsqueeze(0)  # (1, H, T, T)
        scores = scores + rbias

        ev = ent_valid.permute(0, 2, 1).reshape(B * E, T)  # (BE, T)
        # Allow self-attention on diagonal to avoid NaN softmax on all-False tracks
        eye = torch.eye(T, device=x.device, dtype=torch.bool).unsqueeze(0)
        key_ok = ev.unsqueeze(1) | eye  # (BE, T, T)
        scores = scores.masked_fill(~key_ok.unsqueeze(1), -1e4)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, E, T, D).permute(0, 2, 1, 3)
        out = self.resid_drop(self.proj(out))
        return x + out * ent_valid.unsqueeze(-1).to(x.dtype)


class SpaceTimeBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.spatial = SpatialAttentionBlock(d_model, n_heads, dropout)
        self.temporal = TemporalAttentionBlock(d_model, n_heads, dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, geom_pair: torch.Tensor, ent_valid: torch.Tensor) -> torch.Tensor:
        x = self.spatial(x, geom_pair, ent_valid)
        x = self.temporal(x, ent_valid)
        x = x + self.ffn(self.ffn_norm(x)) * ent_valid.unsqueeze(-1).to(x.dtype)
        return x


class GridToEntityFeedback(nn.Module):
    """Bi-directional feedback from the 2D+Time puck-density grid back to entity tokens.

    Samples the decoded 34x80 puck density, spatial gradients, neighborhood mass,
    and pre-head U-Net features at each player's skate and stick-blade coordinates,
    combines them with player-to-peak geometry, and refines entity representations
    through lightweight factorized space-time attention layers.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.15,
        *,
        n_layers: int = 2,
        feat_ch: int = 16,
    ) -> None:
        super().__init__()
        grid_ch = int(feat_ch) + 5  # [feat_hi(16), prob*20, logr, pool3, dx, dy]
        pl_in_dim = 2 * grid_ch + 5  # skate + stick samples + [dx_pk, dy_pk, dist_pk, max_p, ent]
        gl_in_dim = grid_ch + 5      # peak sample + [pk_x, pk_y, max_p, ent, pk_logr]

        self.player_fb = nn.Sequential(
            nn.Linear(pl_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.global_fb = nn.Sequential(
            nn.Linear(gl_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        nn.init.zeros_(self.player_fb[-1].weight)
        nn.init.zeros_(self.player_fb[-1].bias)
        nn.init.zeros_(self.global_fb[-1].weight)
        nn.init.zeros_(self.global_fb[-1].bias)

        self.blocks = nn.ModuleList(
            [SpaceTimeBlock(d_model, n_heads, dropout) for _ in range(int(n_layers))]
        )
        self.out_norm = nn.LayerNorm(d_model)

    @staticmethod
    def _sample_grid(grid_map: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        # grid_map: (B*T, C, H, W), xy: (B, T, M, 2) in rink inches
        B, T, M, _ = xy.shape
        BT = B * T
        gx = (xy[..., 0].clamp(0.0, 2400.0) / 2400.0) * 2.0 - 1.0
        gy = (xy[..., 1].clamp(0.0, 1020.0) / 1020.0) * 2.0 - 1.0
        coords = torch.stack([gx, gy], dim=-1).reshape(BT, M, 1, 2).to(grid_map.dtype)
        samp = F.grid_sample(
            grid_map, coords, mode="bilinear", padding_mode="border", align_corners=False
        )  # (BT, C, M, 1)
        return samp.squeeze(-1).permute(0, 2, 1).reshape(B, T, M, -1)

    def forward(
        self,
        h: torch.Tensor,               # (B, T, K+1, D)
        grid_logits: torch.Tensor,     # (B, T, 34, 80)
        feat_hi: torch.Tensor,         # (B, T, 16, 34, 80)
        player_xy: torch.Tensor,       # (B, T, K, 2)
        stick_offset: torch.Tensor,    # (B, T, K, 2)
        geom_pair: torch.Tensor,       # (B, T, K+1, K+1, 4)
        ent_valid: torch.Tensor,       # (B, T, K+1) bool
    ) -> torch.Tensor:
        B, T, K, _ = player_xy.shape
        BT = B * T
        dtype = h.dtype

        fg_flat = torch.softmax(grid_logits.float().reshape(BT, -1), dim=-1)
        fg_max_p, flat_idx = fg_flat.max(dim=-1)
        fg_ent = -(fg_flat * torch.log(fg_flat.clamp(min=1e-12))).sum(dim=-1) / 8.0

        pk_y = ((flat_idx // FREE_GRID_W).float() + 0.5) * FREE_GRID_CELL_IN
        pk_x = ((flat_idx % FREE_GRID_W).float() + 0.5) * FREE_GRID_CELL_IN
        pk_xy = torch.stack([pk_x, pk_y], dim=-1).reshape(B, T, 2)
        fg_max_bt = fg_max_p.reshape(B, T)
        fg_ent_bt = fg_ent.reshape(B, T)

        fg_p2d = fg_flat.reshape(BT, 1, FREE_GRID_H, FREE_GRID_W)
        fg_logr = torch.log(fg_p2d * float(FREE_GRID_H * FREE_GRID_W) + 1e-3) / 6.0
        fg_pool3 = F.avg_pool2d(fg_p2d, kernel_size=3, stride=1, padding=1) * 9.0
        fg_dx = 0.5 * (
            F.pad(fg_p2d, (0, 1, 0, 0), mode="replicate")[..., :, 1:]
            - F.pad(fg_p2d, (1, 0, 0, 0), mode="replicate")[..., :, :-1]
        ) * 20.0
        fg_dy = 0.5 * (
            F.pad(fg_p2d, (0, 0, 0, 1), mode="replicate")[..., 1:, :]
            - F.pad(fg_p2d, (0, 0, 1, 0), mode="replicate")[..., :-1, :]
        ) * 20.0

        density_ch = torch.cat([fg_p2d * 20.0, fg_logr, fg_pool3, fg_dx, fg_dy], dim=1).to(dtype)
        grid_map = torch.cat([feat_hi.reshape(BT, -1, FREE_GRID_H, FREE_GRID_W).to(dtype), density_ch], dim=1)

        skate_samp = self._sample_grid(grid_map, player_xy)
        stick_xy = torch.stack(
            [
                (player_xy[..., 0] + stick_offset[..., 0]).clamp(0.0, 2400.0),
                (player_xy[..., 1] + stick_offset[..., 1]).clamp(0.0, 1020.0),
            ],
            dim=-1,
        )
        stick_samp = self._sample_grid(grid_map, stick_xy)
        pk_samp = self._sample_grid(grid_map, pk_xy.unsqueeze(2)).squeeze(2)

        dx_pk = ((player_xy[..., 0] - pk_xy[:, :, None, 0]) / 600.0).clamp(-4.0, 4.0)
        dy_pk = ((player_xy[..., 1] - pk_xy[:, :, None, 1]) / 600.0).clamp(-4.0, 4.0)
        dist_pk = torch.hypot(dx_pk, dy_pk).clamp(max=4.0)
        pl_geom = torch.stack(
            [
                dx_pk,
                dy_pk,
                dist_pk,
                fg_max_bt[:, :, None].expand(B, T, K),
                fg_ent_bt[:, :, None].expand(B, T, K),
            ],
            dim=-1,
        ).to(dtype)
        pl_in = torch.cat([skate_samp, stick_samp, pl_geom], dim=-1)

        pk_logr = torch.log(fg_max_bt * float(FREE_GRID_H * FREE_GRID_W) + 1e-3) / 6.0
        gl_stats = torch.stack(
            [pk_xy[..., 0] / 2400.0, pk_xy[..., 1] / 1020.0, fg_max_bt, fg_ent_bt, pk_logr],
            dim=-1,
        ).to(dtype)
        gl_in = torch.cat([pk_samp, gl_stats], dim=-1)

        h_gl = h[:, :, 0:1, :] + self.global_fb(gl_in).unsqueeze(2) * ent_valid[:, :, 0:1, None].to(dtype)
        h_pl = h[:, :, 1:, :] + self.player_fb(pl_in) * ent_valid[:, :, 1:, None].to(dtype)
        x = torch.cat([h_gl, h_pl], dim=2)
        for blk in self.blocks:
            x = blk(x, geom_pair, ent_valid)
        return self.out_norm(x)


class ControlTurnoverHead(nn.Module):
    """Detached temporal control-span and turnover-boundary head.

    Operates on detached Stage-2 entity representations plus detached ownership
    and release/reception probabilities so its loss never dilutes the spatial
    puck-density grid or entity backbone. Uses multi-scale temporal Conv1d
    (receptive field +/-0.6 s) and cross-player attention to distinguish
    established control from brief touches and locate team-switch boundaries.
    """

    def __init__(self, d_model: int, dropout: float = 0.15, hidden: int = 128) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(d_model + 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.tconv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1)
        self.tconv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)
        self.tnorm1 = nn.LayerNorm(hidden)
        self.tnorm2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.sp_norm = nn.LayerNorm(hidden)
        self.sp_attn = nn.MultiheadAttention(hidden, num_heads=4, dropout=dropout, batch_first=True)
        self.out_norm = nn.LayerNorm(hidden)
        self.ctrl_out = nn.Linear(hidden, 1)
        self.to_out = nn.Linear(hidden, 1)

    def forward(
        self,
        h: torch.Tensor,              # (B, T, K+1, D)
        owner_logits: torch.Tensor,   # (B, T, K+1)
        release_logits: torch.Tensor, # (B, T, K)
        receive_logits: torch.Tensor, # (B, T, K)
        ent_valid: torch.Tensor,      # (B, T, K+1) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, E, _ = h.shape
        h_d = h.detach()
        own_p = torch.softmax(owner_logits.detach().float(), dim=-1).to(h_d.dtype)
        rel_p = torch.cat([own_p.new_zeros((B, T, 1)), torch.sigmoid(release_logits.detach().float()).to(h_d.dtype)], dim=-1)
        rec_p = torch.cat([own_p.new_zeros((B, T, 1)), torch.sigmoid(receive_logits.detach().float()).to(h_d.dtype)], dim=-1)
        x = self.in_proj(torch.cat([h_d, own_p.unsqueeze(-1), rel_p.unsqueeze(-1), rec_p.unsqueeze(-1)], dim=-1))
        m_f = ent_valid.unsqueeze(-1).to(x.dtype)
        x = x * m_f

        # Multi-scale temporal residual Conv1d along each entity track
        xt = x.permute(0, 2, 3, 1).reshape(B * E, -1, T)
        c1 = F.gelu(self.tconv1(xt)).reshape(B, E, -1, T).permute(0, 3, 1, 2)
        x = self.tnorm1(x + self.drop(c1)) * m_f
        xt2 = x.permute(0, 2, 3, 1).reshape(B * E, -1, T)
        c2 = F.gelu(self.tconv2(xt2)).reshape(B, E, -1, T).permute(0, 3, 1, 2)
        x = self.tnorm2(x + self.drop(c2)) * m_f

        # Cross-player spatial attention per frame (captures contested battles & takeaways)
        xs = self.sp_norm(x).reshape(B * T, E, -1)
        kpm = (~ent_valid).reshape(B * T, E)
        kpm = kpm.clone()
        kpm[:, 0] = False
        sa, _ = self.sp_attn(xs, xs, xs, key_padding_mask=kpm, need_weights=False)
        x = self.out_norm(x + self.drop(sa.reshape(B, T, E, -1))) * m_f

        ctrl_logits = self.ctrl_out(x).squeeze(-1).masked_fill(~ent_valid, -1e4)
        to_logits = self.to_out(x[:, :, 0, :]).squeeze(-1)
        return ctrl_logits, to_logits


class EntityPuckTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.player_proj = nn.Sequential(
            nn.Linear(cfg.player_feat_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(cfg.global_feat_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(D, D),
        )
        self.free_token = nn.Parameter(torch.randn(1, 1, 1, D) * 0.02)

        if cfg.vis_dim > 0:
            if cfg.vis_bottleneck > 0:
                v_drop = max(cfg.dropout, 0.35)
                self.vis_proj = nn.Sequential(
                    nn.LayerNorm(cfg.vis_dim),
                    nn.Dropout(v_drop),
                    nn.Linear(cfg.vis_dim, cfg.vis_bottleneck),
                    nn.LayerNorm(cfg.vis_bottleneck),
                    nn.GELU(),
                    nn.Dropout(v_drop),
                    nn.Linear(cfg.vis_bottleneck, D),
                )
            else:
                self.vis_proj = nn.Sequential(
                    nn.LayerNorm(cfg.vis_dim),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.vis_dim, D),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(D, D),
                )
            # Local temporal motion conv (0.2 s window along each player's track:
            # captures stick sweep, release snap, and head turn before spatial attn).
            self.vis_tconv = nn.Conv1d(D, D, kernel_size=3, padding=1, groups=4)
            self.vis_tnorm = nn.LayerNorm(D)
            self.vis_gate = nn.Parameter(torch.tensor(0.35))
        else:
            self.vis_proj = None
            self.vis_tconv = None
            self.vis_tnorm = None
            self.vis_gate = None

        self.blocks = nn.ModuleList(
            [SpaceTimeBlock(D, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.out_norm = nn.LayerNorm(D)

        # Prediction heads
        self.owner_head = nn.Linear(D, 1)         # applied to all E = K+1 slots
        self.event_head = nn.Linear(D, 2)         # release, reception on player slots 1..K
        self.stick_offset_head = nn.Linear(D, 2)  # player-relative stick offset (in)
        self.free_xy_head = nn.Linear(D, 2)       # free-ice rink XY prediction
        if cfg.ctrl_head:
            self.ctrl_to_head: ControlTurnoverHead | None = ControlTurnoverHead(D, cfg.dropout)
        else:
            self.ctrl_to_head = None
        if cfg.spacetime_grid:
            self.free_grid_head: nn.Module | None = SpaceTimeGridHead(D, cfg.dropout)
        elif cfg.free_grid:
            self.free_grid_head = PlayerSplattedGridHead(D, cfg.dropout)
        else:
            self.free_grid_head = None

        if cfg.grid_feedback:
            if not cfg.spacetime_grid:
                raise ValueError("grid_feedback requires spacetime_grid=True")
            self.grid_feedback: GridToEntityFeedback | None = GridToEntityFeedback(
                D, cfg.n_heads, cfg.dropout, n_layers=cfg.grid_feedback_layers
            )
            self.ref_owner_head: nn.Linear | None = nn.Linear(D, 1)
            self.ref_event_head: nn.Linear | None = nn.Linear(D, 2)
            self.ref_stick_offset_head: nn.Linear | None = nn.Linear(D, 2)
            self.ref_free_xy_head: nn.Linear | None = nn.Linear(D, 2)
        else:
            self.grid_feedback = None
            self.ref_owner_head = None
            self.ref_event_head = None
            self.ref_stick_offset_head = None
            self.ref_free_xy_head = None

        # Pass-origin spatiotemporal pointer head
        dp = cfg.d_ptr
        self.ptr_drop = nn.Dropout(max(cfg.dropout, 0.35 if cfg.grid_feedback else 0.25))
        self.ptr_q = nn.Linear(D, dp)
        self.ptr_k = nn.Linear(D, dp)
        self.ptr_rel_t = nn.Embedding(PTR_LOOKBACK + 1, dp)
        self.ptr_pair_mlp = nn.Sequential(
            nn.Linear(5, 64),
            nn.GELU(),
            nn.Linear(64, dp),
        )
        self.ptr_none = nn.Sequential(
            nn.Linear(D, dp),
            nn.GELU(),
            nn.Dropout(max(cfg.dropout, 0.25)),
            nn.Linear(dp, 1),
        )

    @staticmethod
    def _build_geom_pair(
        player_xy: torch.Tensor,      # (B, T, K, 2)
        player_team: torch.Tensor,    # (B, K)
    ) -> torch.Tensor:
        B, T, K, _ = player_xy.shape
        E = K + 1
        geom = player_xy.new_zeros((B, T, E, E, 4))
        dx = (player_xy[:, :, None, :, 0] - player_xy[:, :, :, None, 0]) / 500.0
        dy = (player_xy[:, :, None, :, 1] - player_xy[:, :, :, None, 1]) / 500.0
        dist = torch.hypot(dx, dy).clamp(max=4.0)
        same = (player_team[:, :, None] == player_team[:, None, :]) & (player_team[:, :, None] >= 0)
        same_f = same[:, None, :, :].expand(B, T, K, K).to(player_xy.dtype)
        geom[:, :, 1:, 1:, 0] = dx.clamp(-4.0, 4.0)
        geom[:, :, 1:, 1:, 1] = dy.clamp(-4.0, 4.0)
        geom[:, :, 1:, 1:, 2] = dist
        geom[:, :, 1:, 1:, 3] = same_f
        return geom

    def forward(
        self,
        player_feat: torch.Tensor,
        global_feat: torch.Tensor,
        player_xy: torch.Tensor,
        player_present: torch.Tensor,
        player_team: torch.Tensor,
        time_mask: torch.Tensor,
        player_vis: torch.Tensor | None = None,
        player_vis_valid: torch.Tensor | None = None,
        grid_evidence: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, T, K, _ = player_feat.shape
        p_emb = self.player_proj(player_feat)
        if self.vis_proj is not None and player_vis is not None:
            pv = player_vis
            if self.cfg.vis_frame_center:
                # L2-normalize each 384-d region and subtract per-frame mean across
                # valid players so arena lighting/camera/broadcast style cancels out.
                B0, T0, K0, D0 = pv.shape
                if D0 % 384 == 0:
                    pv = F.normalize(pv.view(B0, T0, K0, -1, 384), dim=-1).view(B0, T0, K0, D0)
                else:
                    pv = F.normalize(pv, dim=-1)
                if player_vis_valid is not None:
                    vm = player_vis_valid.unsqueeze(-1).to(pv.dtype)
                    mean_f = (pv * vm).sum(dim=2, keepdim=True) / vm.sum(dim=2, keepdim=True).clamp(min=1.0)
                    pv = (pv - mean_f) * vm
                else:
                    pv = pv - pv.mean(dim=2, keepdim=True)
            v_emb = self.vis_proj(pv)
            if player_vis_valid is not None:
                v_mask = player_vis_valid.unsqueeze(-1).to(v_emb.dtype)
                v_emb = v_emb * v_mask
            else:
                v_mask = None
            # Apply local temporal conv along T per persistent player slot
            if self.vis_tconv is not None and self.vis_tnorm is not None:
                vt = v_emb.permute(0, 2, 3, 1).reshape(B * K, -1, T)
                vt = self.vis_tconv(vt).reshape(B, K, -1, T).permute(0, 3, 1, 2)
                v_emb = self.vis_tnorm(v_emb + F.gelu(vt))
                if v_mask is not None:
                    v_emb = v_emb * v_mask
            p_emb = p_emb + self.vis_gate * v_emb

        g_emb = self.global_proj(global_feat).unsqueeze(2) + self.free_token
        x = torch.cat([g_emb, p_emb], dim=2)  # (B, T, K+1, D)

        ent_valid = torch.cat([time_mask.unsqueeze(-1), player_present & time_mask.unsqueeze(-1)], dim=2)
        geom_pair = self._build_geom_pair(player_xy, player_team)

        for blk in self.blocks:
            x = blk(x, geom_pair, ent_valid)

        h = self.out_norm(x)
        owner_logits = self.owner_head(h).squeeze(-1)  # (B, T, K+1)
        owner_logits = owner_logits.masked_fill(~ent_valid, -1e4)

        ev = self.event_head(h[:, :, 1:, :])  # (B, T, K, 2)
        release_logits = ev[..., 0]
        receive_logits = ev[..., 1]

        stick_off = torch.tanh(self.stick_offset_head(h[:, :, 1:, :])) * 84.0  # (B, T, K, 2)
        free_xy = torch.sigmoid(self.free_xy_head(h[:, :, 0, :]))
        free_xy = torch.stack([free_xy[..., 0] * 2400.0, free_xy[..., 1] * 1020.0], dim=-1)

        out_dict = {
            "h": h,
            "owner_logits": owner_logits,
            "release_logits": release_logits,
            "receive_logits": receive_logits,
            "stick_offset": stick_off,
            "free_xy": free_xy,
        }
        if self.free_grid_head is not None:
            if isinstance(self.free_grid_head, SpaceTimeGridHead):
                if self.grid_feedback is not None:
                    fg_logits, feat_hi = self.free_grid_head(
                        h,
                        owner_logits,
                        release_logits,
                        receive_logits,
                        stick_off,
                        global_feat,
                        player_xy,
                        player_present & time_mask.unsqueeze(-1),
                        player_team,
                        time_mask,
                        grid_evidence=grid_evidence,
                        return_feat=True,
                    )
                    out_dict["free_grid_logits"] = fg_logits
                    out_dict["stage1"] = {
                        "h": h,
                        "owner_logits": owner_logits,
                        "release_logits": release_logits,
                        "receive_logits": receive_logits,
                        "stick_offset": stick_off,
                        "free_xy": free_xy,
                    }
                    h_ref = self.grid_feedback(
                        h, fg_logits, feat_hi, player_xy, stick_off, geom_pair, ent_valid
                    )
                    assert self.ref_owner_head is not None
                    assert self.ref_event_head is not None
                    assert self.ref_stick_offset_head is not None
                    assert self.ref_free_xy_head is not None
                    ref_owner = self.ref_owner_head(h_ref).squeeze(-1).masked_fill(~ent_valid, -1e4)
                    ref_ev = self.ref_event_head(h_ref[:, :, 1:, :])
                    ref_stick = torch.tanh(self.ref_stick_offset_head(h_ref[:, :, 1:, :])) * 84.0
                    ref_fxy = torch.sigmoid(self.ref_free_xy_head(h_ref[:, :, 0, :]))
                    ref_fxy = torch.stack([ref_fxy[..., 0] * 2400.0, ref_fxy[..., 1] * 1020.0], dim=-1)
                    out_dict["h"] = h_ref
                    out_dict["owner_logits"] = ref_owner
                    out_dict["release_logits"] = ref_ev[..., 0]
                    out_dict["receive_logits"] = ref_ev[..., 1]
                    out_dict["stick_offset"] = ref_stick
                    out_dict["free_xy"] = ref_fxy
                else:
                    out_dict["free_grid_logits"] = self.free_grid_head(
                        h,
                        owner_logits,
                        release_logits,
                        receive_logits,
                        stick_off,
                        global_feat,
                        player_xy,
                        player_present & time_mask.unsqueeze(-1),
                        player_team,
                        time_mask,
                        grid_evidence=grid_evidence,
                    )
            else:
                out_dict["free_grid_logits"] = self.free_grid_head(
                    h,
                    owner_logits,
                    release_logits,
                    receive_logits,
                    player_xy,
                    player_present & time_mask.unsqueeze(-1),
                    player_team,
                )
        if self.ctrl_to_head is not None:
            c_logits, to_logits = self.ctrl_to_head(
                out_dict["h"],
                out_dict["owner_logits"],
                out_dict["release_logits"],
                out_dict["receive_logits"],
                ent_valid,
            )
            out_dict["ctrl_logits"] = c_logits
            out_dict["turnover_logits"] = to_logits
        return out_dict

    def score_pass_queries(
        self,
        out: dict[str, Any],
        player_xy: torch.Tensor,
        player_present: torch.Tensor,
        player_team: torch.Tensor,
        queries: torch.Tensor,  # (Q, 3): [batch_idx, t_q, rec_slot]
        *,
        blend_stage1: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score pass origin for Q queries.

        Returns ``(logits, valid_mask)`` where ``logits`` has shape
        ``(Q, 1 + PTR_LOOKBACK * K)``: index 0 is ``[NO_PASS]``, index
        ``1 + dt_idx * K + passer_slot`` corresponds to ``t_k = t_q - (dt_idx + 1)``
        for ``dt_idx in 0..PTR_LOOKBACK-1``.
        """
        if blend_stage1 and "stage1" in out:
            l2, v_full = self.score_pass_queries(
                out, player_xy, player_present, player_team, queries, blend_stage1=False
            )
            l1, _ = self.score_pass_queries(
                out["stage1"], player_xy, player_present, player_team, queries, blend_stage1=False
            )
            return 0.5 * (l1 + l2), v_full
        h = out["h"]
        rel_logits = out["release_logits"]
        own_logits = out["owner_logits"][:, :, 1:]  # (B, T, K)
        device = h.device
        Q = queries.shape[0]
        K = player_xy.shape[2]
        if Q == 0:
            return h.new_zeros((0, 1 + PTR_LOOKBACK * K)), torch.zeros((0, 1 + PTR_LOOKBACK * K), dtype=torch.bool, device=device)

        b_idx = queries[:, 0]
        t_q = queries[:, 1]
        r_slot = queries[:, 2]

        h_q = self.ptr_drop(h[b_idx, t_q, r_slot + 1])          # (Q, D)
        xy_q = player_xy[b_idx, t_q, r_slot]     # (Q, 2)
        team_q = player_team[b_idx, r_slot]      # (Q,)

        q_vec = self.ptr_q(h_q)                  # (Q, dp)
        none_logit = self.ptr_none(h_q)          # (Q, 1)

        dt_steps = torch.arange(1, PTR_LOOKBACK + 1, device=device)  # (W,)
        t_k = t_q[:, None] - dt_steps[None, :]                       # (Q, W)
        t_in_bounds = t_k >= 0
        t_k_clamped = t_k.clamp(min=0)

        # Gather history across (Q, W, K)
        b_exp = b_idx[:, None].expand(Q, PTR_LOOKBACK)
        h_hist = self.ptr_drop(h[b_exp, t_k_clamped, 1:, :])                  # (Q, W, K, D)
        xy_hist = player_xy[b_exp, t_k_clamped, :, :]          # (Q, W, K, 2)
        pres_hist = player_present[b_exp, t_k_clamped, :]      # (Q, W, K)
        rel_hist = torch.sigmoid(rel_logits[b_exp, t_k_clamped, :])   # (Q, W, K)
        own_hist = torch.softmax(out["owner_logits"][b_exp, t_k_clamped, :], dim=-1)[..., 1:]  # (Q, W, K)

        dx = ((xy_hist[..., 0] - xy_q[:, None, None, 0]) / 500.0).clamp(-4.0, 4.0)
        dy = ((xy_hist[..., 1] - xy_q[:, None, None, 1]) / 500.0).clamp(-4.0, 4.0)
        dist = torch.hypot(dx, dy).clamp(max=4.0)
        pair_feats = torch.stack([dx, dy, dist, rel_hist, own_hist], dim=-1)  # (Q, W, K, 5)

        k_vec = (
            self.ptr_k(h_hist)
            + self.ptr_rel_t(dt_steps)[None, :, None, :]
            + self.ptr_pair_mlp(pair_feats)
        )  # (Q, W, K, dp)

        cand_logits = (q_vec[:, None, None, :] * k_vec).sum(dim=-1) / math.sqrt(self.cfg.d_ptr)  # (Q, W, K)

        # Valid candidate: in time bounds, present, same team, different player from receiver
        k_range = torch.arange(K, device=device)[None, None, :]
        same_team = (player_team[b_idx][:, None, :] == team_q[:, None, None]) & (team_q[:, None, None] >= 0)
        diff_player = k_range != r_slot[:, None, None]
        valid = t_in_bounds[:, :, None] & pres_hist & same_team & diff_player  # (Q, W, K)

        cand_logits = cand_logits.masked_fill(~valid, -1e4).reshape(Q, PTR_LOOKBACK * K)
        logits = torch.cat([none_logit, cand_logits], dim=1)
        valid_full = torch.cat([torch.ones((Q, 1), dtype=torch.bool, device=device), valid.reshape(Q, PTR_LOOKBACK * K)], dim=1)
        return logits, valid_full
