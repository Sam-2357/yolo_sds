#!/usr/bin/env python3
"""
GSD overlays with variable-height vertical bins and gv/gu rulers.

- 5 columns (uniform width), 20 rows (variable height driven by gimbal pitch).
- Rows are taller near the bottom and shorter near the top as pitch approaches horizon.
  Mapping ensures:
    |pitch| = 90° (nadir)       -> all rows same height (n)
    |pitch| = 0°  (horizon)     -> top row ~ n/2, bottom row ~ 2n (bottom/top ≈ 4x)
  Intermediate angles interpolate smoothly with an exponential schedule.

- Overlays annotate each valid cell with:
    A  (m^2/px), gv and gu (cm/px).
- Left ruler: gv(v) along the image height (computed on the center column).
- Bottom ruler: gu(u) along the image width (computed near the bottom).

Inputs:
  --metadata  data/metadata_full_clean.json (SeaDronesSee bundle)
  --images    data/images

Outputs:
  --out-dir   outputs/gsd_overlays_varbins (overlay images saved with the same
              resolution and file extension as inputs, e.g., .jpg)

Note:
  We do not need image-based horizon detection to compute GSD. We draw the
  predicted horizon (red) only if the geometric gate says it can cross the FOV.
"""

from __future__ import annotations
import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple, List, Set

import cv2
import numpy as np
import pandas as pd


# =========================
# Intrinsics / basic helpers
# =========================

def K_from_mm(f_mm: float, sensor_w_mm: float, sensor_h_mm: float,
              W_px: int, H_px: int) -> np.ndarray:
    fx = f_mm / sensor_w_mm * W_px
    fy = f_mm / sensor_h_mm * H_px
    cx = W_px / 2.0
    cy = H_px / 2.0
    return np.array([[fx, 0.0, cx],
                     [0.0, fy, cy],
                     [0.0, 0.0, 1.0]], dtype=float)


def dji_pitch(pitch_raw_deg: float) -> float:
    """
    Normalize to DJI: 0° = horizon, -90° = nadir (down).
    Many logs store downward-positive; flip if needed.
    """
    p = float(pitch_raw_deg)
    if 0.0 <= p <= 90.0:   # downward-positive
        return -p
    if -90.0 <= p <= 0.0:
        return p
    return float(np.clip(p, -90.0, 90.0))


# =========================
# Robust world-from-camera rotation
# =========================

def build_Rwc_from_ypr(yaw_deg: float, pitch_dji_deg: float,
                       roll_deg: float = 0.0,
                       world_up: Tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    """
    Independent yaw (world Z), DJI pitch (tilt from nadir), and roll (about optical axis).
    Returns R_wc whose columns are camera x=right, y=up, z=forward, in world coords.
    """
    theta = np.deg2rad(90.0 + float(pitch_dji_deg))   # 0=nadir, pi/2=horizon
    yaw   = np.deg2rad(float(yaw_deg))
    roll  = np.deg2rad(float(roll_deg))

    # Forward when yaw=0: look down by theta from nadir along +Y
    f0 = np.array([0.0, np.sin(theta), -np.cos(theta)], float)

    # Yaw about world Z
    cz, sz = np.cos(yaw), np.sin(yaw)
    Rz_yaw = np.array([[cz, -sz, 0.0],
                       [sz,  cz, 0.0],
                       [0.0, 0.0, 1.0]], float)
    f = Rz_yaw @ f0
    f /= (np.linalg.norm(f) + 1e-12)

    # Right axis
    wup = np.asarray(world_up, float)
    r = np.cross(f, wup)
    if np.linalg.norm(r) < 1e-6:  # degenerate
        r = np.array([1.0, 0.0, 0.0], float)
    r /= np.linalg.norm(r)

    # Up axis
    u = np.cross(r, f); u /= np.linalg.norm(u)

    # Roll about forward
    cr, sr = np.cos(roll), np.sin(roll)
    r_ =  cr * r + sr * u
    u_ = -sr * r + cr * u

    return np.column_stack([r_, u_, f])


def compute_M(R_wc: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    d = M @ [u, v, 1]^T is the world ray for pixel (u,v).
    """
    F = np.diag([1.0, -1.0, 1.0])   # v-down -> y-up
    K_inv = np.linalg.inv(K)
    return R_wc @ (F @ K_inv)


# =========================
# Horizon gate (geometry only)
# =========================

def dz_at(M: np.ndarray, u: float, v: float) -> float:
    d = M @ np.array([u, v, 1.0], float)
    return float(d[2])


def horizon_can_cross_fov(M: np.ndarray, W: int, H: int, eps: float = 1e-6) -> bool:
    corners = np.array([[0,   0,   1.0],
                        [W-1, 0,   1.0],
                        [0,   H-1, 1.0],
                        [W-1, H-1, 1.0]], float).T
    dz = (M @ corners)[2]
    return (dz.min() < -eps) and (dz.max() > eps)


def predicted_horizon_abc(M: np.ndarray) -> Tuple[float, float, float]:
    return float(M[2, 0]), float(M[2, 1]), float(M[2, 2])


# =========================
# Variable-height vertical binning
# =========================

def vertical_edges_variable(H: int, NY: int, pitch_dji_deg: float) -> np.ndarray:
    """
    Build NY+1 pixel edges for vertical bins whose heights vary with gimbal pitch.

    Let A = |pitch_dji_deg| in [0,90]. Define a smooth scale s(A) from 2 (horizon) to 1 (nadir):
        s(A) = 2 ** ((90 - A) / 90)
      A=90 -> s=1.0 (uniform rows), A=0 -> s=2.0 (top ~0.5n, bottom ~2n).

    Desired per-row relative heights vary linearly from top_scale=1/s to bottom_scale=s.
    We normalize so total sums to H, then cumulative-sum to edges.
    """
    A = abs(float(pitch_dji_deg))
    s = 2.0 ** ((90.0 - A) / 90.0)   # 1.0 .. 2.0

    top_scale    = 1.0 / s           # at top: 0.5 when s=2
    bottom_scale = s                 # at bottom: 2.0 when s=2

    # Row center weights (top->bottom): linear in j from top_scale to bottom_scale
    j = np.arange(NY, dtype=float)
    w = top_scale + (bottom_scale - top_scale) * ((j + 0.5) / NY)  # NY weights
    w = np.maximum(w, 1e-6)
    heights = (H * w / w.sum())   # pixel heights per row; sum(heights) = H

    # Edges by cumulative sum
    v_edges = np.zeros(NY + 1, float)
    v_edges[1:] = np.cumsum(heights)
    # Ensure integer monotonic edges in [0,H]
    v_edges = np.clip(v_edges, 0.0, float(H))
    return v_edges


def horizontal_edges_uniform(W: int, NX: int) -> np.ndarray:
    return np.linspace(0.0, float(W), NX + 1)


# =========================
# Analytic Jacobian -> GSD
# =========================

@dataclass
class GSDGrid:
    UU: np.ndarray
    VV: np.ndarray
    gu: np.ndarray
    gv: np.ndarray
    A:  np.ndarray
    kappa: np.ndarray
    valid: np.ndarray
    M: np.ndarray
    u_edges: np.ndarray
    v_edges: np.ndarray


def gsd_metrics_at(H_agl_m: float, M: np.ndarray, u: float, v: float, eps: float = 1e-9):
    d = M @ np.array([u, v, 1.0], float)
    dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
    if dz >= -eps:
        return np.nan, np.nan, np.nan, np.nan, False

    # Rows of M
    m11, m12 = float(M[0, 0]), float(M[0, 1])
    m21, m22 = float(M[1, 0]), float(M[1, 1])
    m31, m32 = float(M[2, 0]), float(M[2, 1])
    s = dz * dz

    dPx_du = -H_agl_m * (m11 * dz - dx * m31) / s
    dPy_du = -H_agl_m * (m21 * dz - dy * m31) / s
    dPx_dv = -H_agl_m * (m12 * dz - dx * m32) / s
    dPy_dv = -H_agl_m * (m22 * dz - dy * m32) / s

    gu = float(np.hypot(dPx_du, dPy_du))                         # m/px
    gv = float(np.hypot(dPx_dv, dPy_dv))                         # m/px
    A  = float(abs(dPx_du * dPy_dv - dPx_dv * dPy_du))           # m^2/px
    kappa = float(1.0 / max(abs(dz), eps))
    return gu, gv, A, kappa, True


def compute_gsd_grid(W: int, H: int, H_agl_m: float,
                     pitch_raw_deg: float, K: np.ndarray,
                     NX: int = 5, NY: int = 20,
                     eps_safe: float = 1e-9,
                     pitch_bias_deg: float = 0.0) -> GSDGrid:

    """
    Build M from metadata, then sample at the centers of variable-height bins.
    """
    pitch = dji_pitch(pitch_raw_deg) + float(pitch_bias_deg)
    R_wc = build_Rwc_from_ypr(yaw_deg=0.0, pitch_dji_deg=pitch, roll_deg=0.0)
    M = compute_M(R_wc, K)

    u_edges = horizontal_edges_uniform(W, NX)
    v_edges = vertical_edges_variable(H, NY, pitch)  # <- variable-height rows

    # centers
    u_centers = 0.5 * (u_edges[:-1] + u_edges[1:])
    v_centers = 0.5 * (v_edges[:-1] + v_edges[1:])
    UU, VV = np.meshgrid(u_centers, v_centers)   # (NY,NX)

    gu = np.full((NY, NX), np.nan, float)
    gv = np.full((NY, NX), np.nan, float)
    A  = np.full((NY, NX), np.nan, float)
    kappa = np.full((NY, NX), np.nan, float)
    valid = np.zeros((NY, NX), bool)

    for j in range(NY):
        for i in range(NX):
            g_u, g_v, area, kap, ok = gsd_metrics_at(H_agl_m, M, float(UU[j, i]), float(VV[j, i]), eps_safe)
            gu[j, i] = g_u
            gv[j, i] = g_v
            A[j, i]  = area
            kappa[j, i] = kap
            valid[j, i] = ok

    return GSDGrid(UU=UU, VV=VV, gu=gu, gv=gv, A=A, kappa=kappa, valid=valid,
                   M=M, u_edges=u_edges, v_edges=v_edges)


# =========================
# Rulers (gv along height, gu along width)
# =========================

def compute_gv_profile(H_agl_m: float, M: np.ndarray, W: int, H: int,
                       samples: int = 200, u_frac: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    gv(v) along a fixed column u = u_frac*W.
    Returns (v_coords_px, gv_m_per_px) for valid (dz<0) rows.
    """
    u = u_frac * (W - 1)
    vv = np.linspace(0.0, float(H - 1), samples)
    gv_vals = []
    v_keep = []
    for v in vv:
        _, g_v, A, kappa, valid = gsd_metrics_at(H_agl_m, M, u, v)
        if valid and np.isfinite(g_v):
            gv_vals.append(g_v)
            v_keep.append(v)
    return np.array(v_keep, float), np.array(gv_vals, float)


def compute_gu_profile(H_agl_m: float, M: np.ndarray, W: int, H: int,
                       samples: int = 400, v_frac: float = 0.92) -> Tuple[np.ndarray, np.ndarray]:
    """
    gu(u) along a fixed row v = v_frac*H (near the bottom by default).
    """
    v = v_frac * (H - 1)
    uu = np.linspace(0.0, float(W - 1), samples)
    gu_vals = []
    u_keep = []
    for u in uu:
        g_u, _, A, kappa, valid = gsd_metrics_at(H_agl_m, M, u, v)
        if valid and np.isfinite(g_u):
            gu_vals.append(g_u)
            u_keep.append(u)
    return np.array(u_keep, float), np.array(gu_vals, float)


def draw_vertical_ruler(img: np.ndarray, v_coords: np.ndarray, gv_vals: np.ndarray,
                        width_px: int = 80, margin: int = 6, color=(255,255,255)) -> None:
    """
    Draw a thin chart along the left: x in [0,width_px), y spans the image height.
    The curve shows gv(v) scaled into the width; labels show min/max in cm/px.
    """
    H, W = img.shape[:2]
    if len(v_coords) < 2:
        return
    # Background pane
    pane = (slice(0, H), slice(0, width_px))
    overlay = img[pane].copy()
    cv2.rectangle(overlay, (0, 0), (width_px-1, H-1), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.25, img[pane], 0.75, 0, img[pane])

    # Scale gv to [0, width_px - 1]
    gv_min, gv_max = float(np.min(gv_vals)), float(np.max(gv_vals))
    if gv_max <= gv_min + 1e-12:
        gv_max = gv_min + 1e-12
    x_scale = (gv_vals - gv_min) / (gv_max - gv_min)
    xs = (margin + (width_px - 2*margin) * x_scale).astype(int)
    ys = v_coords.astype(int)
    pts = np.column_stack([xs, ys]).reshape(-1,1,2)
    cv2.polylines(img, [pts], isClosed=False, color=(255,255,255), thickness=2, lineType=cv2.LINE_AA)

    # Tick labels
    cv2.putText(img, f"gv", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(img, f"{gv_max*100:.1f} cm/px", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{gv_min*100:.1f} cm/px", (8, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)


def draw_horizontal_ruler(img: np.ndarray, u_coords: np.ndarray, gu_vals: np.ndarray,
                          height_px: int = 80, margin: int = 6, color=(255,255,255)) -> None:
    """
    Draw a thin chart along the bottom: y in [H-height_px, H), x spans the image width.
    The curve shows gu(u) scaled into the height; labels show min/max in cm/px.
    """
    H, W = img.shape[:2]
    if len(u_coords) < 2:
        return
    y0 = H - height_px
    pane = (slice(y0, H), slice(0, W))
    overlay = img[pane].copy()
    cv2.rectangle(overlay, (0, 0), (W-1, height_px-1), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.25, img[pane], 0.75, 0, img[pane])

    # Scale gu to [0, height_px - 1] upward from bottom
    gu_min, gu_max = float(np.min(gu_vals)), float(np.max(gu_vals))
    if gu_max <= gu_min + 1e-12:
        gu_max = gu_min + 1e-12
    y_scale = (gu_vals - gu_min) / (gu_max - gu_min)
    ys = y0 + (height_px - margin - (height_px - 2*margin) * y_scale).astype(int)
    xs = u_coords.astype(int)
    pts = np.column_stack([xs, ys]).reshape(-1,1,2)
    cv2.polylines(img, [pts], isClosed=False, color=(255,255,255), thickness=2, lineType=cv2.LINE_AA)

    cv2.putText(img, f"gu", (8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(img, f"{gu_max*100:.1f} cm/px", (8, y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{gu_min*100:.1f} cm/px", (8, H - 10),        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)


# =========================
# Overlay drawing
# =========================

def _draw_predicted_horizon(img: np.ndarray, M: np.ndarray, color=(0, 0, 255), thickness=2):
    H, W = img.shape[:2]
    a, b, c = predicted_horizon_abc(M)
    pts = []
    if abs(a) > 1e-12:
        for v in (0.0, float(H - 1)):
            u = -(b * v + c) / a
            pts.append((u, v))
    if abs(b) > 1e-12:
        for u in (0.0, float(W - 1)):
            v = -(a * u + c) / b
            pts.append((u, v))
    pts = [(int(round(u)), int(round(v))) for (u, v) in pts
           if -W * 0.5 <= u <= W * 1.5 and -H * 0.5 <= v <= H * 1.5]
    if len(pts) >= 2:
        p1, p2 = pts[0], pts[-1]
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def _draw_line_abc(img: np.ndarray, abc: Tuple[float,float,float], color, thickness=2, dashed=False):
    H, W = img.shape[:2]
    a, b, c = abc
    pts = []
    if abs(a) > 1e-12:
        for v in (0.0, float(H - 1)):
            u = -(b * v + c) / a
            pts.append((u, v))
    if abs(b) > 1e-12:
        for u in (0.0, float(W - 1)):
            v = -(a * u + c) / b
            pts.append((u, v))
    pts = [(int(round(u)), int(round(v))) for (u, v) in pts
           if -W * 0.5 <= u <= W * 1.5 and -H * 0.5 <= v <= H * 1.5]
    if len(pts) < 2:
        return
    p1, p2 = pts[0], pts[-1]
    if dashed:
        N = 40
        for k in range(N):
            t0, t1 = k / N, (k + 0.5) / N
            q0 = (int(p1[0]*(1-t0)+p2[0]*t0), int(p1[1]*(1-t0)+p2[1]*t0))
            q1 = (int(p1[0]*(1-t1)+p2[0]*t1), int(p1[1]*(1-t1)+p2[1]*t1))
            cv2.line(img, q0, q1, color, thickness, cv2.LINE_AA)
    else:
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def _horizon_with_offset(abc: Tuple[float,float,float], dv_px: float) -> Tuple[float,float,float]:
    """
    Shift a*u + b*v + c = 0 vertically by +dv_px (down-positive).
    New line: a*u + b*v + (c - b*dv_px) = 0
    """
    a, b, c = abc
    return (a, b, c - b * dv_px)


def draw_overlay(img_bgr: np.ndarray, grid: GSDGrid,
                 show_predicted_horizon: bool = True,
                 tolerance_px: int = 0) -> np.ndarray:
    """
    Draw variable-height cells, dim sky, annotate with A/gv/gu,
    and (optionally) keep a tolerance band ABOVE the horizon where we borrow GSD
    from the nearest valid row below.
    """
    out = img_bgr.copy()
    H, W = out.shape[:2]
    NX = len(grid.u_edges) - 1
    NY = len(grid.v_edges) - 1

    xs = np.round(grid.u_edges).astype(int)
    ys = np.round(grid.v_edges).astype(int)

    # --- horizon line in ax+by+c=0 form, used for band check ---
    aH, bH, cH = predicted_horizon_abc(grid.M)

    def _in_tolerance_band(u: float, v: float,
                           a: float, b: float, c: float,
                           tol_px: int) -> bool:
        """
        Is the cell-center (u,v) within 'tol_px' pixels ABOVE the horizon?
        Horizon row at column u: v_h = -(a*u + c)/b
        'Above' means v <= v_h (remember v grows downward in image coords).
        """
        if tol_px <= 0 or abs(b) < 1e-12:
            return False
        v_h = -(a * u + c) / b
        return (v <= v_h) and ((v_h - v) <= tol_px)

    # --- draw cells ---
    for j in range(NY):
        for i in range(NX):
            x0, x1 = xs[i], xs[i + 1]
            y0, y1 = ys[j], ys[j + 1]
            if x1 <= x0 or y1 <= y0:
                continue

            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            u_c = float(grid.UU[j, i])
            v_c = float(grid.VV[j, i])
            is_sky = not np.isfinite(grid.A[j, i])

            if is_sky and _in_tolerance_band(u_c, v_c, aH, bH, cH, tolerance_px):
                # Borrow GSD from the nearest valid row BELOW (larger v) in this column
                proxy = None
                for jj in range(j + 1, NY):
                    if np.isfinite(grid.A[jj, i]):
                        proxy = (grid.A[jj, i], grid.gv[jj, i], grid.gu[jj, i])
                        break
                if proxy is not None:
                    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 200, 0), 1)  # green-ish border
                    A_p, gv_p, gu_p = proxy
                    txt = f"A≈{A_p:.4f} m^2/px  gv≈{100*gv_p:.1f} cm/px  gu≈{100*gu_p:.1f} cm/px"
                    cv2.putText(out, txt, (x0 + 4, min(cy + 6, H - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1, cv2.LINE_AA)
                else:
                    # No valid sea below -> dim as sky
                    tile  = out[y0:y1, x0:x1]
                    white = np.full_like(tile, 255)
                    shaded = cv2.addWeighted(white, 0.35, tile, 0.65, 0.0)
                    out[y0:y1, x0:x1] = shaded

            elif is_sky:
                # Normal sky outside band: dim
                tile  = out[y0:y1, x0:x1]
                white = np.full_like(tile, 255)
                shaded = cv2.addWeighted(white, 0.35, tile, 0.65, 0.0)
                out[y0:y1, x0:x1] = shaded

            else:
                # Valid sea cell: draw + annotate with actual GSD
                cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), 1)
                txt = f"A={grid.A[j,i]:.4f} m^2/px  gv={100*grid.gv[j,i]:.1f} cm/px  gu={100*grid.gu[j,i]:.1f} cm/px"
                cv2.putText(out, txt, (x0 + 4, min(cy + 6, H - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)

    return out

def draw_overlay_with_rulers(img_bgr: np.ndarray, grid: GSDGrid,
                             H_agl_m: float,
                             show_predicted_horizon: bool = True,
                             horizon_tolerance_px: int = 100) -> np.ndarray:
    """
    Wrapper to draw the grid (with tolerance band), add gv/gu rulers, and draw
    the red dashed predicted horizon plus the green tolerance line above it.
    """
    # 1) Draw cells, using tolerance band logic
    out = draw_overlay(img_bgr, grid,
                       show_predicted_horizon=show_predicted_horizon,
                       tolerance_px=horizon_tolerance_px)

    H, W = out.shape[:2]

    # 2) Rulers (use the real altitude)
    v_coords, gv_vals = compute_gv_profile(H_agl_m, grid.M, W, H, samples=300, u_frac=0.5)
    if len(v_coords) >= 2:
        draw_vertical_ruler(out, v_coords, gv_vals, width_px=80)
    u_coords, gu_vals = compute_gu_profile(H_agl_m, grid.M, W, H, samples=400, v_frac=0.92)
    if len(u_coords) >= 2:
        draw_horizontal_ruler(out, u_coords, gu_vals, height_px=80)

    # 3) Predicted horizon (red dashed) and green tolerance line above it
    if show_predicted_horizon and horizon_can_cross_fov(grid.M, W, H, eps=1e-6):
        a, b, c = predicted_horizon_abc(grid.M)
        # red dashed = predicted horizon (this already includes your --pitch-bias-deg)
        _draw_line_abc(out, (a, b, c), (0, 0, 255), thickness=2, dashed=True)
        # green solid = tolerance line ABOVE red (so dv_px is negative)
        aG, bG, cG = _horizon_with_offset((a, b, c), dv_px=-float(horizon_tolerance_px))
        _draw_line_abc(out, (aG, bG, cG), (0, 200, 0), thickness=2, dashed=False)

    return out


# =========================
# Batch driver
# =========================

def load_metadata(meta_path: Path) -> Dict[str, Dict]:
    """Load the full metadata map from JSON."""
    data = json.loads(meta_path.read_text())
    return data.get("images", {})


def load_existing_files(paths: Optional[List[Path]]) -> Set[str]:
    files: Set[str] = set()
    if not paths:
        return files

    for path in paths:
        if not path.exists():
            print(f"[WARN] Existing measurements file not found: {path}")
            continue
        try:
            df = pd.read_csv(path)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Failed to read {path}: {exc}")
            continue
        if "file" not in df.columns:
            print(f"[WARN] Measurements file missing 'file' column: {path}")
            continue
        if "status" in df.columns:
            mask = df["status"].fillna("").str.lower() == "annotated"
        else:
            mask = pd.Series(True, index=df.index)
        files.update(df.loc[mask, "file"].dropna().astype(str))
    return files


def load_file_list(path: Path) -> List[str]:
    df = pd.read_csv(path)
    if "file" not in df.columns:
        raise ValueError("List file must contain a 'file' column")
    return df["file"].dropna().astype(str).tolist()

def horizon_y_at_center(M: np.ndarray, width: int) -> Optional[float]:
    a, b, c = predicted_horizon_abc(M)
    if abs(b) < 1e-8:
        return None
    u = width / 2.0
    return float(-(a * u + c) / b)


def line_from_points(p1: Tuple[int, int], p2: Tuple[int, int]) -> Tuple[float, float, float]:
    x1, y1 = p1
    x2, y2 = p2
    a = float(y2 - y1)
    b = float(x1 - x2)
    c = float(x2 * y1 - x1 * y2)
    return a, b, c


def estimate_pitch_delta(pitch_raw: float,
                         base_bias: float,
                         altitude_m: float,
                         K: np.ndarray,
                         width: int,
                         height: int,
                         target_center: float,
                         nx: int,
                         ny: int) -> Optional[float]:
    grid_base = compute_gsd_grid(width, height, altitude_m, pitch_raw, K,
                                 NX=nx, NY=ny, pitch_bias_deg=base_bias)
    y0 = horizon_y_at_center(grid_base.M, width)
    if y0 is None:
        return None

    grid_eps = compute_gsd_grid(width, height, altitude_m, pitch_raw, K,
                                NX=nx, NY=ny, pitch_bias_deg=base_bias + 0.5)
    y1 = horizon_y_at_center(grid_eps.M, width)
    if y1 is None:
        return None

    slope = (y1 - y0) / 0.5
    if abs(slope) < 1e-9:
        return None
    delta = (target_center - y0) / slope
    return float(delta)


@dataclass
class SampleEntry:
    name: str
    record: Dict
    image_path: Path
    overlay_path: Path
    width: int
    height: int
    altitude: float
    pitch_raw: float
    intrinsic: np.ndarray
    horizon_coeffs: Tuple[float, float, float]
    predicted_center: Optional[float]
    horizon_possible: bool
    sea_fraction: float
    base_bias: float
    nx: int
    ny: int
    pad_top: int
    pad_bottom: int


def annotate_samples(samples: List[SampleEntry], out_root: Path) -> List[Dict[str, object]]:
    window = "Horizon Annotator"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    instructions = (
        "Left click: set horizon (2 points)  |  Right click: undo  |  s: save  |  n: skip  |  f: flag  |  q: quit"
    )
    results: List[Dict[str, object]] = []

    for idx, sample in enumerate(samples, start=1):
        if not sample.horizon_possible:
            results.append({
                "file": sample.name,
                "status": "no_horizon",
                "message": "Predicted horizon outside field of view"
            })
            continue

        overlay = cv2.imread(str(sample.overlay_path))
        if overlay is None:
            results.append({
                "file": sample.name,
                "status": "missing_overlay"
            })
            continue

        pad_top = max(0, sample.pad_top)
        pad_bottom = max(0, sample.pad_bottom)
        overlay_display = cv2.copyMakeBorder(
            overlay,
            pad_top,
            pad_bottom,
            0,
            0,
            borderType=cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        ) if (pad_top or pad_bottom) else overlay.copy()

        display_height, display_width = overlay_display.shape[:2]
        padded_horizon_coeffs = _horizon_with_offset(sample.horizon_coeffs, pad_top) if (pad_top or pad_bottom) else sample.horizon_coeffs

        points: List[Tuple[int, int]] = []

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
                points.append((int(x), int(y)))
            elif event == cv2.EVENT_RBUTTONDOWN and points:
                points.pop()

        cv2.setMouseCallback(window, on_mouse)

        accepted = False
        aborted = False
        skipped = False
        flagged = False
        actual_center = None
        actual_line = None

        while True:
            display = overlay_display.copy()
            _draw_line_abc(display, padded_horizon_coeffs, (0, 0, 255), thickness=2, dashed=True)
            for point in points:
                cv2.circle(display, point, 6, (0, 255, 255), -1)
            if len(points) == 2:
                _draw_line_abc(display, line_from_points(points[0], points[1]), (0, 255, 0), thickness=2, dashed=False)

            header = f"[{idx}/{len(samples)}] {sample.name}"
            cv2.putText(display, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(display, instructions, (12, max(60, display.shape[0] - 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                aborted = True
                break

            cv2.imshow(window, display)
            key = cv2.waitKey(50) & 0xFF

            if key == ord('s') and len(points) == 2:
                a_pad, b_pad, c_pad = line_from_points(points[0], points[1])
                if abs(b_pad) >= 1e-8:
                    a_orig, b_orig, c_orig = _horizon_with_offset((a_pad, b_pad, c_pad), -pad_top) if (pad_top or pad_bottom) else (a_pad, b_pad, c_pad)
                    actual_center = float(-(a_orig * (sample.width / 2.0) + c_orig) / b_orig)
                    actual_line = (a_orig, b_orig, c_orig)
                    accepted = True
                else:
                    actual_center = None
                    accepted = False
                break
            elif key == ord('n'):
                skipped = True
                break
            elif key == ord('r'):
                points.clear()
            elif key == ord('f'):
                flagged = True
                break
            elif key == ord('q'):
                aborted = True
                break

        cv2.setMouseCallback(window, lambda *args: None)

        if aborted:
            print("Annotation aborted by user.")
            break

        status = (
            "flagged" if flagged else
            ("annotated" if accepted else ("skipped" if skipped else "unannotated"))
        )

        result = {
            "file": sample.name,
            "status": status,
            "flagged": flagged,
            "overlay_path": str(sample.overlay_path),
            "image_path": str(sample.image_path),
            "altitude_m": sample.altitude,
            "pitch_raw_deg": sample.pitch_raw,
            "base_pitch_bias_deg": sample.base_bias,
            "predicted_center_px": sample.predicted_center,
            "sea_fraction": sample.sea_fraction,
            "metadata_json": json.dumps(sample.record, ensure_ascii=False),
            "pad_top_px": pad_top,
            "pad_bottom_px": pad_bottom,
        }

        if accepted and actual_center is not None and sample.predicted_center is not None:
            delta_px = actual_center - sample.predicted_center
            pitch_delta = estimate_pitch_delta(sample.pitch_raw, sample.base_bias,
                                               sample.altitude, sample.intrinsic,
                                               sample.width, sample.height,
                                               actual_center, sample.nx, sample.ny)
            result.update({
                "actual_center_px": actual_center,
                "delta_center_px": delta_px,
                "pitch_delta_deg": pitch_delta,
                "estimated_bias_deg": (sample.base_bias + pitch_delta) if pitch_delta is not None else None,
                "click_point_1": points[0],
                "click_point_2": points[1],
            })
        else:
            result.update({
                "actual_center_px": None,
                "delta_center_px": None,
                "pitch_delta_deg": None,
                "estimated_bias_deg": None,
                "click_point_1": points[0] if points else None,
                "click_point_2": points[1] if len(points) > 1 else None,
            })

        results.append(result)

    cv2.destroyWindow(window)
    return results


def write_measurements(out_root: Path,
                       diagnostics_rows: List[Dict[str, object]],
                       annotations: List[Dict[str, object]]) -> None:
    if diagnostics_rows:
        diag_path = out_root / "diagnostics.csv"
        fieldnames_diag = list(diagnostics_rows[0].keys())
        with diag_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames_diag)
            writer.writeheader()
            writer.writerows(diagnostics_rows)

    if annotations:
        ann_path = out_root / "horizon_measurements.csv"
        fieldnames = sorted({k for row in annotations for k in row.keys()})
        with ann_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(annotations)


def summarize_annotations(out_root: Path, annotations: List[Dict[str, object]]) -> None:
    annotated = [row for row in annotations
                 if row.get("status") == "annotated"
                 and row.get("delta_center_px") is not None
                 and row.get("pitch_raw_deg") is not None]

    flagged_count = sum(1 for row in annotations if row.get("flagged"))

    if not annotated:
        print("No annotated samples with measured horizons; skip summary.")
        return

    delta = np.array([float(row["delta_center_px"]) for row in annotated], dtype=float)
    pitch = np.array([float(row["pitch_raw_deg"]) for row in annotated], dtype=float)
    pitch_delta = np.array([
        float(row["pitch_delta_deg"]) for row in annotated
        if row.get("pitch_delta_deg") is not None
    ], dtype=float)

    mean_delta = float(delta.mean())
    median_delta = float(np.median(delta))
    std_delta = float(delta.std(ddof=1)) if delta.size > 1 else 0.0
    mean_abs_delta = float(np.mean(np.abs(delta)))

    pitch_bias_mean = float(pitch_delta.mean()) if pitch_delta.size else None
    pitch_bias_median = float(np.median(pitch_delta)) if pitch_delta.size else None

    slope = intercept = r_value = r_squared = None
    if pitch.size > 1 and np.var(pitch, ddof=1) > 1e-9 and delta.size > 1:
        cov = float(np.cov(pitch, delta, ddof=1)[0, 1])
        var_pitch = float(np.var(pitch, ddof=1))
        slope = cov / var_pitch
        intercept = mean_delta - slope * float(pitch.mean())
        std_pitch = float(np.std(pitch, ddof=1))
        if std_delta > 1e-9 and std_pitch > 1e-9:
            r_value = cov / (std_pitch * std_delta)
            r_squared = r_value ** 2

    summary = {
        "total_reviewed": len(annotations),
        "annotated_count": len(annotated),
        "flagged_count": flagged_count,
        "mean_delta_px": mean_delta,
        "median_delta_px": median_delta,
        "std_delta_px": std_delta,
        "mean_abs_delta_px": mean_abs_delta,
        "mean_pitch_delta_deg": pitch_bias_mean,
        "median_pitch_delta_deg": pitch_bias_median,
        "linear_regression": {
            "slope_px_per_deg": slope,
            "intercept_px": intercept,
            "r_value": r_value,
            "r_squared": r_squared,
        },
    }

    summary_path = out_root / "analysis_summary.json"
    with summary_path.open("w") as fh:
        json.dump(summary, fh, indent=2)

    print("\nAnalysis summary:")
    print(f"  Annotated samples          : {len(annotated)}")
    print(f"  Flagged samples            : {flagged_count}")
    print(f"  Mean delta (px)           : {mean_delta:.2f}")
    print(f"  Median delta (px)         : {median_delta:.2f}")
    print(f"  Std dev delta (px)        : {std_delta:.2f}")
    print(f"  Mean |delta| (px)         : {mean_abs_delta:.2f}")
    if pitch_bias_mean is not None:
        print(f"  Mean pitch correction (°) : {pitch_bias_mean:.3f}")
    if pitch_bias_median is not None:
        print(f"  Median pitch correction (°): {pitch_bias_median:.3f}")
    if slope is not None and intercept is not None:
        print(f"  Linear fit: delta ≈ {intercept:.2f} + {slope:.2f} * pitch (R²={r_squared:.3f})")
    print(f"  Summary written to        : {summary_path}")


def main():
    ASSUMED_STD_DEG = 1.92  # from pilot study
    TOLERANCE_DEG = 0.2
    Z_SCORE = 1.96  # 95% confidence

    p = argparse.ArgumentParser(description="Generate GSD overlays and interactively annotate the horizon.")
    p.add_argument("--metadata", default="data/metadata_full_clean.json")
    p.add_argument("--images",   default="data/images")
    p.add_argument("--out-dir",  default="outputs/gsd_overlays_mavic_sample")
    p.add_argument("--sample-size", type=int, default=None,
                   help="Number of frames to annotate. If omitted, a 0.2° tolerance sample size is computed for the filtered population.")
    p.add_argument("--n", type=int, default=None,
                   help="Deprecated alias for --sample-size.")
    p.add_argument("--splits", default="train,val",
                   help="Comma-separated dataset splits to include (e.g., train,val). Test split is excluded by default.")
    p.add_argument("--existing-measurements", type=Path, nargs="*",
                   help="Optional horizon_measurements.csv files whose frames should be excluded (already reviewed).")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    p.add_argument("--nx", type=int, default=5,  help="Grid columns.")
    p.add_argument("--ny", type=int, default=20, help="Grid rows (variable height).")
    p.add_argument("--f-mm",        type=float, default=10.26)
    p.add_argument("--sensor-w-mm", type=float, default=13.2)
    p.add_argument("--sensor-h-mm", type=float, default=8.8)
    p.add_argument("--pitch-bias-deg", type=float, default=0.0,
                   help="Small additive bias to DJI pitch (degrees). Positive moves the predicted horizon down; negative moves it up.")
    p.add_argument("--horizon-tolerance-px", type=int, default=100,
                   help="Tolerance band ABOVE the predicted horizon (green line), in pixels.")
    p.add_argument("--camera-model", default="Hasselblad L1D-20c",
                   help="Only process frames matching this camera model (exact match). Empty string disables filter.")
    p.add_argument("--drone-model", default="mavic",
                   help="Only process frames matching this drone model (exact match). Empty string disables filter.")
    p.add_argument("--pad-fraction", type=float, default=0.35,
                   help="Fraction of image height to pad above and below during annotation (default 0.35). Use 0 to disable padding.")
    p.add_argument("--file-list", type=Path,
                   help="Optional CSV with a 'file' column; annotate only these frames.")

    args = p.parse_args()

    requested_splits = {s.strip() for s in args.splits.split(',') if s.strip()}
    if not requested_splits:
        requested_splits = {"train", "val"}

    sample_size = args.sample_size if args.sample_size is not None else args.n

    meta = load_metadata(Path(args.metadata))
    img_root = Path(args.images)

    existing_files_all = load_existing_files(args.existing_measurements)
    existing_relevant: Set[str] = {
        key for key in existing_files_all
        if isinstance(meta.get(key), dict) and meta[key].get("split") in requested_splits
    }
    existing_count = len(existing_relevant)

    specific_files: Optional[List[str]] = None
    if args.file_list:
        specific_files = load_file_list(args.file_list)

    candidates: List[Tuple[str, Dict]] = []
    if specific_files is not None:
        for name in specific_files:
            rec = meta.get(name)
            if not isinstance(rec, dict):
                continue
            if rec.get("split") not in requested_splits:
                continue
            if args.camera_model and rec.get("camera_model") != args.camera_model:
                continue
            if args.drone_model and rec.get("drone_model") != args.drone_model:
                continue
            if name in existing_relevant:
                continue
            candidates.append((name, rec))
    else:
        for name, rec in meta.items():
            if not isinstance(rec, dict):
                continue
            split = rec.get("split")
            if split not in requested_splits:
                continue
            if args.camera_model and rec.get("camera_model") != args.camera_model:
                continue
            if args.drone_model and rec.get("drone_model") != args.drone_model:
                continue
            if name in existing_relevant:
                continue
            candidates.append((name, rec))

    total_candidates = len(candidates)
    if total_candidates == 0:
        print("No candidates found with requested filters (after excluding existing frames).")
        return

    auto_sample = sample_size is None or sample_size <= 0
    if auto_sample and specific_files is None:
        num = (Z_SCORE * ASSUMED_STD_DEG / TOLERANCE_DEG) ** 2
        sample_size = math.ceil(num / (1 + (num - 1) / total_candidates))
    elif sample_size is None:
        sample_size = total_candidates

    if existing_count >= sample_size and specific_files is None:
        print(f"Existing measurements already meet target sample size ({existing_count} ≥ {sample_size}). Nothing to do.")
        return

    remaining_needed = sample_size - existing_count if specific_files is None else total_candidates

    if specific_files is None:
        rng = np.random.default_rng(args.seed)
        rng.shuffle(candidates)

    target_n = total_candidates if specific_files is not None else min(remaining_needed, total_candidates)

    out_root = Path(args.out_dir)
    if out_root.exists() and any(out_root.iterdir()):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_root = out_root / f"run_{timestamp}"
        print(f"Output directory exists; writing annotated run to {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Candidate frames available (splits {sorted(requested_splits)}): {total_candidates}")
    print(f"Existing reviewed frames: {existing_count}")
    if specific_files is not None:
        print(f"Will annotate the provided list (max {total_candidates} frames)")
    else:
        print(f"Target additional samples: {target_n} (goal total {sample_size})")
    if auto_sample and specific_files is None:
        print(f"  (computed for ±{TOLERANCE_DEG}° tolerance using σ≈{ASSUMED_STD_DEG}°)")

    diagnostics: List[Dict[str, object]] = []
    samples: List[SampleEntry] = []
    attempted = 0
    eligible = 0

    for name, rec in candidates:
        if len(samples) >= target_n:
            break

        img_path = img_root / name
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]

        alt = rec.get("altitude_m") or rec.get("altitude")
        pitch_raw = rec.get("gimbal_pitch_deg") or rec.get("gimbal_pitch")
        if alt is None or float(alt) <= 0.0 or pitch_raw is None:
            continue
        alt = float(alt)
        pitch_raw = float(pitch_raw)

        K = K_from_mm(args.f_mm, args.sensor_w_mm, args.sensor_h_mm, W, H)
        grid = compute_gsd_grid(W, H, alt, pitch_raw, K,
                                 NX=args.nx, NY=args.ny, pitch_bias_deg=args.pitch_bias_deg)

        sea_fraction = float(np.isfinite(grid.A).sum()) / float(args.nx * args.ny)
        a, b, c = predicted_horizon_abc(grid.M)
        horizon_possible = horizon_can_cross_fov(grid.M, W, H, eps=1e-6)
        y_center = horizon_y_at_center(grid.M, W)

        diagnostics.append({
            "file": name,
            "altitude_m": alt,
            "pitch_raw_deg": pitch_raw,
            "sea_fraction": sea_fraction,
            "horizon_possible": int(horizon_possible),
            "predicted_center_px": y_center,
        })

        attempted += 1
        if not horizon_possible:
            continue

        eligible += 1
        overlay = draw_overlay_with_rulers(img, grid, H_agl_m=alt,
                                           show_predicted_horizon=True,
                                           horizon_tolerance_px=args.horizon_tolerance_px)
        in_ext = Path(name).suffix.lower() or ".jpg"
        out_path = out_root / f"{Path(name).stem}_overlay{in_ext}"
        if in_ext in (".jpg", ".jpeg"):
            cv2.imwrite(str(out_path), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        else:
            cv2.imwrite(str(out_path), overlay)

        pad_top = max(0, int(round(args.pad_fraction * H)))
        pad_bottom = pad_top

        samples.append(SampleEntry(
            name=name,
            record=rec,
            image_path=img_path,
            overlay_path=out_path,
            width=W,
            height=H,
            altitude=alt,
            pitch_raw=pitch_raw,
            intrinsic=K,
            horizon_coeffs=(a, b, c),
            predicted_center=y_center,
            horizon_possible=True,
            sea_fraction=sea_fraction,
            base_bias=args.pitch_bias_deg,
            nx=args.nx,
            ny=args.ny,
            pad_top=pad_top,
            pad_bottom=pad_bottom,
        ))

    print(f"Checked {attempted} frames; eligible horizons: {eligible}")
    if len(samples) < target_n:
        print(f"Warning: only {len(samples)} eligible frames with predicted horizons (requested {target_n}).")

    print(f"Generated {len(samples)} overlays in {out_root}")

    annotations = annotate_samples(samples, out_root)
    write_measurements(out_root, diagnostics, annotations)
    summarize_annotations(out_root, annotations)

    print("\nAnnotation outputs:")
    print(f"  - {out_root / 'diagnostics.csv'}")
    print(f"  - {out_root / 'horizon_measurements.csv'}")
    print(f"  - {out_root / 'analysis_summary.json'}")


if __name__ == "__main__":
    main()
