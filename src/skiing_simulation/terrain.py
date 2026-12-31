"""Model stoku 2.5D: geometria, profil wysokościowy, nawierzchnia (degradacja) oraz mgła.

Siatka regularna komórek 1 m × 1 m:
  y = 0             – strefa startu (szczyt stoku),
  y = length − 1    – linia mety (podnóże stoku),
  x = 0..width − 1  – oś poprzeczna (x rośnie w prawo, patrząc w dół stoku).

Warstwy (tablice [length, width]):
  heights   h(x, y) – wysokość bezwzględna [m n.p.m.],
  border_p_c        – dostępność wynikająca z granic trasy (0 poza trasą, d/r w buforze, 1 wewnątrz),
  p_c               – dostępność łączna z przeszkodami stałymi (0 w przeszkodzie, d/r w jej buforze),
  snow      S(x, y) – pokrywa śnieżna (1.0 = świeży sztruks, <1 przetarta, >1 odsyp śniegu / mulda),
  ice       I(x, y) – stopień oblodzenia [0..1] wyłaniający się w miejscu wytartego śniegu,
  moguls    B(x, y) – chropowatość muld [0..1]: B = clip((S − 1) / (S_pełna − 1), 0, 1),
  traffic           – skumulowane obciążenie ruchem narciarzy,
  fog       F(x, y) – lokalna gęstość mgły [0..1].
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

from skiing_simulation.config import DegradationConfig, FogConfig, SlopeConfig


def visibility_for_density(fog: float, cfg: FogConfig) -> float:
    """Zasięg widoczności R [m] dla zadanej gęstości mgły F (math.inf przy F = 0)."""
    if fog <= 0.0:
        return math.inf
    return float(cfg.r_min + (cfg.r_clear - cfg.r_min) * (1.0 - min(1.0, fog)) ** cfg.exponent)


class Slope:
    """Dwuipółwymiarowa siatka stoku narciarskiego z dynamiczną degradacją pokrywy śnieżnej."""

    def __init__(
        self,
        cfg: SlopeConfig,
        fog_cfg: Optional[FogConfig] = None,
        deg_cfg: Optional[DegradationConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.cfg = cfg
        self.fog_cfg = fog_cfg or FogConfig()
        self.deg = deg_cfg or DegradationConfig()
        self.length = int(cfg.length)
        self.width = int(cfg.width)
        self.r = int(cfg.buffer_r)
        self.base_altitude = float(cfg.base_altitude)

        noise_rng = np.random.default_rng(None if seed is None else int(seed) + 7919)
        self._build_borders(noise_rng)
        self._build_profile()
        self._build_masks()

        L, W = self.length, self.width
        self.snow = np.ones((L, W), dtype=float)
        self.ice = np.zeros((L, W), dtype=float)
        self.traffic = np.zeros((L, W), dtype=float)
        self.fog = np.zeros((L, W), dtype=float)

        self.obstacles: List[Dict[str, Any]] = []
        self.ice_patches: List[Dict[str, float]] = []
        self.mogul_fields: List[Dict[str, float]] = []
        for o in cfg.obstacles:
            self.add_obstacle(o["x"], o["y"], o.get("r", 1.8), o.get("label", "Przeszkoda"))
        for p in cfg.ice_patches:
            self.add_ice_patch(p["x"], p["y"], p["rx"], p["ry"], p.get("intensity", 0.85))
        for m in cfg.mogul_fields:
            self.add_mogul_field(m["x"], m["y"], m["rx"], m["ry"], m.get("intensity", 0.75))

        self.initial_snow = self.snow.copy()
        self.initial_ice = self.ice.copy()
        self.total_scraped = 0.0
        self.total_deposited = 0.0
        self._pending_scrape = np.zeros((L, W), dtype=float)
        self._pending_deposit = np.zeros((L, W), dtype=float)
        self._pending_ice_w = np.zeros((L, W), dtype=float)
        self._has_pending = False
        self.setup_fog(self.fog_cfg)

    # ------------------------------------------------------------------
    # Geometria trasy i profil wysokościowy
    # ------------------------------------------------------------------
    def _interp(self, pts: np.ndarray, col: int, smooth: bool) -> np.ndarray:
        yf = np.arange(self.length) / max(1, self.length - 1)
        xs = np.clip(pts[:, 0], 0.0, 1.0)
        vals = pts[:, col]
        uniq: Dict[float, float] = {}
        for x, v in zip(xs, vals):
            uniq[float(x)] = float(v)
        xs = np.array(sorted(uniq))
        vals = np.array([uniq[x] for x in xs])
        if len(xs) == 1:
            return np.full(self.length, vals[0])
        yq = np.clip(yf, xs[0], xs[-1])
        if smooth and len(xs) >= 3:
            return PchipInterpolator(xs, vals)(yq)
        return np.interp(yq, xs, vals)

    def _build_borders(self, rng: np.random.Generator) -> None:
        pts = np.array([list(p) + [0.0] * (3 - len(p)) for p in self.cfg.border_points], dtype=float)
        half_w = 0.5 * np.maximum(4.0, pts[:, 1])
        centers = self.width / 2.0 + pts[:, 2]

        if self.cfg.left_border_points:
            l_pts = np.array(self.cfg.left_border_points, dtype=float)
        else:
            l_pts = np.column_stack([pts[:, 0], centers - half_w])

        if self.cfg.right_border_points:
            r_pts = np.array(self.cfg.right_border_points, dtype=float)
        else:
            r_pts = np.column_stack([pts[:, 0], centers + half_w])

        raw_left = self._interp(l_pts, 1, self.cfg.border_smooth)
        raw_right = self._interp(r_pts, 1, self.cfg.border_smooth)

        y = np.arange(self.length, dtype=float)
        amp = float(self.cfg.edge_noise_amp)
        if amp > 0.0:
            lam = float(self.cfg.edge_noise_wavelength)
            ph = rng.uniform(0.0, 2.0 * np.pi, size=4)
            noise_l = amp * (0.65 * np.sin(2 * np.pi * y / lam + ph[0]) + 0.35 * np.sin(2 * np.pi * y / (0.43 * lam) + ph[1]))
            noise_r = amp * (0.65 * np.sin(2 * np.pi * y / lam + ph[2]) + 0.35 * np.sin(2 * np.pi * y / (0.43 * lam) + ph[3]))
        else:
            noise_l = noise_r = np.zeros(self.length)

        self.left_f = np.clip(raw_left + noise_l, 0.5, self.width - 4.5)
        self.right_f = np.clip(raw_right + noise_r, self.left_f + 4.0, self.width - 0.5)
        self.left = np.clip(np.round(self.left_f), 0, self.width - 3).astype(int)
        self.right = np.clip(np.round(self.right_f), self.left + 2, self.width - 1).astype(int)
        self.trail_width = (self.right_f - self.left_f).astype(float)

    def _build_profile(self) -> None:
        pts = np.array(self.cfg.inclination_points, dtype=float)
        self.angle_deg = np.clip(self._interp(pts, 1, smooth=False), 0.0, 60.0)
        self.tan_slope = np.tan(np.radians(self.angle_deg))
        drop = np.concatenate([[0.0], np.cumsum(self.tan_slope[:-1])])
        self.row_altitude = self.base_altitude - drop
        self.heights = np.repeat(self.row_altitude[:, None], self.width, axis=1)

    def _build_masks(self) -> None:
        X = np.arange(self.width, dtype=float)[None, :]
        Lb = self.left_f[:, None]
        Rb = self.right_f[:, None]
        inside = (X >= Lb) & (X <= Rb)
        dist = np.minimum(X - Lb, Rb - X)
        self.border_p_c = np.where(inside, np.clip(dist / float(self.r), 0.0, 1.0), 0.0)
        self.p_c = self.border_p_c.copy()
        self.trail_mask = inside
        self._trail_cells = max(1, int(self.trail_mask.sum()))

    def get_borders_at(self, y: float) -> Tuple[int, int]:
        yy = int(np.clip(round(y), 0, self.length - 1))
        return int(self.left[yy]), int(self.right[yy])

    def get_borders_float(self, y: float) -> Tuple[float, float]:
        yy = int(np.clip(round(y), 0, self.length - 1))
        return float(self.left_f[yy]), float(self.right_f[yy])

    def is_inside_borders(self, x: float, y: float) -> bool:
        """Sprawdza wyłącznie czy punkt (x, y) leży wewnątrz bocznych granic trasy (bez przeszkód punktowych)."""
        if not (0.0 <= x <= self.width - 1.0 and 0.0 <= y <= self.length - 1.0):
            return False
        yi = int(np.clip(round(y), 0, self.length - 1))
        return bool(self.left_f[yi] + 0.35 <= x <= self.right_f[yi] - 0.35)

    def is_on_trail(self, x: float, y: float) -> bool:
        if not self.is_inside_borders(x, y):
            return False
        yi = int(np.clip(round(y), 0, self.length - 1))
        xi = int(np.clip(round(x), 0, self.width - 1))
        for obs in self.obstacles:
            if math.hypot(x - obs["cx"], y - obs["cy"]) <= obs["radius"] + 0.25:
                return False
        return bool(self.p_c[yi, xi] > 0.0)

    # ------------------------------------------------------------------
    # Elementy statyczne
    # ------------------------------------------------------------------
    def _bbox(self, cx: float, cy: float, rx: float, ry: float) -> Tuple[slice, slice, np.ndarray, np.ndarray]:
        y0 = max(0, int(math.floor(cy - ry - 1)))
        y1 = min(self.length, int(math.ceil(cy + ry + 2)))
        x0 = max(0, int(math.floor(cx - rx - 1)))
        x1 = min(self.width, int(math.ceil(cx + rx + 2)))
        Y, X = np.mgrid[y0:y1, x0:x1]
        return slice(y0, y1), slice(x0, x1), X.astype(float), Y.astype(float)

    def add_obstacle(self, center_x: float, center_y: float, radius: float = 1.8, label: str = "Przeszkoda") -> None:
        self.obstacles.append({"cx": float(center_x), "cy": float(center_y), "radius": float(radius), "label": str(label)})
        total = radius + self.r
        sy, sx, X, Y = self._bbox(center_x, center_y, total, total)
        if X.size == 0:
            return
        d = np.hypot(X - center_x, Y - center_y)
        sub = self.p_c[sy, sx]
        buf = np.clip((d - radius) / float(self.r), 0.0, 1.0)
        self.p_c[sy, sx] = np.where(d <= radius, 0.0, np.minimum(sub, buf))

    def add_ice_patch(self, center_x: float, center_y: float, radius_x: float, radius_y: float, max_intensity: float = 0.85) -> None:
        self.ice_patches.append({"cx": center_x, "cy": center_y, "rx": radius_x, "ry": radius_y, "intensity": max_intensity})
        sy, sx, X, Y = self._bbox(center_x, center_y, radius_x, radius_y)
        if X.size == 0:
            return
        dsq = ((X - center_x) / max(0.1, radius_x)) ** 2 + ((Y - center_y) / max(0.1, radius_y)) ** 2
        val = np.where(dsq <= 1.0, max_intensity * (1.0 - dsq), 0.0) * self.trail_mask[sy, sx]
        self.ice[sy, sx] = np.maximum(self.ice[sy, sx], val)

    def add_mogul_field(self, center_x: float, center_y: float, radius_x: float, radius_y: float, max_roughness: float = 0.75) -> None:
        self.mogul_fields.append({"cx": center_x, "cy": center_y, "rx": radius_x, "ry": radius_y, "roughness": max_roughness})
        sy, sx, X, Y = self._bbox(center_x, center_y, radius_x, radius_y)
        if X.size == 0:
            return
        dsq = ((X - center_x) / max(0.1, radius_x)) ** 2 + ((Y - center_y) / max(0.1, radius_y)) ** 2
        rough = np.where(dsq <= 1.0, max_roughness * (1.0 - dsq), 0.0) * self.trail_mask[sy, sx]
        m_thr = self.deg.mogul_threshold
        target = np.where(rough > 0.0, m_thr + rough * max(0.05, self.deg.pile_full - m_thr), 1.0)
        self.snow[sy, sx] = np.maximum(self.snow[sy, sx], target)

    # ------------------------------------------------------------------
    # Odczyty parametrów terenu
    # ------------------------------------------------------------------
    def _clamp(self, x: float, y: float) -> Tuple[int, int]:
        return int(min(max(round(x), 0), self.width - 1)), int(min(max(round(y), 0), self.length - 1))

    def roughness_of(self, snow: np.ndarray | float) -> np.ndarray | float:
        m_thr = self.deg.mogul_threshold
        return np.clip((snow - m_thr) / max(0.05, self.deg.pile_full - m_thr), 0.0, 1.0)

    @property
    def moguls_map(self) -> np.ndarray:
        return self.roughness_of(self.snow)  # type: ignore[return-value]

    @property
    def ice_map(self) -> np.ndarray:
        return self.ice

    @property
    def fog_map(self) -> np.ndarray:
        return self.fog

    @property
    def fog_density(self) -> float:
        return float(self.fog_cfg.density)

    @property
    def fog_mode(self) -> str:
        return self.fog_cfg.mode

    def get_altitude(self, x: float, y: float) -> float:
        _, yy = self._clamp(x, y)
        return float(self.row_altitude[yy])

    def get_slope_inclination(self, x: float, y: float) -> float:
        _, yy = self._clamp(x, y)
        return float(self.tan_slope[yy])

    def get_slope_angle(self, y: float) -> float:
        _, yy = self._clamp(0, y)
        return float(self.angle_deg[yy])

    def get_ice_intensity(self, x: float, y: float) -> float:
        xx, yy = self._clamp(x, y)
        return float(self.ice[yy, xx])

    def get_mogul_roughness(self, x: float, y: float) -> float:
        xx, yy = self._clamp(x, y)
        return float(self.roughness_of(float(self.snow[yy, xx])))

    def get_fog_density(self, x: float, y: float) -> float:
        xx, yy = self._clamp(x, y)
        return float(self.fog[yy, xx])

    def get_visibility_range(self, x: float, y: float) -> float:
        return visibility_for_density(self.get_fog_density(x, y), self.fog_cfg)

    @property
    def min_visibility(self) -> float:
        return visibility_for_density(float(self.fog.max()), self.fog_cfg)

    # ------------------------------------------------------------------
    # Mgła
    # ------------------------------------------------------------------
    def setup_fog(self, cfg: Optional[FogConfig] = None) -> None:
        if cfg is not None:
            self.fog_cfg = cfg
        cfg = self.fog_cfg
        d = float(np.clip(cfg.density, 0.0, 1.0))
        yf = np.arange(self.length) / max(1, self.length - 1)
        tr = max(1e-6, float(cfg.transition))
        if d <= 0.0:
            prof = np.zeros(self.length)
        elif cfg.mode == "global":
            prof = np.ones(self.length)
        elif cfg.mode == "top":
            prof = np.clip((cfg.zone_end + tr / 2 - yf) / tr, 0.0, 1.0)
        elif cfg.mode == "bottom":
            prof = np.clip((yf - (cfg.zone_start - tr / 2)) / tr, 0.0, 1.0)
        elif cfg.mode == "zone":
            up = np.clip((yf - (cfg.zone_start - tr / 2)) / tr, 0.0, 1.0)
            down = np.clip((cfg.zone_end + tr / 2 - yf) / tr, 0.0, 1.0)
            prof = np.minimum(up, down)
        else:
            raise ValueError(f"Nieznany tryb mgły: {cfg.mode}")
        self.fog = np.repeat((d * prof)[:, None], self.width, axis=1)

    # ------------------------------------------------------------------
    # Maska środowiskowa (dla ciągłej siatki kandydatów GX, GY)
    # ------------------------------------------------------------------
    def evaluate_env_mask(
        self,
        agent_x: float,
        agent_y: float,
        GX: np.ndarray,
        GY: np.ndarray,
        ice_aversion: float = 0.6,
        mogul_aversion: float = 0.5,
        visibility_range: Optional[float] = None,
        fog_density: float = 0.0,
        contrast_loss: float = 0.9,
    ) -> np.ndarray:
        """Oblicza maskę środowiskową M_teren na macierzy współrzędnych kandydatów (GX, GY)."""
        in_bounds = (GX >= 0.0) & (GX <= self.width - 1.0) & (GY >= 0.0) & (GY <= self.length - 1.0)
        yi = np.clip(np.rint(GY).astype(int), 0, self.length - 1)
        xi = np.clip(np.rint(GX).astype(int), 0, self.width - 1)

        # Ciągła odległość od gładkich granic trasy
        lb = self.left_f[yi]
        rb = self.right_f[yi]
        dist_border = np.minimum(GX - lb, rb - GX)
        border_pc = np.where((dist_border > 0.0) & in_bounds, np.clip(dist_border / float(self.r), 0.0, 1.0), 0.0)

        limited = visibility_range is not None and math.isfinite(visibility_range)
        dist_from_agent = np.hypot(GX - agent_x, GY - agent_y)
        visible = (dist_from_agent <= visibility_range) if limited else np.ones_like(GX, dtype=bool)

        base_pc = border_pc.copy()
        # Widoczne przeszkody stałe oraz ich cień geometryczny
        DX, DY = GX - agent_x, GY - agent_y
        seg2 = np.maximum(DX * DX + DY * DY, 1e-9)
        for obs in self.obstacles:
            ox, oy, rad = obs["cx"], obs["cy"], obs["radius"]
            if limited and (math.hypot(ox - agent_x, oy - agent_y) - rad > visibility_range):  # type: ignore[operator]
                continue
            d_obs = np.hypot(GX - ox, GY - oy)
            obs_pc = np.where(d_obs <= rad + 0.65, 0.0, np.clip((d_obs - (rad + 0.65)) / float(self.r + 1.5), 0.0, 1.0))
            base_pc = np.minimum(base_pc, np.where(visible, obs_pc, 1.0))

            t_seg = np.clip(((ox - agent_x) * DX + (oy - agent_y) * DY) / seg2, 0.0, 1.0)
            d_seg = np.hypot(agent_x + t_seg * DX - ox, agent_y + t_seg * DY - oy)
            base_pc = np.where(visible & (d_seg <= rad + 0.55), 0.0, base_pc)

        ice_sub = self.ice[yi, xi]
        mog_sub = self.roughness_of(self.snow[yi, xi])
        k = max(0.0, 1.0 - contrast_loss * fog_density)
        surface = np.clip((1.0 - ice_aversion * k * ice_sub) * (1.0 - mogul_aversion * k * mog_sub), 0.05, 1.0)
        if limited:
            surface = np.where(visible, surface, 1.0)

        combined = base_pc * surface
        combined[base_pc <= 0.0] = 0.0
        return combined

    # ------------------------------------------------------------------
    # Dynamiczna degradacja nawierzchni (stygmergia)
    # ------------------------------------------------------------------
    def _segment_kernel(
        self, x0: float, y0: float, x1: float, y1: float, radius: float
    ) -> Tuple[slice, slice, np.ndarray, np.ndarray]:
        x_lo = max(0, int(math.floor(min(x0, x1) - radius)))
        x_hi = min(self.width, int(math.ceil(max(x0, x1) + radius)) + 1)
        y_lo = max(0, int(math.floor(min(y0, y1) - radius)))
        y_hi = min(self.length, int(math.ceil(max(y0, y1) + radius)) + 1)
        sy, sx = slice(y_lo, y_hi), slice(x_lo, x_hi)
        if x_hi <= x_lo or y_hi <= y_lo:
            empty = np.zeros((0, 0), dtype=float)
            return sy, sx, empty, empty
        Y, X = np.mgrid[y_lo:y_hi, x_lo:x_hi]
        dx, dy = x1 - x0, y1 - y0
        seg2 = float(dx * dx + dy * dy)
        if seg2 > 1e-9:
            t = np.clip(((X - x0) * dx + (Y - y0) * dy) / seg2, 0.0, 1.0)
        else:
            t = np.zeros_like(X, dtype=float)
        d = np.hypot(x0 + t * dx - X, y0 + t * dy - Y)
        wgt = np.clip(1.0 - (d / radius) ** 2, 0.0, 1.0) * self.trail_mask[sy, sx]
        return sy, sx, d, wgt

    def record_skier_action(
        self,
        old_x: float,
        old_y: float,
        new_x: float,
        new_y: float,
        v: float,
        turn_type: Optional[str] = None,
    ) -> Dict[str, float]:
        """Rejestruje ślad przejazdu: zdzieranie śniegu do lodu w torze nart i spychanie śniegu pod nartę."""
        cfg = self.deg
        if not cfg.enabled:
            return {"scraped": 0.0, "deposited": 0.0}
        dx = float(new_x - old_x)
        dy = float(new_y - old_y)
        ds = math.hypot(dx, dy)
        if ds < 1e-4:
            return {"scraped": 0.0, "deposited": 0.0}

        ratio = abs(dx) / max(0.35, abs(dy))
        q = (v / cfg.speed_ref) * (cfg.base_wear + cfg.edge_wear * ratio)
        r_sc = float(cfg.scrape_radius)
        # Kompensacja nakładania się nakładek odcinkowych przy małym kroku Δt (niezmienniczość względem Δt)
        step_comp = ds / (ds + 1.333 * r_sc)

        sy, sx, d, wgt = self._segment_kernel(old_x, old_y, new_x, new_y, r_sc)
        if wgt.size == 0:
            return {"scraped": 0.0, "deposited": 0.0}

        self.traffic[sy, sx] += ((d <= 0.85) & (wgt > 0)) * step_comp
        scrape_demand = cfg.scrape_rate * q * step_comp * wgt
        ice_step_w = wgt * step_comp * (0.55 + 0.45 * q)

        if cfg.update_mode == "after_wave":
            avail = np.maximum(0.0, self.snow[sy, sx] - self._pending_scrape[sy, sx])
            removed = np.minimum(avail, scrape_demand)
            self._pending_scrape[sy, sx] += removed
            self._pending_ice_w[sy, sx] += ice_step_w
            self._has_pending = True
        else:
            snow = self.snow[sy, sx]
            removed = np.minimum(snow, scrape_demand)
            snow -= removed
            thr = cfg.ice_threshold
            bare = np.clip((thr - snow) / thr, 0.0, 1.0)
            self.ice[sy, sx] = np.minimum(1.0, self.ice[sy, sx] + cfg.ice_rate * ice_step_w * bare)

        scraped = float(removed.sum())
        self.total_scraped += scraped
        deposit = cfg.push_fraction * scraped
        if deposit > 0.0:
            if abs(dx) > 0.05 * ds:
                # Jednostkowy wektor normalny skierowany zawsze w dół stoku ("pod nartę")
                nx_down = (-1.0 if dx > 0 else 1.0) * (dy / ds)
                ny_down = abs(dx) / ds
                shifts = [(1.0, cfg.push_offset * nx_down, cfg.push_offset * ny_down + cfg.push_down)]
            else:
                shifts = [
                    (0.5, cfg.push_offset, cfg.push_down),
                    (0.5, -cfg.push_offset, cfg.push_down),
                ]
            for share, sh_x, sh_y in shifts:
                self._deposit_segment(
                    old_x + sh_x, old_y + sh_y, new_x + sh_x, new_y + sh_y,
                    share * deposit, deferred=(cfg.update_mode == "after_wave"),
                )
        return {"scraped": scraped, "deposited": deposit}

    def _clamp_to_trail_x(self, x: float, y: float) -> Tuple[float, float]:
        yi = int(np.clip(round(y), 0, self.length - 1))
        lb, rb = float(self.left_f[yi]), float(self.right_f[yi])
        return float(np.clip(x, lb + 1.0, rb - 1.0)), float(np.clip(y, 0.0, self.length - 1.0))

    def _deposit_segment(self, x0: float, y0: float, x1: float, y1: float, amount: float, deferred: bool = False) -> None:
        cfg = self.deg
        x0, y0 = self._clamp_to_trail_x(x0, y0)
        x1, y1 = self._clamp_to_trail_x(x1, y1)
        sy, sx, _, k = self._segment_kernel(x0, y0, x1, y1, float(cfg.push_radius))
        if k.size == 0:
            return
        tot = float(k.sum())
        if tot <= 0.0:
            return
        add = amount * k / tot
        if deferred:
            self._pending_deposit[sy, sx] += add
            self._has_pending = True
            return
        snow = self.snow[sy, sx]
        new_snow = np.minimum(cfg.snow_max, snow + add)
        added = new_snow - snow
        self.snow[sy, sx] = new_snow
        self.ice[sy, sx] = np.maximum(0.0, self.ice[sy, sx] - cfg.ice_cover_by_snow * added)
        self.total_deposited += float(added.sum())

    def commit_pending_degradation(self) -> bool:
        if not self._has_pending:
            return False
        cfg = self.deg
        self.snow = np.maximum(0.0, self.snow - self._pending_scrape)
        thr = cfg.ice_threshold
        bare = np.clip((thr - self.snow) / thr, 0.0, 1.0)
        self.ice = np.minimum(1.0, self.ice + cfg.ice_rate * self._pending_ice_w * bare)

        new_snow = np.minimum(cfg.snow_max, self.snow + self._pending_deposit)
        added = new_snow - self.snow
        self.snow = new_snow
        self.ice = np.maximum(0.0, self.ice - cfg.ice_cover_by_snow * added)
        self.total_deposited += float(added.sum())

        self._pending_scrape.fill(0.0)
        self._pending_deposit.fill(0.0)
        self._pending_ice_w.fill(0.0)
        self._has_pending = False
        return True

    def groom(self) -> None:
        """Ratrakowanie stoku: przywraca wyjściową pokrywę śnieżną i zeruje dynamiczne zużycie."""
        self.snow = self.initial_snow.copy()
        self.ice = self.initial_ice.copy()
        self.traffic[:] = 0.0
        self._pending_scrape.fill(0.0)
        self._pending_deposit.fill(0.0)
        self._pending_ice_w.fill(0.0)
        self._has_pending = False

    # ------------------------------------------------------------------
    # Wskaźniki degradacji do raportów i wykresów
    # ------------------------------------------------------------------
    def degradation_metrics(self) -> Dict[str, float]:
        m = self.trail_mask
        n = float(self._trail_cells)
        snow = self.snow[m]
        ice = self.ice[m]
        rough = self.roughness_of(snow)
        return {
            "mean_snow": float(snow.mean()) if snow.size else 1.0,
            "min_snow": float(snow.min()) if snow.size else 1.0,
            "mean_ice": float(ice.mean()) if ice.size else 0.0,
            "max_ice": float(ice.max()) if ice.size else 0.0,
            "iced_area_pct": 100.0 * float((ice > 0.25).sum()) / n,
            "mogul_area_pct": 100.0 * float((rough > 0.15).sum()) / n,
            "worn_area_pct": 100.0 * float((snow < 0.85).sum()) / n,
            "degraded_area_pct": 100.0 * float(((ice > 0.25) | (rough > 0.15)).sum()) / n,
            "total_scraped": float(self.total_scraped),
            "total_deposited": float(self.total_deposited),
            "trail_area_m2": n,
        }

    def segment_profile(self, segment_m: int = 25) -> List[Dict[str, float]]:
        out = []
        for y0 in range(0, self.length, segment_m):
            y1 = min(self.length, y0 + segment_m)
            m = self.trail_mask[y0:y1]
            n = max(1, int(m.sum()))
            ice = self.ice[y0:y1][m]
            rough = self.roughness_of(self.snow[y0:y1][m])
            out.append({
                "y_from": y0,
                "y_to": y1,
                "angle_deg": float(self.angle_deg[y0:y1].mean()),
                "width_m": float(self.trail_width[y0:y1].mean()),
                "iced_pct": 100.0 * float((ice > 0.25).sum()) / n,
                "mogul_pct": 100.0 * float((rough > 0.15).sum()) / n,
                "mean_snow": float(self.snow[y0:y1][m].mean()) if m.any() else 1.0,
                "traffic_mean": float(self.traffic[y0:y1][m].mean()) if m.any() else 0.0,
            })
        return out
