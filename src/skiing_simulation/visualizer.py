"""Wizualizacja stoku, gładkich krzywych zjazdu, degradacji nawierzchni i wykresów diagnostycznych.

Motyw kolorystyczny: głęboki granat i czerń (#090f1d / #101a2e) z turkusowymi akcentami (#06b6d4)
oraz kontrastową, jasną bielą trasy śnieżnej (#f8fafc), błękitem wyślizganego lodu i bursztynem muld.
"""

from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np

from skiing_simulation.config import SKILL_LABELS, SKILLS
from skiing_simulation.model import SkiModel
from skiing_simulation.terrain import Slope

# Paleta ciemnego motywu (czarny – granatowy – turkusowy)
THEME_BG = "#090f1d"
THEME_PANEL = "#101a2e"
THEME_GRID = "#233657"
THEME_BORDER = "#06b6d4"
THEME_TEXT = "#e2e8f0"
THEME_MUTED = "#94a3b8"

# Kolory narciarzy na białym śniegu (wysoki kontrast) oraz na ciemnych wykresach
SKILL_COLORS_SNOW = {
    "beginner": "#0d9488",      # głęboki turkus
    "intermediate": "#1e40af",  # głęboki granat / szafir
    "expert": "#e11d48",        # karmazyn
}
SKILL_COLORS_DARK = {
    "beginner": "#2dd4bf",      # jasny turkus
    "intermediate": "#38bdf8",  # jasny błękit
    "expert": "#fb7185",        # koralowy róż
}
SKILL_COLORS = SKILL_COLORS_SNOW


def style_dark_axes(ax: plt.Axes) -> None:
    """Nadaje osi spójny granatowo-turkusowy styl."""
    ax.set_facecolor(THEME_PANEL)
    ax.tick_params(colors=THEME_MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(THEME_MUTED)
    ax.yaxis.label.set_color(THEME_MUTED)
    ax.title.set_color(THEME_TEXT)
    for spine in ax.spines.values():
        spine.set_color(THEME_GRID)
        spine.set_linewidth(0.9)


def build_surface_rgb(
    terrain: Slope,
    snow: Optional[np.ndarray] = None,
    ice: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Buduje obraz RGB (length × width × 3) stanu nawierzchni stoku.

    - obszar poza trasą: ciemny granat (#121f38) dający wyraźny kontrast z białym stokiem,
    - świeży śnieg (S ≈ 1): jasna biel (#f8fafc),
    - przetarty śnieg: chłodny błękitny cień,
    - lód w miejscu przejazdu (I > 0): nasycony błękit lodowcowy (#0284c7),
    - śnieg zepchnięty pod narty / muldy (B > 0): ciepły bursztyn (#d97706).
    """
    snow_arr = terrain.snow if snow is None else snow.astype(float)
    ice_arr = terrain.ice if ice is None else ice.astype(float)
    rough_arr = terrain.roughness_of(snow_arr)

    rgb = np.ones((terrain.length, terrain.width, 3), dtype=float) * np.array([0.973, 0.980, 0.992])

    # Bardzo subtelny ślad nart na lekko przetartym śniegu (pojedynczy przejazd nie barwi stoku)
    worn = np.clip((0.92 - snow_arr) / max(0.08, 0.92 - terrain.deg.ice_threshold), 0.0, 1.0)[:, :, None]
    rgb = rgb * (1.0 - 0.12 * worn) + np.array([0.80, 0.90, 0.97]) * (0.12 * worn)

    ice_3d = (np.clip(ice_arr, 0.0, 1.0) ** 1.1)[:, :, None]
    rgb = rgb * (1.0 - 0.86 * ice_3d) + np.array([0.01, 0.52, 0.78]) * (0.86 * ice_3d)

    mog_3d = (np.clip(rough_arr, 0.0, 1.0) ** 1.15)[:, :, None]
    rgb = rgb * (1.0 - 0.82 * mog_3d) + np.array([0.88, 0.45, 0.06]) * (0.82 * mog_3d)

    rgb[~terrain.trail_mask] = np.array([0.071, 0.122, 0.220])
    return np.clip(rgb, 0.0, 1.0)


def draw_fog_overlay(
    ax: plt.Axes,
    terrain: Slope,
    show_badge: bool = True,
    zorder_fill: float = 3.5,
    zorder_label: float = 11.0,
) -> List[plt.Artist]:
    """Rysuje półprzezroczystą warstwę mgły oraz jej granice na stoku."""
    artists: List[plt.Artist] = []
    if not bool(np.any(terrain.fog > 0.01)):
        return artists

    fog_rgba = np.zeros((terrain.length, terrain.width, 4), dtype=float)
    fog_rgba[:, :, 0] = 0.30
    fog_rgba[:, :, 1] = 0.44
    fog_rgba[:, :, 2] = 0.58
    fog_rgba[:, :, 3] = np.clip(0.64 * terrain.fog, 0.0, 0.68)
    im = ax.imshow(
        fog_rgba,
        aspect="auto",
        extent=[0, terrain.width, terrain.length, 0],
        zorder=zorder_fill,
    )
    artists.append(im)

    fog_profile = np.max(terrain.fog, axis=1)
    threshold = 0.5 * max(0.02, terrain.fog_density)
    in_fog = fog_profile >= threshold
    transitions = np.where(np.diff(in_fog.astype(int)) != 0)[0]
    for y_edge in transitions:
        ln = ax.axhline(
            float(y_edge),
            color="#06b6d4",
            linestyle="--",
            linewidth=1.5,
            alpha=0.9,
            zorder=zorder_fill + 0.5,
        )
        txt = ax.text(
            terrain.width - 0.8,
            float(y_edge) - 2.5,
            "GRANICA MGŁY",
            color="#e2e8f0",
            fontsize=6.8,
            fontweight="bold",
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", fc="#0f172a", ec="#06b6d4", alpha=0.90),
            zorder=zorder_label,
        )
        artists.extend([ln, txt])

    if show_badge:
        fog_rows = np.where(fog_profile > 0.08)[0]
        if len(fog_rows) > 0:
            fog_y = float(fog_rows[0]) + min(34.0, 0.28 * len(fog_rows))
            min_vis = terrain.min_visibility
            vis_txt = f"~{min_vis:.1f} m" if math.isfinite(min_vis) else "pełna"
            badge = ax.text(
                terrain.width - 1.0,
                fog_y,
                f"MGŁA {terrain.fog_density * 100:.0f}%\nwidoczność {vis_txt}",
                color="#f8fafc",
                fontsize=7.6,
                fontweight="bold",
                ha="right",
                va="center",
                bbox=dict(boxstyle="round,pad=0.32", fc="#0f172a", ec="#06b6d4", linewidth=1.1, alpha=0.92),
                zorder=zorder_label,
            )
            artists.append(badge)
    return artists


def draw_slope_frame(
    ax: plt.Axes,
    terrain: Slope,
    show_obstacle_labels: bool = True,
) -> None:
    """Rysuje turkusowe granice trasy, przeszkody stałe oraz linię mety."""
    style_dark_axes(ax)
    y_vals = np.arange(terrain.length)
    ax.plot(terrain.left_f, y_vals, color=THEME_BORDER, linewidth=1.9, zorder=3)
    ax.plot(terrain.right_f, y_vals, color=THEME_BORDER, linewidth=1.9, zorder=3)

    for obs in terrain.obstacles:
        ms = max(7.5, min(15.0, 4.5 * float(obs["radius"])))
        ax.plot(
            obs["cx"],
            obs["cy"],
            marker="o",
            markersize=ms,
            markerfacecolor="#0f172a",
            markeredgecolor="#f59e0b",
            markeredgewidth=1.7,
            zorder=8,
        )
        if show_obstacle_labels:
            ax.text(
                obs["cx"],
                max(6.0, obs["cy"] - 7.5),
                obs["label"],
                color="#f8fafc",
                fontsize=7.3,
                fontweight="bold",
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.20", fc="#0f172a", ec="#f59e0b", alpha=0.90),
                zorder=9,
            )

    ax.axhline(terrain.length - 1, color="#f43f5e", linestyle="-", linewidth=2.2, zorder=4)
    ax.set_xlim(0, terrain.width)
    ax.set_ylim(terrain.length + 4, 0)
    ax.set_xlabel("Szerokość x [m]", fontsize=8.5)
    ax.set_ylabel("Długość stoku y [m]", fontsize=8.5)
    ax.grid(True, linestyle=":", color="#94a3b8", alpha=0.25)


def draw_clean_piste_background(ax: plt.Axes, terrain: Slope) -> None:
    """Rysuje czyste białe tło trasy na granatowym podłożu (dla widoku krzywych zjazdu)."""
    bg = np.ones((terrain.length, terrain.width, 3), dtype=float) * np.array([0.973, 0.980, 0.992])
    bg[~terrain.trail_mask] = np.array([0.071, 0.122, 0.220])
    ax.imshow(bg, aspect="auto", extent=[0, terrain.width, terrain.length, 0], zorder=1)


class SkiVisualizer:
    """Generator wykresów podsumowujących (PNG) oraz animacji przebiegu symulacji (GIF)."""

    def __init__(self, model: SkiModel) -> None:
        self.model = model

    def render_dashboard(
        self,
        output_path: str | Path = "data/simulation_result.png",
        dpi: int = 150,
    ) -> Path:
        """Tworzy 6-panelowy raport graficzny w ciemnym, granatowo-turkusowym motywie."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        terrain = self.model.terrain
        terrain.commit_pending_degradation()

        fig = plt.figure(figsize=(21, 12), dpi=dpi, facecolor=THEME_BG)
        gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 1.22], height_ratios=[1.12, 1.0], wspace=0.26, hspace=0.30)

        ax_surf = fig.add_subplot(gs[0, 0])
        ax_curves = fig.add_subplot(gs[0, 1])
        ax_time = fig.add_subplot(gs[0, 2])
        ax_traffic = fig.add_subplot(gs[1, 0])
        ax_speed = fig.add_subplot(gs[1, 1])
        ax_turn = fig.add_subplot(gs[1, 2])

        for ax in (ax_time, ax_speed, ax_turn):
            style_dark_axes(ax)

        # Panel 1: Nawierzchnia po degradacji
        ax_surf.imshow(
            build_surface_rgb(terrain),
            aspect="auto",
            extent=[0, terrain.width, terrain.length, 0],
            zorder=1,
        )
        draw_slope_frame(ax_surf, terrain, show_obstacle_labels=True)
        draw_fog_overlay(ax_surf, terrain, show_badge=True)
        if self.model.crash_locations:
            cx = [p[0] for p in self.model.crash_locations]
            cy = [p[1] for p in self.model.crash_locations]
            ax_surf.scatter(cx, cy, marker="*", s=115, color="#f43f5e", edgecolor="#fde047",
                            linewidth=0.9, zorder=10, label=f"Upadki ({len(cx)})")
            leg = ax_surf.legend(loc="lower right", fontsize=7.8, facecolor=THEME_PANEL, edgecolor=THEME_BORDER)
            for t in leg.get_texts():
                t.set_color(THEME_TEXT)
        dm = terrain.degradation_metrics()
        ax_surf.set_title(
            f"Degradacja stoku: {self.model.config.slope.name}\n"
            f"Lód: {dm['iced_area_pct']:.1f}% (błękit)  |  Zepchnięty śnieg i muldy: {dm['mogul_area_pct']:.1f}% (bursztyn)",
            fontsize=9.5,
            fontweight="bold",
        )

        # Panel 2: Gładkie krzywe zjazdu
        draw_clean_piste_background(ax_curves, terrain)
        draw_slope_frame(ax_curves, terrain, show_obstacle_labels=False)
        draw_fog_overlay(ax_curves, terrain, show_badge=False)

        skiers = self.model.all_skiers
        n_sk = len(skiers)
        alpha = 0.42 if n_sk > 35 else (0.68 if n_sk > 12 else 0.88)
        lw = 1.1 if n_sk > 35 else 1.65
        seen_skills = set()
        for s in skiers:
            if len(s.trajectory) < 2:
                continue
            pts = np.asarray(s.trajectory, dtype=float)
            col = SKILL_COLORS_SNOW.get(s.skill_level, "#1e40af")
            lbl = SKILL_LABELS[s.skill_level] if s.skill_level not in seen_skills else None
            seen_skills.add(s.skill_level)
            ax_curves.plot(pts[:, 0], pts[:, 1], color=col, alpha=alpha, linewidth=lw, label=lbl, zorder=5)
        if self.model.collision_events:
            ex = [e["x"] for e in self.model.collision_events]
            ey = [e["y"] for e in self.model.collision_events]
            ax_curves.scatter(ex, ey, marker="x", s=38, color="#e11d48", zorder=9, label=f"Kolizje ({len(ex)})")
        if seen_skills or self.model.collision_events:
            leg = ax_curves.legend(loc="upper right", fontsize=7.6, facecolor=THEME_PANEL, edgecolor=THEME_BORDER)
            for t in leg.get_texts():
                t.set_color(THEME_TEXT)
        ax_curves.set_title(
            f"Krzywe zjazdu ({len(self.model.finished_skiers)}/{n_sk} na mecie, fale: {self.model.wave_count})\n"
            f"Kolizje: {self.model.total_collisions}  |  Bliskie minięcia: {self.model.total_near_misses}  |  Upadki: {self.model.total_crashes}",
            fontsize=9.5,
            fontweight="bold",
        )

        # Panel 3: Ewolucja degradacji w czasie
        hist = self.model.history
        times = np.asarray(hist["time_s"], dtype=float)
        ax_time.plot(times, hist["iced_area_pct"], color="#38bdf8", linewidth=2.1, label="Lód I > 0.25 [%]")
        ax_time.plot(times, hist["mogul_area_pct"], color="#f59e0b", linewidth=2.1, label="Muldy B > 0.15 [%]")
        ax_time.plot(times, hist["degraded_area_pct"], color="#2dd4bf", linestyle="--", linewidth=1.6, label="Łącznie zdegradowane [%]")
        for wv in self.model.waves:
            ax_time.axvline(wv.get("start_time", 0.0), color="#475569", linestyle=":", linewidth=1.0)
        ax_time.set_xlabel("Czas symulacji [s]")
        ax_time.set_ylabel("Udział powierzchni trasy [%]")
        ax_time.set_ylim(bottom=0)
        ax_time.grid(True, linestyle=":", color=THEME_GRID, alpha=0.65)

        ax_act = ax_time.twinx()
        ax_act.fill_between(times, 0, hist["active"], color="#14b8a6", alpha=0.15)
        ax_act.set_ylabel("Osoby na stoku", color="#2dd4bf")
        ax_act.tick_params(colors="#2dd4bf", labelsize=8)
        for sp_v in ax_act.spines.values():
            sp_v.set_color(THEME_GRID)
        leg = ax_time.legend(loc="upper left", fontsize=7.8, facecolor=THEME_BG, edgecolor=THEME_GRID)
        for t in leg.get_texts():
            t.set_color(THEME_TEXT)
        ax_time.set_title("Postęp degradacji stoku w kolejnych falach", fontsize=9.5, fontweight="bold")

        # Panel 4: Mapa obciążenia ruchem
        traf = terrain.traffic.copy()
        traf[~terrain.trail_mask] = np.nan
        ax_traffic.set_facecolor("#121f38")
        im_tr = ax_traffic.imshow(
            traf,
            aspect="auto",
            cmap="YlGnBu",
            extent=[0, terrain.width, terrain.length, 0],
            zorder=1,
        )
        draw_slope_frame(ax_traffic, terrain, show_obstacle_labels=False)
        cbar = fig.colorbar(im_tr, ax=ax_traffic, fraction=0.046, pad=0.03)
        cbar.set_label("Obciążenie przejazdami", fontsize=8, color=THEME_MUTED)
        cbar.ax.yaxis.set_tick_params(color=THEME_MUTED, labelcolor=THEME_MUTED)
        ax_traffic.set_title(
            f"Koncentracja przejazdów i korytarz trasy\n"
            f"(nachylenie: {terrain.angle_deg.min():.1f}°–{terrain.angle_deg.max():.1f}°, ΔH = {terrain.row_altitude[0]-terrain.row_altitude[-1]:.0f} m)",
            fontsize=9.5,
            fontweight="bold",
        )

        # Panel 5: Prędkość w łuku a nachylenie (po strefie rozpędzania ze startu y >= 25 m)
        all_metrics = [m for s in skiers for m in s.turns_metrics if m.get("end_y", 30.0) >= 25.0]
        if not all_metrics:
            all_metrics = [m for s in skiers for m in s.turns_metrics]
        if all_metrics:
            for sk in SKILLS:
                sub_m = [m for m in all_metrics if m["skill_level"] == sk]
                if not sub_m:
                    continue
                ang = [m["slope_angle_deg"] for m in sub_m]
                spd = [m["avg_speed"] * 3.6 for m in sub_m]
                ax_speed.scatter(ang, spd, s=22, alpha=0.65, color=SKILL_COLORS_DARK[sk],
                                 edgecolors="none", label=SKILL_LABELS[sk])
            ang_all = np.array([m["slope_angle_deg"] for m in all_metrics], dtype=float)
            spd_all = np.array([m["avg_speed"] * 3.6 for m in all_metrics], dtype=float)
            if len(ang_all) > 5 and ang_all.std() > 0.1:
                z = np.polyfit(ang_all, spd_all, 1)
                xl = np.linspace(ang_all.min(), ang_all.max(), 40)
                ax_speed.plot(xl, np.polyval(z, xl), "--", color="#f8fafc", linewidth=1.7, label="Trend liniowy")
            leg = ax_speed.legend(loc="best", fontsize=7.6, facecolor=THEME_BG, edgecolor=THEME_GRID)
            for t in leg.get_texts():
                t.set_color(THEME_TEXT)
        ax_speed.set_xlabel("Kąt nachylenia stoku α [°]")
        ax_speed.set_ylabel("Średnia prędkość w łuku [km/h]")
        ax_speed.set_title("Prędkość zjazdu w funkcji nachylenia stoku", fontsize=9.5, fontweight="bold")
        ax_speed.grid(True, linestyle=":", color=THEME_GRID, alpha=0.65)

        # Panel 6: Szerokość skrętu |Δx|/Δy
        if all_metrics:
            ang_all = np.array([m["slope_angle_deg"] for m in all_metrics], dtype=float)
            ratios = np.array([m["dx_dy_ratio"] for m in all_metrics], dtype=float)
            ax_turn.scatter(ang_all, ratios, s=22, alpha=0.60, color="#f59e0b", edgecolors="none")
            ax_turn.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.2, label="|Δx|/Δy = 1.0")
            if len(ang_all) > 5 and ang_all.std() > 0.1:
                z = np.polyfit(ang_all, ratios, 1)
                xl = np.linspace(ang_all.min(), ang_all.max(), 40)
                ax_turn.plot(xl, np.polyval(z, xl), color="#2dd4bf", linewidth=1.8, label="Trend")
            leg = ax_turn.legend(loc="upper right", fontsize=7.6, facecolor=THEME_BG, edgecolor=THEME_GRID)
            for t in leg.get_texts():
                t.set_color(THEME_TEXT)
        ax_turn.set_xlabel("Kąt nachylenia stoku α [°]")
        ax_turn.set_ylabel("Stosunek szerokości do długości łuku (|Δx| / Δy)")
        ax_turn.set_ylim(0, 1.4)
        ax_turn.set_title("Geometria łuków (|Δx| / Δy) a nachylenie", fontsize=9.5, fontweight="bold")
        ax_turn.grid(True, linestyle=":", color=THEME_GRID, alpha=0.65)

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor=THEME_BG)
        plt.close(fig)
        return output_path

    def _reconstruct_surface_frames(self, frame_times: List[float]) -> List[np.ndarray]:
        terrain = self.model.terrain
        if self.model.snapshots:
            snap_times = [s[0] for s in self.model.snapshots]
            frames = []
            for tm in frame_times:
                idx = max(0, bisect.bisect_right(snap_times, tm) - 1)
                _, sn, ic = self.model.snapshots[idx]
                frames.append(build_surface_rgb(terrain, sn, ic))
            return frames

        replay = Slope(self.model.config.slope, self.model.config.fog, self.model.config.degradation, self.model.seed)
        dt = self.model.dt
        total_steps = self.model.simulation_step
        frame_steps = {int(round(tm / dt)): tm for tm in frame_times}
        by_time = {}
        if 0 in frame_steps:
            by_time[frame_steps[0]] = build_surface_rgb(replay)
        wave_ends = {w["end_step"] for w in self.model.waves if w["end_step"] is not None}
        for step_idx in range(1, total_steps + 1):
            if self.model.config.degradation.enabled:
                for skier in self.model.all_skiers:
                    k = step_idx - skier.start_step - 1
                    if 0 <= k < len(skier.trajectory) - 1:
                        ox, oy = skier.trajectory[k]
                        nx, ny = skier.trajectory[k + 1]
                        v_val = skier.speed_history[k] if k < len(skier.speed_history) else skier.v
                        replay.record_skier_action(ox, oy, nx, ny, v_val)
                if step_idx in wave_ends:
                    replay.commit_pending_degradation()
            if step_idx in frame_steps:
                by_time[frame_steps[step_idx]] = build_surface_rgb(replay)
        return [by_time.get(tm, build_surface_rgb(terrain)) for tm in frame_times]

    def render_animation(
        self,
        output_path: str | Path = "data/simulation_demo.gif",
        fps: int = 12,
        dpi: int = 88,
        max_anim_frames: int = 110,
    ) -> Path:
        """Tworzy animację GIF: kropki na stoku + pomocniczy widok gładkich krzywych zjazdu + telemetria."""
        from matplotlib.animation import FuncAnimation

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        terrain = self.model.terrain
        total_steps = self.model.simulation_step
        if total_steps == 0:
            return output_path

        stride = max(1, total_steps // max_anim_frames)
        frame_steps = list(range(0, total_steps + 1, stride))
        if frame_steps[-1] != total_steps:
            frame_steps.append(total_steps)
        frame_times = [round(st * self.model.dt, 6) for st in frame_steps]
        rgb_frames = self._reconstruct_surface_frames(frame_times)

        fig = plt.figure(figsize=(16, 8.6), dpi=dpi, facecolor=THEME_BG)
        gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.05, 1.12], height_ratios=[1.0, 1.0], wspace=0.26, hspace=0.30)
        ax_slope = fig.add_subplot(gs[:, 0])
        ax_curves = fig.add_subplot(gs[:, 1])
        ax_speed = fig.add_subplot(gs[0, 2])
        ax_deg = fig.add_subplot(gs[1, 2])
        style_dark_axes(ax_speed)
        style_dark_axes(ax_deg)

        surface_img = ax_slope.imshow(
            rgb_frames[0], aspect="auto", extent=[0, terrain.width, terrain.length, 0], zorder=1,
        )
        draw_slope_frame(ax_slope, terrain, show_obstacle_labels=True)
        draw_fog_overlay(ax_slope, terrain, show_badge=True)
        ax_slope.set_title("Stok (narciarze jako kropki + degradacja)", fontsize=9.5, fontweight="bold")

        draw_clean_piste_background(ax_curves, terrain)
        draw_slope_frame(ax_curves, terrain, show_obstacle_labels=False)
        draw_fog_overlay(ax_curves, terrain, show_badge=False)
        ax_curves.set_title("Widok pomocniczy: gładkie krzywe zjazdu", fontsize=9.5, fontweight="bold")

        total_time = self.model.sim_time
        ax_speed.set_title("Prędkości narciarzy [km/h]", fontsize=9.5, fontweight="bold")
        ax_speed.set_xlabel("Czas symulacji [s]")
        ax_speed.set_ylabel("Prędkość [km/h]")
        ax_speed.set_xlim(0, max(10.0, total_time + 1.0))
        ax_speed.set_ylim(0, 72)
        ax_speed.grid(True, linestyle=":", color=THEME_GRID, alpha=0.65)

        hist = self.model.history
        h_times = np.asarray(hist["time_s"], dtype=float)
        ax_deg.set_title("Degradacja nawierzchni [%]", fontsize=9.5, fontweight="bold")
        ax_deg.set_xlabel("Czas symulacji [s]")
        ax_deg.set_ylabel("Powierzchnia trasy [%]")
        ax_deg.set_xlim(0, max(10.0, total_time + 1.0))
        max_deg = max(8.0, float(np.nanmax(hist["degraded_area_pct"])) * 1.18)
        ax_deg.set_ylim(0, max_deg)
        ax_deg.grid(True, linestyle=":", color=THEME_GRID, alpha=0.65)
        (ice_line,) = ax_deg.plot([], [], color="#38bdf8", linewidth=2.0, label="Lód [%]")
        (mog_line,) = ax_deg.plot([], [], color="#f59e0b", linewidth=2.0, label="Muldy [%]")
        leg = ax_deg.legend(loc="upper left", fontsize=7.6, facecolor=THEME_BG, edgecolor=THEME_GRID)
        for t in leg.get_texts():
            t.set_color(THEME_TEXT)

        skiers = self.model.all_skiers
        n_sk = len(skiers)
        dots = []
        curve_lines = []
        speed_lines = []
        for skier in skiers:
            c_snow = SKILL_COLORS_SNOW.get(skier.skill_level, "#1e40af")
            c_dark = SKILL_COLORS_DARK.get(skier.skill_level, "#38bdf8")
            (dot,) = ax_slope.plot([], [], marker="o", markersize=7.0 if n_sk <= 25 else 5.8,
                                   color=c_snow, markeredgecolor="white", markeredgewidth=0.9, zorder=9)
            (cline,) = ax_curves.plot([], [], color=c_snow, linewidth=1.6 if n_sk <= 25 else 1.1,
                                      alpha=0.85 if n_sk <= 25 else 0.50, zorder=5)
            (sline,) = ax_speed.plot([], [], color=c_dark, linewidth=1.3 if n_sk <= 20 else 0.9,
                                     alpha=0.80 if n_sk <= 20 else 0.45)
            dots.append(dot)
            curve_lines.append(cline)
            speed_lines.append(sline)

        status_box = ax_slope.text(
            0.03, 0.97, "", transform=ax_slope.transAxes,
            fontsize=8.0, fontfamily="monospace", color="#f8fafc", va="top",
            bbox=dict(boxstyle="round,pad=0.45", fc="#0f172a", ec="#06b6d4", alpha=0.92),
            zorder=12,
        )

        pause_frames = 12
        total_frames = len(frame_steps) + pause_frames

        def update(f_idx: int):
            sub = min(f_idx, len(frame_steps) - 1)
            sim_step = frame_steps[sub]
            sim_tm = frame_times[sub]
            surface_img.set_data(rgb_frames[sub])

            active_cnt, fin_cnt, cur_wave = 0, 0, 0
            for i, s in enumerate(skiers):
                t_rel = sim_step - s.start_step
                if t_rel < 0:
                    dots[i].set_data([], [])
                    curve_lines[i].set_data([], [])
                    speed_lines[i].set_data([], [])
                    continue
                cur_wave = max(cur_wave, s.wave)
                traj = s.trajectory
                t_end = len(traj) - 1
                if t_rel >= t_end and s.is_finished:
                    fin_cnt += 1
                    dots[i].set_data([], [])
                    pts = np.asarray(traj, dtype=float)
                    curve_lines[i].set_data(pts[:, 0], pts[:, 1])
                    speed_lines[i].set_data(s.time_history, np.asarray(s.speed_history) * 3.6)
                else:
                    active_cnt += 1
                    idx = min(t_rel, t_end)
                    pts = np.asarray(traj[: idx + 1], dtype=float)
                    dots[i].set_data([pts[-1, 0]], [pts[-1, 1]])
                    curve_lines[i].set_data(pts[:, 0], pts[:, 1])
                    speed_lines[i].set_data(s.time_history[: idx + 1], np.asarray(s.speed_history[: idx + 1]) * 3.6)

            h_mask = h_times <= sim_tm + 1e-6
            ice_line.set_data(h_times[h_mask], np.asarray(hist["iced_area_pct"])[h_mask])
            mog_line.set_data(h_times[h_mask], np.asarray(hist["mogul_area_pct"])[h_mask])

            colls_so_far = int(np.asarray(hist["collisions"])[h_mask][-1]) if np.any(h_mask) else 0
            crash_so_far = int(np.asarray(hist["crashes"])[h_mask][-1]) if np.any(h_mask) else 0
            status_box.set_text(
                f"CZAS: {sim_tm:5.1f} s | FALA: {cur_wave}\n"
                f"NA STOKU: {active_cnt:2d} | META: {fin_cnt}/{n_sk}\n"
                f"KOLIZJE: {colls_so_far} | UPADKI: {crash_so_far}"
            )
            return [surface_img, ice_line, mog_line, status_box] + dots + curve_lines + speed_lines

        anim = FuncAnimation(fig, update, frames=total_frames, blit=True, interval=max(35, 1000 // fps))
        anim.save(output_path, writer="pillow", fps=fps)
        plt.close(fig)
        return output_path
