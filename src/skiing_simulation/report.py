"""Moduł statystyk i raportowania przebiegu symulacji zjazdów narciarzy.

Generuje:
- kompletny słownik statystyk `compute_statistics(model)` (gotowy do eksportu JSON),
- przejrzysty raport tekstowy `format_report_text(stats)` (wyświetlany w terminalu i oknie raportu GUI),
- sformatowany raport Markdown `format_report_markdown(stats)`,
- zapis plików raportu (`save_report`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

import numpy as np

from skiing_simulation.config import SKILL_LABELS, SKILLS, STYLE_LABELS, STYLES

if TYPE_CHECKING:
    from skiing_simulation.agent import Skier
    from skiing_simulation.model import SkiModel


def _summary_1d(values: Iterable[float], scale: float = 1.0) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)] * scale
    if arr.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    q10, q25, q50, q75, q90, q95 = np.percentile(arr, [10, 25, 50, 75, 90, 95])
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p10": float(q10),
        "p25": float(q25),
        "median": float(q50),
        "p75": float(q75),
        "p90": float(q90),
        "p95": float(q95),
        "max": float(arr.max()),
    }


def _group_stats(skiers: List["Skier"], slope_length: float) -> Dict[str, Any]:
    if not skiers:
        return {
            "count": 0,
            "finished": 0,
            "avg_speed_kmh": 0.0,
            "max_speed_kmh": 0.0,
            "avg_ground_kmh": 0.0,
            "avg_descent_s": 0.0,
            "sinuosity": 0.0,
            "collisions_participations": 0,
            "near_misses_participations": 0,
            "crashes": 0,
            "obstacle_hits": 0,
            "ice_slips": 0,
            "avg_turns": 0.0,
        }
    speeds = [v for s in skiers for v in s.speed_history]
    gspeeds = [v for s in skiers for v in s.ground_speed_history[1:]]
    fin = [s for s in skiers if s.is_finished and s.descent_time is not None]
    times = [float(s.descent_time) for s in fin if s.descent_time is not None]
    sinuosities = [s.distance / max(1.0, slope_length) for s in fin]
    return {
        "count": len(skiers),
        "finished": len(fin),
        "avg_speed_kmh": float(np.mean(speeds) * 3.6) if speeds else 0.0,
        "max_speed_kmh": float(np.max(speeds) * 3.6) if speeds else 0.0,
        "avg_ground_kmh": float(np.mean(gspeeds) * 3.6) if gspeeds else 0.0,
        "avg_descent_s": float(np.mean(times)) if times else 0.0,
        "sinuosity": float(np.mean(sinuosities)) if sinuosities else 0.0,
        "collisions_participations": int(sum(s.collisions_count for s in skiers)),
        "near_misses_participations": int(sum(s.near_misses_count for s in skiers)),
        "crashes": int(sum(s.crashes_count for s in skiers)),
        "obstacle_hits": int(sum(s.obstacle_hits for s in skiers)),
        "ice_slips": int(sum(s.ice_slips_count for s in skiers)),
        "avg_turns": float(np.mean([len(s.turns_metrics) for s in skiers])),
    }


def compute_statistics(model: "SkiModel") -> Dict[str, Any]:
    """Oblicza pełny zestaw statystyk symulacji."""
    t = model.terrain
    t.commit_pending_degradation()
    dt = model.dt
    skiers = list(model.all_skiers)
    finished = [s for s in skiers if s.is_finished]
    active = list(model.active_skiers)

    all_speeds = [v for s in skiers for v in s.speed_history]
    moving_speeds = [v for s in skiers for v in s.speed_history if v > 0.05]
    ground_speeds = [v for s in skiers for v in s.ground_speed_history[1:] if v > 0.0]
    descent_times = [float(s.descent_time) for s in finished if s.descent_time is not None]
    distances = [float(s.distance) for s in finished]
    lateral_distances = [float(s.lateral_distance) for s in finished]
    sinuosities = [s.distance / max(1.0, float(t.length - 1)) for s in finished]

    all_turns = [m for s in skiers for m in s.turns_metrics]
    dx_dy_vals = [m["dx_dy_ratio"] for m in all_turns]
    turn_lengths_m = [m["length_meters"] for m in all_turns]
    turn_dirs = {d: sum(1 for m in all_turns if m["direction"] == d) for d in ("left", "right", "down")}
    turn_steps_hist = {str(k): sum(1 for m in all_turns if m["length_steps"] == k) for k in (1, 3, 5, 7, 9)}

    corr_angle_speed = 0.0
    corr_angle_dxdy = 0.0
    if len(all_turns) >= 4:
        ang = np.array([m["slope_angle_deg"] for m in all_turns], dtype=float)
        spd = np.array([m["avg_speed"] for m in all_turns], dtype=float)
        rat = np.array([m["dx_dy_ratio"] for m in all_turns], dtype=float)
        if ang.std() > 1e-6 and spd.std() > 1e-6:
            corr_angle_speed = float(np.corrcoef(ang, spd)[0, 1])
        if ang.std() > 1e-6 and rat.std() > 1e-6:
            corr_angle_dxdy = float(np.corrcoef(ang, rat)[0, 1])

    total_skier_seconds = float(sum(max(0, len(s.trajectory) - 1) * dt for s in skiers))
    total_time_ice = float(sum(s.time_on_ice for s in skiers))
    total_time_moguls = float(sum(s.time_on_moguls for s in skiers))
    total_time_fog = float(sum(s.time_in_fog for s in skiers))
    total_slips = int(sum(s.ice_slips_count for s in skiers))
    total_agent_crashes = int(sum(s.crashes_count for s in skiers))

    skiers_with_coll = sum(1 for s in skiers if s.collisions_count > 0)
    skiers_with_crash = sum(1 for s in skiers if s.crashes_count > 0)
    rel_speeds = [ev["rel_speed"] for ev in model.collision_events]
    pair_crashes = sum(1 for ev in model.collision_events if ev["crash"])

    hotspot_sector = "brak"
    if model.total_collisions > 0:
        row_sums = model.collision_heatmap.sum(axis=1)
        best_y0, best_cnt = 0, 0
        for y0 in range(0, t.length, 25):
            cnt = int(row_sums[y0:min(t.length, y0 + 25)].sum())
            if cnt > best_cnt:
                best_cnt, best_y0 = cnt, y0
        if best_cnt > 0:
            hotspot_sector = f"{best_y0}–{min(t.length, best_y0 + 25)} m ({best_cnt})"

    deg_now = t.degradation_metrics()
    deg_init = model.initial_surface
    segments = t.segment_profile(segment_m=25)
    busiest_seg = max(segments, key=lambda s: s["traffic_mean"]) if segments else None
    iciest_seg = max(segments, key=lambda s: s["iced_pct"]) if segments else None
    mogul_seg = max(segments, key=lambda s: s["mogul_pct"]) if segments else None

    min_vis = t.min_visibility
    min_vis_num = float(min_vis) if math.isfinite(min_vis) else float(t.fog_cfg.r_clear)

    by_skill = {
        sk: _group_stats([s for s in skiers if s.skill_level == sk], float(t.length - 1))
        for sk in SKILLS
    }
    by_style = {
        st: _group_stats([s for s in skiers if s.style == st], float(t.length - 1))
        for st in STYLES
    }

    by_wave: List[Dict[str, Any]] = []
    for wv in model.waves:
        wid = wv["wave"]
        w_skiers = [s for s in skiers if s.wave == wid]
        gs = _group_stats(w_skiers, float(t.length - 1))
        w_colls = sum(1 for ev in model.collision_events if ev.get("wave_a") == wid or ev.get("wave_b") == wid)
        surf_end = wv["surface_end"] or deg_now
        surf_start = wv["surface_start"]
        by_wave.append({
            "wave": wid,
            "planned": wv["planned"],
            "released": wv["released"],
            "finished": wv["finished"],
            "start_step": wv["start_step"],
            "end_step": wv["end_step"],
            "start_time": wv.get("start_time", wv["start_step"] * dt),
            "end_time": wv.get("end_time", None if wv["end_step"] is None else wv["end_step"] * dt),
            "avg_speed_kmh": gs["avg_speed_kmh"],
            "avg_ground_kmh": gs["avg_ground_kmh"],
            "avg_descent_s": gs["avg_descent_s"],
            "collisions": int(w_colls),
            "near_misses": gs["near_misses_participations"] // 2,
            "crashes": gs["crashes"],
            "obstacle_hits": gs["obstacle_hits"],
            "ice_slips": gs["ice_slips"],
            "iced_start_pct": surf_start["iced_area_pct"],
            "iced_end_pct": surf_end["iced_area_pct"],
            "mogul_end_pct": surf_end["mogul_area_pct"],
            "degraded_end_pct": surf_end["degraded_area_pct"],
        })

    vertical_drop = float(t.row_altitude[0] - t.row_altitude[-1])
    planned_total = sum(w["planned"] for w in model.waves)
    throughput_per_min = (len(finished) / (model.sim_time / 60.0)) if model.sim_time > 0 else 0.0

    speed_ms = _summary_1d(all_speeds)
    speed_kmh = _summary_1d(all_speeds, scale=3.6)
    moving_kmh = _summary_1d(moving_speeds, scale=3.6)
    ground_kmh = _summary_1d(ground_speeds, scale=3.6)

    return {
        "total_skiers": len(skiers),
        "planned_skiers": int(planned_total),
        "finished_skiers": len(finished),
        "active_skiers": len(active),
        "queued_skiers": len(model.release_queue),
        "total_steps": int(model.simulation_step),
        "sim_time_s": float(model.sim_time),
        "total_collisions": int(model.total_collisions),
        "total_near_misses": int(model.total_near_misses),
        "total_crashes": int(model.total_crashes),
        "total_obstacle_hits": int(model.total_obstacle_hits),
        "total_agent_crashes": total_agent_crashes,
        "average_speed_ms": speed_ms["mean"],
        "average_speed_kmh": speed_kmh["mean"],
        "max_speed_kmh": speed_kmh["max"],
        "total_turns_recorded": len(all_turns),
        "total_time_ice": round(total_time_ice, 2),
        "total_time_moguls": round(total_time_moguls, 2),
        "total_time_fog": round(total_time_fog, 2),
        "total_ice_slips": total_slips,
        "fog_density": float(t.fog_density),
        "fog_mode": t.fog_mode,
        "min_visibility_m": min_vis_num,
        "overview": {
            "slope_name": model.config.slope.name,
            "length_m": int(t.length),
            "grid_width_m": int(t.width),
            "trail_width_mean_m": float(t.trail_width.mean()),
            "trail_width_min_m": float(t.trail_width.min()),
            "trail_width_max_m": float(t.trail_width.max()),
            "trail_area_m2": float(deg_now["trail_area_m2"]),
            "base_altitude_m": float(t.base_altitude),
            "finish_altitude_m": float(t.row_altitude[-1]),
            "vertical_drop_m": vertical_drop,
            "angle_mean_deg": float(t.angle_deg.mean()),
            "angle_min_deg": float(t.angle_deg.min()),
            "angle_max_deg": float(t.angle_deg.max()),
            "obstacles_count": len(t.obstacles),
            "seed": model.seed,
            "dt_s": dt,
            "steps": int(model.simulation_step),
            "sim_time_s": float(model.sim_time),
            "waves_started": int(model.wave_count),
            "waves_completed": int(sum(1 for w in model.waves if w["end_step"] is not None)),
            "skier_seconds": round(total_skier_seconds, 2),
            "delayed_releases": int(model.delayed_releases),
            "throughput_per_min": float(throughput_per_min),
        },
        "speeds": {
            "model_ms": speed_ms,
            "model_kmh": speed_kmh,
            "moving_kmh": moving_kmh,
            "ground_kmh": ground_kmh,
        },
        "descent": {
            "time_s": _summary_1d(descent_times),
            "distance_m": _summary_1d(distances),
            "lateral_distance_m": _summary_1d(lateral_distances),
            "sinuosity": _summary_1d(sinuosities),
        },
        "turns": {
            "total": len(all_turns),
            "per_skier": float(len(all_turns) / len(skiers)) if skiers else 0.0,
            "directions": turn_dirs,
            "step_lengths": turn_steps_hist,
            "dx_dy": _summary_1d(dx_dy_vals),
            "arc_length_m": _summary_1d(turn_lengths_m),
            "corr_angle_speed": corr_angle_speed,
            "corr_angle_dxdy": corr_angle_dxdy,
        },
        "safety": {
            "collisions_occurred": bool(model.total_collisions > 0 or model.total_obstacle_hits > 0),
            "pair_collisions": int(model.total_collisions),
            "near_misses": int(model.total_near_misses),
            "pair_crashes": int(pair_crashes),
            "obstacle_hits": int(model.total_obstacle_hits),
            "total_crash_events": int(model.total_crashes),
            "fallen_skiers_instances": total_agent_crashes,
            "skiers_with_collision": int(skiers_with_coll),
            "skiers_with_collision_pct": 100.0 * skiers_with_coll / max(1, len(skiers)),
            "skiers_with_crash": int(skiers_with_crash),
            "skiers_with_crash_pct": 100.0 * skiers_with_crash / max(1, len(skiers)),
            "collisions_per_1000_skiers": 1000.0 * model.total_collisions / max(1, len(skiers)),
            "collisions_per_100_skiers": 100.0 * model.total_collisions / max(1, len(skiers)),
            "collisions_per_1000_skier_s": 1000.0 * model.total_collisions / max(1.0, total_skier_seconds),
            "rel_speed_ms": _summary_1d(rel_speeds),
            "rel_speed_kmh": _summary_1d(rel_speeds, scale=3.6),
            "hotspot_sector": hotspot_sector,
        },
        "degradation": {
            "enabled": bool(model.config.degradation.enabled),
            "update_mode": model.config.degradation.update_mode,
            "initial": deg_init,
            "final": deg_now,
            "delta_iced_pct": deg_now["iced_area_pct"] - deg_init["iced_area_pct"],
            "delta_mogul_pct": deg_now["mogul_area_pct"] - deg_init["mogul_area_pct"],
            "delta_degraded_pct": deg_now["degraded_area_pct"] - deg_init["degraded_area_pct"],
            "iced_area_m2": deg_now["iced_area_pct"] * deg_now["trail_area_m2"] / 100.0,
            "mogul_area_m2": deg_now["mogul_area_pct"] * deg_now["trail_area_m2"] / 100.0,
            "worn_area_m2": deg_now["worn_area_pct"] * deg_now["trail_area_m2"] / 100.0,
            "degraded_area_m2": deg_now["degraded_area_pct"] * deg_now["trail_area_m2"] / 100.0,
            "max_snow": float(t.snow[t.trail_mask].max()) if t.trail_mask.any() else 1.0,
            "compacted_or_lost_snow": max(0.0, deg_now["total_scraped"] - deg_now["total_deposited"]),
            "busiest_segment": (
                f"{busiest_seg['y_from']}–{busiest_seg['y_to']} m (śr. {busiest_seg['traffic_mean']:.1f} przejazdów/m²)"
                if busiest_seg else "brak"
            ),
            "iciest_segment": (
                f"{iciest_seg['y_from']}–{iciest_seg['y_to']} m ({iciest_seg['iced_pct']:.1f}% lodu)"
                if iciest_seg else "brak"
            ),
            "mogul_segment": (
                f"{mogul_seg['y_from']}–{mogul_seg['y_to']} m ({mogul_seg['mogul_pct']:.1f}% muld)"
                if mogul_seg else "brak"
            ),
            "segments": segments,
        },
        "environment": {
            "fog_density": float(t.fog_density),
            "fog_mode": t.fog_mode,
            "min_visibility_m": min_vis_num,
            "has_fog": bool(t.fog_density > 0.0),
            "time_on_ice_s": round(total_time_ice, 1),
            "time_on_ice_pct": 100.0 * total_time_ice / max(1.0, total_skier_seconds),
            "time_on_moguls_s": round(total_time_moguls, 1),
            "time_on_moguls_pct": 100.0 * total_time_moguls / max(1.0, total_skier_seconds),
            "time_in_fog_s": round(total_time_fog, 1),
            "time_in_fog_pct": 100.0 * total_time_fog / max(1.0, total_skier_seconds),
            "ice_slips": total_slips,
            "ice_slips_per_skier": float(total_slips / max(1, len(skiers))),
        },
        "by_skill": by_skill,
        "by_style": by_style,
        "by_wave": by_wave,
    }


def format_report_text(stats: Dict[str, Any]) -> str:
    """Formatuje pełny, czytelny raport tekstowy z przebiegu symulacji."""
    ov = stats["overview"]
    sp = stats["speeds"]
    ds = stats["descent"]
    tr = stats["turns"]
    sf = stats["safety"]
    dg = stats["degradation"]
    ev = stats["environment"]

    mins = int(ov["sim_time_s"]) // 60
    secs = ov["sim_time_s"] - 60 * mins
    lines: List[str] = []
    sep = "=" * 82
    sub = "-" * 82

    lines.append(sep)
    lines.append("  RAPORT Z SYMULACJI ZJAZDÓW NARCIARZY")
    lines.append(sep)

    lines.append("\n1. PODSUMOWANIE PRZEBIEGU I GEOMETRII STOKU")
    lines.append(sub)
    lines.append(f"  Stok:                       {ov['slope_name']} (długość {ov['length_m']} m, siatka {ov['grid_width_m']} m)")
    lines.append(f"  Szerokość trasy:            średnio {ov['trail_width_mean_m']:.1f} m "
                 f"(od {ov['trail_width_min_m']:.0f} m do {ov['trail_width_max_m']:.0f} m), powierzchnia {ov['trail_area_m2']:.0f} m²")
    lines.append(f"  Profil wysokościowy:        {ov['base_altitude_m']:.1f} → {ov['finish_altitude_m']:.1f} m n.p.m. "
                 f"(różnica wzniesień ΔH = {ov['vertical_drop_m']:.1f} m)")
    lines.append(f"  Kąt nachylenia:             średnio {ov['angle_mean_deg']:.1f}° "
                 f"(od {ov['angle_min_deg']:.1f}° do {ov['angle_max_deg']:.1f}°), przeszkody stałe: {ov['obstacles_count']}")
    lines.append(f"  Czas symulacji:             {ov['sim_time_s']:.1f} s ({mins} min {secs:04.1f} s, {ov['steps']} kroków po {ov['dt_s']} s), ziarno: {ov['seed']}")
    lines.append(f"  Fale narciarzy:             rozpoczęte {ov['waves_started']}, ukończone {ov['waves_completed']}")
    lines.append(f"  Narciarze na mecie:         {stats['finished_skiers']} z {stats['total_skiers']} wypuszczonych "
                 f"(zaplanowano: {stats['planned_skiers']}, na stoku: {stats['active_skiers']}, w kolejce: {stats['queued_skiers']})")
    lines.append(f"  Przepustowość trasy:        {ov['throughput_per_min']:.1f} osób/min | "
                 f"łączny czas jazdy: {ov['skier_seconds']:.1f} osobo-s | opóźnione starty: {ov['delayed_releases']}")

    lines.append("\n2. PRĘDKOŚCI, CZAS ZJAZDU I GEOMETRIA KRZYWYCH ZJAZDOWYCH")
    lines.append(sub)
    mk = sp["model_kmh"]
    gk = sp["ground_kmh"]
    lines.append(f"  Prędkość narciarzy:         średnio {mk['mean']:.1f} km/h ({sp['model_ms']['mean']:.2f} m/s) | "
                 f"mediana {mk['median']:.1f} km/h | odchylenie {mk['std']:.1f} km/h")
    lines.append(f"  Rozkład percentyli:         min {mk['min']:.1f} | P10 {mk['p10']:.1f} | P25 {mk['p25']:.1f} | "
                 f"P75 {mk['p75']:.1f} | P90 {mk['p90']:.1f} | max {mk['max']:.1f} km/h")
    lines.append(f"  Prędkość względem podłoża:  średnio {gk['mean']:.1f} km/h | mediana {gk['median']:.1f} km/h | "
                 f"P90 {gk['p90']:.1f} km/h | max {gk['max']:.1f} km/h")
    tm = ds["time_s"]
    dm = ds["distance_m"]
    sn = ds["sinuosity"]
    if tm["count"] > 0:
        lines.append(f"  Czas zjazdu do mety:        średnio {tm['mean']:.1f} s | mediana {tm['median']:.1f} s | "
                     f"min {tm['min']:.1f} s | max {tm['max']:.1f} s (odchylenie {tm['std']:.1f} s)")
        lines.append(f"  Przebyta droga po łukach:   średnio {dm['mean']:.1f} m (od {dm['min']:.1f} m do {dm['max']:.1f} m) | "
                     f"krętość trasy: {sn['mean']:.3f}× długości stoku")
    lines.append(f"  Wykonane łuki (manewry):    {tr['total']} ({tr['per_skier']:.1f} na osobę) — "
                 f"w lewo: {tr['directions']['left']}, w prawo: {tr['directions']['right']}, na wprost: {tr['directions']['down']}")
    lines.append(f"  Stosunek szerokości |Δx|/Δy: średnio {tr['dx_dy']['mean']:.2f} (mediana {tr['dx_dy']['median']:.2f}, P90 {tr['dx_dy']['p90']:.2f}) | "
                 f"korelacja(kąt, prędkość) = {tr['corr_angle_speed']:+.2f}")

    lines.append("\n3. BEZPIECZEŃSTWO, KOLIZJE I UPADKI")
    lines.append(sub)
    occ_txt = "TAK" if sf["collisions_occurred"] else "NIE"
    lines.append(f"  Czy wystąpiły kolizje:      {occ_txt}")
    lines.append(f"  Kolizje między narciarzami: {sf['pair_collisions']} "
                 f"({sf['collisions_per_1000_skiers']:.1f} na 1000 narciarzy | bliskie minięcia bez kontaktu: {sf['near_misses']})")
    lines.append(f"  Groźne wypadki (upadki):    {sf['total_crash_events']} zdarzeń "
                 f"(upadki po zderzeniu osób: {sf['pair_crashes']}, uderzenia w przeszkody: {sf['obstacle_hits']})")
    lines.append(f"  Uczestnicy zdarzeń:         w kolizji {sf['skiers_with_collision']} osób ({sf['skiers_with_collision_pct']:.1f}%), "
                 f"z upadkiem {sf['skiers_with_crash']} osób ({sf['skiers_with_crash_pct']:.1f}%)")
    if sf["pair_collisions"] > 0:
        rk = sf["rel_speed_kmh"]
        lines.append(f"  Prędkość względna zderzeń:  średnio {rk['mean']:.1f} km/h | mediana {rk['median']:.1f} km/h | max {rk['max']:.1f} km/h")
        lines.append(f"  Główny sektor kolizji:      y = {sf['hotspot_sector']}")

    lines.append("\n4. DEGRADACJA STOKU I WARUNKI POGODOWE")
    lines.append(sub)
    ini, fin = dg["initial"], dg["final"]
    mode_lbl = "ciągła (co krok)" if dg["update_mode"] == "continuous" else "po zjeździe fali"
    lines.append(f"  Tryb degradacji stoku:      {'włączona' if dg['enabled'] else 'wyłączona'} (aktualizacja: {mode_lbl})")
    lines.append(f"  Pokrywa śnieżna S:          średnio {ini['mean_snow']:.3f} → {fin['mean_snow']:.3f} "
                 f"(minimum w śladzie: {fin['min_snow']:.2f}, maksimum w odsypach: {dg['max_snow']:.2f})")
    lines.append(f"  Oblodzenie trasy (I>0.25):  {ini['iced_area_pct']:.1f}% → {fin['iced_area_pct']:.1f}% "
                 f"(zmiana {dg['delta_iced_pct']:+.1f} p.p., {dg['iced_area_m2']:.0f} m², maks. I = {fin['max_ice']:.2f})")
    lines.append(f"  Odsypy i muldy (B>0.15):    {ini['mogul_area_pct']:.1f}% → {fin['mogul_area_pct']:.1f}% "
                 f"(zmiana {dg['delta_mogul_pct']:+.1f} p.p., {dg['mogul_area_m2']:.0f} m²)")
    lines.append(f"  Przetarty śnieg (S<0.85):   {fin['worn_area_pct']:.1f}% ({dg['worn_area_m2']:.0f} m²) | "
                 f"Łącznie zdegradowana powierzchnia: {fin['degraded_area_pct']:.1f}% ({dg['degraded_area_m2']:.0f} m²)")
    lines.append(f"  Bilans masy śniegu:         zdarto {fin['total_scraped']:.1f} jedn. → zepchnięto pod narty {fin['total_deposited']:.1f} jedn. "
                 f"(ubito/rozproszono {dg['compacted_or_lost_snow']:.1f} jedn.)")
    lines.append(f"  Najbardziej obciążone pasy: ruch: {dg['busiest_segment']} | lód: {dg['iciest_segment']} | muldy: {dg['mogul_segment']}")
    if ev["has_fog"]:
        lines.append(f"  Warunki widoczności:        mgła {ev['fog_density']*100:.0f}% (rozkład: {ev['fog_mode']}), "
                     f"minimalna widoczność {ev['min_visibility_m']:.1f} m")
    else:
        lines.append("  Warunki widoczności:        przejrzyste powietrze (brak mgły)")
    lines.append(f"  Czas jazdy w trudnościach:  na lodzie {ev['time_on_ice_s']:.1f} s ({ev['time_on_ice_pct']:.1f}%), "
                 f"w muldach {ev['time_on_moguls_s']:.1f} s ({ev['time_on_moguls_pct']:.1f}%), "
                 f"we mgle {ev['time_in_fog_s']:.1f} s ({ev['time_in_fog_pct']:.1f}%), uślizgi na lodzie: {ev['ice_slips']}")

    lines.append("\n5. ZESTAWIENIE WEDŁUG POZIOMU UMIEJĘTNOŚCI I STYLU JAZDY")
    lines.append(sub)
    lines.append(f"  {'Grupa':<24} {'Osoby':>5} {'Meta':>5} {'Śr. [km/h]':>11} {'Max [km/h]':>11} {'Czas [s]':>9} {'Kolizje':>8} {'Upadki':>7} {'Uślizgi':>8}")
    for sk in SKILLS:
        g = stats["by_skill"][sk]
        if g["count"] == 0:
            continue
        lines.append(f"  {SKILL_LABELS[sk]:<24} {g['count']:>5} {g['finished']:>5} "
                     f"{g['avg_speed_kmh']:>11.1f} {g['max_speed_kmh']:>11.1f} {g['avg_descent_s']:>9.1f} "
                     f"{g['collisions_participations']:>8} {g['crashes']:>7} {g['ice_slips']:>8}")
    lines.append("  " + "." * 78)
    for st in STYLES:
        g = stats["by_style"][st]
        if g["count"] == 0:
            continue
        lines.append(f"  Styl: {STYLE_LABELS[st]:<18} {g['count']:>5} {g['finished']:>5} "
                     f"{g['avg_speed_kmh']:>11.1f} {g['max_speed_kmh']:>11.1f} {g['avg_descent_s']:>9.1f} "
                     f"{g['collisions_participations']:>8} {g['crashes']:>7} {g['ice_slips']:>8}")

    if stats["by_wave"]:
        lines.append("\n6. ZACHOWANIE KOLEJNYCH FAL NA DEGRADUJĄCYM SIĘ STOKU")
        lines.append(sub)
        lines.append(f"  {'Fala':>4} {'Meta/Plan':>10} {'Przedział [s]':>14} {'Śr. [km/h]':>11} {'Czas [s]':>9} "
                     f"{'Kolizje':>8} {'Upadki':>7} {'Uślizgi':>8} {'Lód [%]':>8} {'Muldy [%]':>9}")
        for w in stats["by_wave"]:
            end_txt = f"{w['end_time']:.0f}" if w["end_time"] is not None else "..."
            span = f"{w['start_time']:.0f}–{end_txt}"
            lines.append(f"  {w['wave']:>4} {w['finished']:>4}/{w['planned']:<5} {span:>14} "
                         f"{w['avg_speed_kmh']:>11.1f} {w['avg_descent_s']:>9.1f} "
                         f"{w['collisions']:>8} {w['crashes']:>7} {w['ice_slips']:>8} "
                         f"{w['iced_end_pct']:>7.1f}% {w['mogul_end_pct']:>8.1f}%")

    lines.append(sep)
    return "\n".join(lines)


def format_report_markdown(stats: Dict[str, Any]) -> str:
    """Formatuje raport końcowy w formacie Markdown."""
    ov = stats["overview"]
    sp = stats["speeds"]
    ds = stats["descent"]
    sf = stats["safety"]
    dg = stats["degradation"]
    ev = stats["environment"]
    mk, gk = sp["model_kmh"], sp["ground_kmh"]
    ini, fin = dg["initial"], dg["final"]

    md: List[str] = [
        f"# Raport z symulacji zjazdów narciarzy: {ov['slope_name']}\n",
        "## 1. Podsumowanie przebiegu\n",
        "| Wskaźnik | Wartość |",
        "|---|---|",
        f"| Wymiary stoku | {ov['length_m']} m długości × {ov['trail_width_mean_m']:.1f} m średniej szerokości ({ov['trail_area_m2']:.0f} m²) |",
        f"| Spadek wysokości | {ov['base_altitude_m']:.1f} → {ov['finish_altitude_m']:.1f} m n.p.m. (ΔH = {ov['vertical_drop_m']:.1f} m, średni kąt {ov['angle_mean_deg']:.1f}°) |",
        f"| Czas symulacji | {ov['sim_time_s']:.1f} s ({ov['steps']} kroków po {ov['dt_s']} s, fale: {ov['waves_completed']}/{ov['waves_started']}) |",
        f"| Narciarze na mecie | **{stats['finished_skiers']} / {stats['total_skiers']}** (zaplanowano {stats['planned_skiers']}) |",
        f"| Przepustowość | {ov['throughput_per_min']:.1f} osób/min |",
        f"| Mgła | {ev['fog_density']*100:.0f}% (rozkład `{ev['fog_mode']}`, minimalna widoczność {ev['min_visibility_m']:.1f} m) |",
        "",
        "## 2. Prędkości i czasy zjazdu\n",
        "| Wielkość | Średnia | Mediana | Odchylenie | Min | P10 | P90 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Prędkość narciarzy [km/h] | {mk['mean']:.1f} | {mk['median']:.1f} | {mk['std']:.1f} | {mk['min']:.1f} | {mk['p10']:.1f} | {mk['p90']:.1f} | {mk['max']:.1f} |",
        f"| Prędkość względem podłoża [km/h] | {gk['mean']:.1f} | {gk['median']:.1f} | {gk['std']:.1f} | {gk['min']:.1f} | {gk['p10']:.1f} | {gk['p90']:.1f} | {gk['max']:.1f} |",
    ]
    tm = ds["time_s"]
    if tm["count"] > 0:
        md.append(f"| Czas zjazdu [s] | {tm['mean']:.1f} | {tm['median']:.1f} | {tm['std']:.1f} | {tm['min']:.1f} | {tm['p10']:.1f} | {tm['p90']:.1f} | {tm['max']:.1f} |")

    md.extend([
        "",
        "## 3. Bezpieczeństwo i kolizje\n",
        f"- **Czy wystąpiły kolizje:** {'TAK' if sf['collisions_occurred'] else 'NIE'}",
        f"- **Kolizje między narciarzami:** {sf['pair_collisions']} ({sf['collisions_per_1000_skiers']:.1f} na 1000 narciarzy; bliskie minięcia: {sf['near_misses']})",
        f"- **Groźne wypadki (upadki):** {sf['total_crash_events']} (zderzenia par z upadkiem: {sf['pair_crashes']}, uderzenia w przeszkody: {sf['obstacle_hits']})",
        f"- **Uczestnicy kolizji:** {sf['skiers_with_collision']} osób ({sf['skiers_with_collision_pct']:.1f}%), z upadkiem: {sf['skiers_with_crash']} ({sf['skiers_with_crash_pct']:.1f}%)",
        f"- **Główny sektor kolizji:** {sf['hotspot_sector']}",
        "",
        "## 4. Degradacja nawierzchni stoku\n",
        "| Wskaźnik nawierzchni | Stan początkowy | Stan końcowy | Zmiana |",
        "|---|---:|---:|---:|",
        f"| Średnia pokrywa śnieżna S | {ini['mean_snow']:.3f} | {fin['mean_snow']:.3f} | {fin['mean_snow']-ini['mean_snow']:+.3f} |",
        f"| Powierzchnia oblodzona (I > 0.25) | {ini['iced_area_pct']:.1f}% | {fin['iced_area_pct']:.1f}% ({dg['iced_area_m2']:.0f} m²) | {dg['delta_iced_pct']:+.1f} p.p. |",
        f"| Powierzchnia muld i odsypów (B > 0.15) | {ini['mogul_area_pct']:.1f}% | {fin['mogul_area_pct']:.1f}% ({dg['mogul_area_m2']:.0f} m²) | {dg['delta_mogul_pct']:+.1f} p.p. |",
        f"| Łącznie zdegradowana trasa | {ini['degraded_area_pct']:.1f}% | {fin['degraded_area_pct']:.1f}% ({dg['degraded_area_m2']:.0f} m²) | {dg['delta_degraded_pct']:+.1f} p.p. |",
        "",
        f"- **Bilans śniegu:** zdarto `{fin['total_scraped']:.1f}` jedn., zepchnięto pod narty `{fin['total_deposited']:.1f}` jedn., uślizgi na lodzie: `{ev['ice_slips']}`.",
        f"- **Najbardziej obciążone sektory:** ruch `{dg['busiest_segment']}`, lód `{dg['iciest_segment']}`, muldy `{dg['mogul_segment']}`.",
    ])

    if stats["by_wave"]:
        md.extend([
            "",
            "## 5. Przebieg kolejnych fal narciarzy\n",
            "| Fala | Meta / Plan | Przedział [s] | Śr. prędkość [km/h] | Śr. czas [s] | Kolizje | Upadki | Uślizgi | Lód po fali | Muldy po fali | Degradacja |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for w in stats["by_wave"]:
            end_txt = f"{w['end_time']:.0f}" if w["end_time"] is not None else "..."
            md.append(
                f"| {w['wave']} | {w['finished']}/{w['planned']} | {w['start_time']:.0f}–{end_txt} | "
                f"{w['avg_speed_kmh']:.1f} | {w['avg_descent_s']:.1f} | {w['collisions']} | {w['crashes']} | "
                f"{w['ice_slips']} | {w['iced_end_pct']:.1f}% | {w['mogul_end_pct']:.1f}% | {w['degraded_end_pct']:.1f}% |"
            )

    md.extend([
        "",
        "## 6. Podział według umiejętności i stylów jazdy\n",
        "| Grupa | Osoby | Ukończyli | Śr. prędkość [km/h] | Max [km/h] | Śr. czas [s] | Kolizje | Upadki | Uślizgi |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for sk in SKILLS:
        g = stats["by_skill"][sk]
        if g["count"] > 0:
            md.append(f"| {SKILL_LABELS[sk]} | {g['count']} | {g['finished']} | {g['avg_speed_kmh']:.1f} | "
                      f"{g['max_speed_kmh']:.1f} | {g['avg_descent_s']:.1f} | {g['collisions_participations']} | "
                      f"{g['crashes']} | {g['ice_slips']} |")
    for st in STYLES:
        g = stats["by_style"][st]
        if g["count"] > 0:
            md.append(f"| Styl: {STYLE_LABELS[st]} | {g['count']} | {g['finished']} | {g['avg_speed_kmh']:.1f} | "
                      f"{g['max_speed_kmh']:.1f} | {g['avg_descent_s']:.1f} | {g['collisions_participations']} | "
                      f"{g['crashes']} | {g['ice_slips']} |")
    return "\n".join(md) + "\n"


def save_report(
    model: "SkiModel",
    base_path: str | Path,
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """Zapisuje raport w formacie Markdown (.md) oraz pełnych danych JSON (.json)."""
    stats = stats or compute_statistics(model)
    base = Path(base_path)
    stem_path = base.with_suffix("") if base.suffix.lower() in (".png", ".gif", ".md", ".json", ".txt") else base
    stem_path.parent.mkdir(parents=True, exist_ok=True)

    md_path = stem_path.with_suffix(".md")
    json_path = stem_path.with_suffix(".json")
    md_path.write_text(format_report_markdown(stats), encoding="utf-8")
    json_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"markdown": md_path, "json": json_path}
