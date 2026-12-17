"""Główny model symulacji (SkiModel): stok, fale narciarzy, antycypacja i detekcja kolizji, telemetria.

Kolejność operacji w pojedynczym kroku czasowym Δt (domyślnie 0.25 s):
  1. Harmonogram fal: ewentualne rozpoczęcie nowej fali i wypuszczenie narciarzy zgodnie z czasem symulacji.
  2. Faza decyzji: każdy aktywny narciarz wyznacza przemieszczenie z rozkładu Hadamarda.
  3. Faza ruchu: ciągłe przesunięcie (x, y) ∈ ℝ², ślad degradacji stoku i aktualizacja prędkości.
  4. Detekcja zderzeń z przeszkodami stałymi (test przecięcia odcinka z kołem przeszkody).
  5. Detekcja kolizji oraz bliskich minięć między narciarzami (minimalna odległość w czasie ciągłym τ ∈ [0, 1]).
  6. Obsługa mecie, zamknięcie ukończonych fal oraz zapis historii telemetrycznej.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from mesa import Model
from mesa.space import MultiGrid

from skiing_simulation.agent import Skier, SkillLevel, SkiStyle
from skiing_simulation.config import SKILLS, SimConfig
from skiing_simulation.terrain import Slope, visibility_for_density


def _segment_point_distance(x0: float, y0: float, x1: float, y1: float, px: float, py: float) -> float:
    dx, dy = x1 - x0, y1 - y0
    seg2 = dx * dx + dy * dy
    t = 0.0 if seg2 <= 0.0 else max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / seg2))
    return math.hypot(x0 + t * dx - px, y0 + t * dy - py)


class SkiModel(Model):
    """Wieloagentowy model zjazdów narciarzy na degradującym się stoku 2.5D."""

    def __init__(self, config: Optional[SimConfig] = None, record_snapshots: bool = False) -> None:
        cfg = (config or SimConfig()).copy()
        cfg.validate()
        seed = None if cfg.simulation.seed < 0 else int(cfg.simulation.seed)
        super().__init__(rng=seed)
        self.config = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.terrain = Slope(cfg.slope, cfg.fog, cfg.degradation, seed)
        self.grid = MultiGrid(width=self.terrain.width, height=self.terrain.length, torus=False)

        self.simulation_step: int = 0
        self.sim_time: float = 0.0
        self.active_skiers: List[Skier] = []
        self.finished_skiers: List[Skier] = []
        self.all_skiers: List[Skier] = []

        # Zdarzenia bezpieczeństwa
        self.total_collisions: int = 0
        self.total_near_misses: int = 0
        self.total_crashes: int = 0
        self.total_obstacle_hits: int = 0
        self.collision_events: List[Dict[str, Any]] = []
        self.obstacle_events: List[Dict[str, Any]] = []
        self.collision_heatmap = np.zeros((self.terrain.length, self.terrain.width), dtype=int)
        self.crash_locations: List[Tuple[float, float]] = []
        self._contacts_prev: Set[Tuple[int, int]] = set()
        self._near_prev: Set[Tuple[int, int]] = set()

        # Harmonogram fal (czas w sekundach, numer fali)
        self.release_queue: List[Tuple[float, int]] = []
        self.waves: List[Dict[str, Any]] = []
        self.wave_count: int = 0
        self.last_completed_wave: int = 0
        self._last_wave_start_time: float = 0.0
        self._clear_since_time: Optional[float] = None
        self.delayed_releases: int = 0

        # Historia czasowa i migawki stoku
        self.record_snapshots = record_snapshots
        self.snapshots: List[Tuple[float, np.ndarray, np.ndarray]] = []
        self.history: Dict[str, List[float]] = {k: [] for k in (
            "step", "time_s", "active", "finished", "released", "mean_v", "mean_ground_speed",
            "collisions", "near_misses", "crashes", "obstacle_hits",
            "iced_area_pct", "mogul_area_pct", "degraded_area_pct", "mean_snow", "wave",
        )}
        self.initial_surface = self.terrain.degradation_metrics()
        self._record_history()
        if record_snapshots:
            self._snapshot()

    @property
    def dt(self) -> float:
        return float(self.config.simulation.dt)

    @property
    def pending_skiers_queue(self) -> List[Tuple[float, int]]:
        return self.release_queue

    # ------------------------------------------------------------------
    # Tworzenie narciarzy i zarządzanie falami
    # ------------------------------------------------------------------
    def _sample_skill_style(self) -> Tuple[str, str]:
        p = self.config.population
        shares = np.array([p.share_beginner, p.share_intermediate, p.share_expert], dtype=float)
        skill = SKILLS[int(self.rng.choice(3, p=shares / shares.sum()))]
        weights = {
            "beginner": p.styles_beginner,
            "intermediate": p.styles_intermediate,
            "expert": p.styles_expert,
        }[skill]
        names = [k for k, v in weights.items() if v > 0 and k in self.config.styles]
        if not names:
            return skill, "standard"
        w = np.array([weights[k] for k in names], dtype=float)
        return skill, names[int(self.rng.choice(len(names), p=w / w.sum()))]

    def add_skier(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        skill_level: Optional[SkillLevel] = None,
        style: Optional[SkiStyle] = None,
        wave: int = 0,
    ) -> Optional[Skier]:
        """Umieszcza nowego narciarza w strefie startu z zachowaniem bezpiecznego odstępu."""
        t = self.terrain
        clearance = self.config.population.start_clearance
        depth = float(min(t.length - 4, max(2, self.config.slope.start_zone_depth)))
        pos_f: Optional[Tuple[float, float]] = None

        # Rozłożenie startujących równomiernie po szerokości trasy (mniejsze grupowanie na starcie)
        attempts = 40 if x is None else 1
        for attempt in range(attempts):
            yy = float(self.rng.uniform(1.0, depth)) if y is None else float(y)
            left, right = t.get_borders_float(yy)
            margin = float(t.r) + 2.0
            lo = min(left + margin, (left + right) * 0.5 - 0.5)
            hi = max(right - margin, lo + 1.0)
            if x is not None:
                xx = float(x)
            else:
                # Wybierz kandydata maksymalizującego odległość od już obecnych w strefie startu
                cands = self.rng.uniform(lo, hi, size=5)
                nearby = [s for s in self.active_skiers if s.y < depth + 20.0]
                if nearby:
                    xx = float(max(cands, key=lambda cx: min(math.hypot(s.x - cx, s.y - yy) for s in nearby)))
                else:
                    xx = float(cands[0])
            if not t.is_on_trail(xx, yy):
                continue
            if all(math.hypot(s.x - xx, s.y - yy) >= clearance for s in self.active_skiers):
                pos_f = (xx, yy)
                break
        if pos_f is None:
            return None

        if skill_level is None or style is None:
            s_skill, s_style = self._sample_skill_style()
            skill_level = skill_level or s_skill  # type: ignore[assignment]
            style = style or s_style  # type: ignore[assignment]

        skier = Skier(self, pos_f, skill_level=skill_level, style=style, wave=wave)  # type: ignore[arg-type]
        cell = (int(np.clip(round(pos_f[0]), 0, t.width - 1)), int(np.clip(round(pos_f[1]), 0, t.length - 1)))
        self.grid.place_agent(skier, cell)
        self.active_skiers.append(skier)
        self.all_skiers.append(skier)
        if 0 < wave <= len(self.waves):
            self.waves[wave - 1]["released"] += 1
        self._clear_since_time = None
        return skier

    def start_wave(self, n: Optional[int] = None) -> int:
        """Planuje nową falę X narciarzy rozłożoną w oknie czasu `wave_duration` [s]."""
        p = self.config.population
        n = int(p.skiers_per_wave if n is None else n)
        self.wave_count += 1
        wid = self.wave_count
        now = self.sim_time
        dur = float(p.wave_duration)

        if p.release_mode == "batches":
            offsets = [float((i // max(1, p.batch_size)) * p.batch_interval) for i in range(n)]
        elif p.release_mode == "random":
            offsets = sorted(float(v) for v in self.rng.uniform(0.0, max(0.0, dur), size=n))
        else:
            offsets = [0.0] if n <= 1 else [i * dur / float(n - 1 if dur > 0 and n > 1 else n) for i in range(n)]

        for off in offsets:
            self.release_queue.append((now + off, wid))

        self.waves.append({
            "wave": wid,
            "planned": n,
            "released": 0,
            "finished": 0,
            "start_step": self.simulation_step,
            "end_step": None,
            "start_time": now,
            "end_time": None,
            "surface_start": self.terrain.degradation_metrics(),
            "surface_end": None,
        })
        self._last_wave_start_time = now
        return wid

    def _release_due(self) -> None:
        eps = 1e-6
        due = [e for e in self.release_queue if e[0] <= self.sim_time + eps]
        if not due:
            return
        self.release_queue = [e for e in self.release_queue if e[0] > self.sim_time + eps]
        for _, wid in due:
            if self.add_skier(wave=wid) is None:
                self.release_queue.append((self.sim_time + max(0.5, self.dt), wid))
                self.delayed_releases += 1

    @property
    def more_waves_allowed(self) -> bool:
        p = self.config.population
        return p.auto_waves and (p.max_waves == 0 or self.wave_count < p.max_waves)

    def _maybe_auto_wave(self) -> None:
        if not self.more_waves_allowed:
            return
        p = self.config.population
        if self.wave_count == 0:
            self.start_wave()
            return
        if p.wave_trigger == "interval":
            if self.sim_time - self._last_wave_start_time >= float(p.wave_duration + p.wave_gap) - 1e-6:
                self.start_wave()
            return
        if self.release_queue or self.active_skiers:
            return
        if self._clear_since_time is None:
            self._clear_since_time = self.sim_time
        if self.sim_time - self._clear_since_time >= float(p.wave_gap) - 1e-6:
            self.start_wave()

    # ------------------------------------------------------------------
    # Antycypacyjna maska unikania kolizji i kontrola prędkości w ruchu
    # ------------------------------------------------------------------
    def evaluate_collision_mask(
        self,
        agent_x: float,
        agent_y: float,
        DX: np.ndarray,
        DY: np.ndarray,
        dt: float,
        calling_agent: Skier,
        visibility_range: Optional[float] = None,
        grip: float = 1.0,
        fog_density: float = 0.0,
    ) -> np.ndarray:
        """Antycypacyjna, anizotropowa maska unikania kolizji M_kol oparta na jednoczesnej odległości torów.

        Dla każdego widocznego narciarza wyznacza minimalną jednoczesną odległość trajektorii
        zarówno w bieżącym kroku [0, Δt], jak i w horyzoncie predykcji [0, T_lookahead], dzięki czemu
        narciarz wyprzedzający z góry zawczasu wybiera bezpieczny korytarz omijania i nie przecina toru wolniejszego.
        """
        c = self.config.collision
        mask = np.ones_like(DX * DY, dtype=float)
        VX = DX / max(1e-4, dt)
        VY = DY / max(1e-4, dt)
        GX = agent_x + DX
        GY = agent_y + DY
        limited = visibility_range is not None and math.isfinite(visibility_range)
        horizon = max(dt, float(c.lookahead_time))

        for other in self.active_skiers:
            if other is calling_agent:
                continue
            ox, oy = other.x, other.y
            dist_now = math.hypot(ox - agent_x, oy - agent_y)
            if limited and dist_now > visibility_range:  # type: ignore[operator]
                continue
            # Ignoruj osoby bardzo daleko poza horyzontem interakcji
            max_interact = (calling_agent.v + other.v) * horizon + c.ellipse_long_min + 6.0
            if dist_now > max_interact:
                continue

            # Narciarz znajdujący się wyraźnie z tyłu (powyżej na stoku) ma obowiązek sam uważać na nas (zasada FIS)
            if oy < agent_y - 2.0 and other.crash_recovery_timer <= 0.0:
                continue

            if other.crash_recovery_timer > 0.0:
                # Leżący narciarz: odległość odcinka ruchu kandydata do punktu leżenia
                seg2 = np.maximum(DX * DX + DY * DY, 1e-9)
                t_seg = np.clip(((ox - agent_x) * DX + (oy - agent_y) * DY) / seg2, 0.0, 1.0)
                d_seg = np.hypot(agent_x + t_seg * DX - ox, agent_y + t_seg * DY - oy)
                fade = np.clip((d_seg - c.fallen_radius) / max(0.5, c.fallen_fade - c.fallen_radius), 0.0, 1.0)
                mask *= fade
                mask[d_seg <= c.fallen_radius] = 0.0
                continue

            ovx, ovy = other.velocity_vec
            r0x = agent_x - ox
            r0y = agent_y - oy
            DVX = VX - ovx
            DVY = VY - ovy
            DV2 = np.maximum(DVX * DVX + DVY * DVY, 1e-8)
            DOT = r0x * DVX + r0y * DVY
            approaching = DOT < 0.0

            # 1. Najmniejsza jednoczesna odległość w bieżącym kroku [0, Δt]
            t_step = np.where(approaching, np.clip(-DOT / DV2, 0.0, dt), dt)
            d_step = np.hypot(r0x + t_step * DVX, r0y + t_step * DVY)

            # 2. Najmniejsza jednoczesna odległość w horyzoncie predykcji [0, T_lookahead]
            t_hor = np.where(approaching, np.clip(-DOT / DV2, 0.0, horizon), dt)
            d_hor = np.hypot(r0x + t_hor * DVX, r0y + t_hor * DVY)

            # Twarda blokada widocznego sąsiada (na bardzo silnym lodzie promień bezpiecznego wyhamowania maleje)
            eff_body_r = c.body_radius * (0.65 + 0.35 * grip)
            hard_block = approaching & (d_step <= eff_body_r)
            mask[hard_block] = 0.0

            # Miękkie tłumienie trajektorii wchodzących w strefę przewidywanego toru
            comfort_r = max(c.prediction_radius + 0.5, c.ellipse_lat_min + c.ellipse_lat_gain * other.v)
            soft_pen = np.where(
                approaching & (d_hor < comfort_r),
                np.clip((d_hor - c.prediction_radius) / max(0.4, comfort_r - c.prediction_radius), 0.005, 1.0) ** 1.5,
                1.0,
            )

            # Anizotropowa elipsa komfortu wokół przewidywanej pozycji sąsiada za Δt
            px, py = ox + ovx * dt, oy + ovy * dt
            ov_norm = max(1e-4, math.hypot(ovx, ovy))
            dir_x, dir_y = ovx / ov_norm, ovy / ov_norm
            a_long = max(c.ellipse_long_min, c.ellipse_long_gain * max(1.0, other.v))
            b_lat = max(c.ellipse_lat_min, c.ellipse_lat_gain * max(1.0, other.v) + 1.0)
            rx_p = GX - px
            ry_p = GY - py
            p_long = rx_p * dir_x + ry_p * dir_y
            p_lat = -rx_p * dir_y + ry_p * dir_x
            nd = (p_long / a_long) ** 2 + (p_lat / b_lat) ** 2
            ell_pen = np.where((p_long >= -2.5) & (nd < 1.0), np.clip(np.sqrt(nd), 0.02, 1.0), 1.0)

            mask *= np.minimum(soft_pen, ell_pen)
        return mask

    def traffic_speed_cap(self, skier: Skier, visibility_range: Optional[float] = None) -> float:
        """Zwraca bezpieczny limit prędkości wynikający z wolniejszych narciarzy bezpośrednio przed agentem."""
        c = self.config.collision
        max_dy = float(c.traffic_brake_distance)
        limited = visibility_range is not None and math.isfinite(visibility_range)
        cap = math.inf

        for other in self.active_skiers:
            if other is skier:
                continue
            dy = other.y - skier.y
            if dy <= 0.3 or dy > max_dy:
                continue
            dx = other.x - skier.x
            dist = math.hypot(dx, dy)
            if limited and dist > visibility_range:  # type: ignore[operator]
                continue
            # Sprawdź, czy wolniejszy narciarz znajduje się w pasie jazdy przed nami
            pred_dx = abs((other.x + other.vx * 0.8) - (skier.x + skier.vx * 0.8))
            if abs(dx) > 3.2 and pred_dx > 3.0:
                continue
            other_v = 0.0 if other.crash_recovery_timer > 0.0 else other.v
            if other_v < skier.v:
                margin_d = max(0.0, dy - (c.body_radius + 1.5))
                allowed = other_v + math.sqrt(2.0 * 0.45 * skier.brake_max * margin_d)
                cap = min(cap, allowed)
        return cap

    # ------------------------------------------------------------------
    # Główny krok symulacji
    # ------------------------------------------------------------------
    def step(self) -> None:
        self.simulation_step += 1
        self.sim_time = round(self.simulation_step * self.dt, 6)
        self._maybe_auto_wave()
        self._release_due()

        active = list(self.active_skiers)
        if active:
            for s in active:
                s.step()
            old_positions = {s: s.pos_f for s in active}
            for s in active:
                s.advance()
            self._obstacle_collisions(active, old_positions)
            self._pair_collisions(active, old_positions)
            self._handle_finished()
        elif not self.release_queue and self._clear_since_time is None:
            self._clear_since_time = self.sim_time

        self._record_history()
        if self.record_snapshots and self.simulation_step % self.config.simulation.snapshot_stride == 0:
            self._snapshot()

    def _obstacle_collisions(self, active: List[Skier], old_positions: Dict[Skier, Tuple[float, float]]) -> None:
        c = self.config.collision
        t = self.terrain
        for s in active:
            if s.crash_recovery_timer > 0.0:
                continue
            (x0, y0), (x1, y1) = old_positions[s], s.pos_f
            if math.hypot(x1 - x0, y1 - y0) < 1e-5:
                continue
            for obs in t.obstacles:
                if _segment_point_distance(x0, y0, x1, y1, obs["cx"], obs["cy"]) > obs["radius"]:
                    continue
                hit_speed = s.v
                self.total_obstacle_hits += 1
                self.total_crashes += 1
                s.obstacle_hits += 1
                # Bezpieczne odsunięcie na bok i lekko poniżej środka przeszkody (aby po wstaniu nie wjechać w nią ponownie)
                ny = float(np.clip(obs["cy"] + 0.6, 0.5, t.length - 2.0))
                lb_o, rb_o = t.get_borders_float(ny)
                side = 1.0 if ((x0 >= obs["cx"] and rb_o - obs["cx"] > obs["radius"] + 2.0) or (obs["cx"] - lb_o <= obs["radius"] + 2.0)) else -1.0
                safe = obs["radius"] + 1.2
                nx = float(np.clip(obs["cx"] + side * safe, lb_o + 0.8, rb_o - 0.8))
                self.crash_locations.append((nx, ny))
                self.obstacle_events.append({
                    "step": self.simulation_step,
                    "time_s": self.sim_time,
                    "x": round(nx, 2),
                    "y": round(ny, 2),
                    "skier": s.unique_id,
                    "wave": s.wave,
                    "speed": hit_speed,
                    "obstacle": obs["label"],
                    "fog": t.get_fog_density(nx, ny),
                })
                s.trigger_crash(float(self.rng.integers(c.obstacle_recovery_min, c.obstacle_recovery_max + 1)))
                s.x, s.y = nx, ny
                cell = (int(round(nx)), int(round(ny)))
                if cell != s.pos:
                    self.grid.move_agent(s, cell)
                s.trajectory[-1] = (nx, ny)
                s.speed_history[-1] = 0.0
                break

    def _pair_collisions(self, active: List[Skier], old_positions: Dict[Skier, Tuple[float, float]]) -> None:
        """Ciągła detekcja kolizji i bliskich minięć par narciarzy w przedziale τ ∈ [0, 1]."""
        c = self.config.collision
        dt = self.dt
        contacts: Set[Tuple[int, int]] = set()
        near_contacts: Set[Tuple[int, int]] = set()
        n = len(active)
        if n < 2:
            self._contacts_prev = contacts
            self._near_prev = near_contacts
            return

        p0 = np.array([old_positions[s] for s in active], dtype=float)
        p1 = np.array([s.pos_f for s in active], dtype=float)
        check_r = max(c.contact_distance, c.near_miss_distance)
        lo = np.minimum(p0, p1) - check_r
        hi = np.maximum(p0, p1) + check_r

        for i in range(n):
            s1 = active[i]
            cand = np.where(
                (lo[i + 1:, 0] <= hi[i, 0]) & (hi[i + 1:, 0] >= lo[i, 0])
                & (lo[i + 1:, 1] <= hi[i, 1]) & (hi[i + 1:, 1] >= lo[i, 1])
            )[0] + i + 1
            for j in cand:
                s2 = active[j]
                if s1.crash_recovery_timer > 0.0 and s2.crash_recovery_timer > 0.0:
                    continue
                r0 = p0[i] - p0[j]
                dp = (p1[i] - p0[i]) - (p1[j] - p0[j])
                dp2 = float(dp @ dp)
                dot = float(r0 @ dp)
                t_star = 1.0 if (dp2 < 1e-9 or dot >= 0.0) else min(1.0, max(0.0, -dot / dp2))
                rel = r0 + t_star * dp
                min_dist = float(math.hypot(rel[0], rel[1]))
                if min_dist > check_r:
                    continue

                key = (min(s1.unique_id, s2.unique_id), max(s1.unique_id, s2.unique_id))
                if min_dist <= c.contact_distance:
                    contacts.add(key)
                    if key in self._contacts_prev:
                        continue
                    rel_speed = math.sqrt(dp2) / max(1e-4, dt)
                    cpos = 0.5 * ((p0[i] + t_star * (p1[i] - p0[i])) + (p0[j] + t_star * (p1[j] - p0[j])))
                    cx_f = float(np.clip(cpos[0], 0.0, self.terrain.width - 1.0))
                    cy_f = float(np.clip(cpos[1], 0.0, self.terrain.length - 1.0))
                    cx_i, cy_i = int(round(cx_f)), int(round(cy_f))

                    self.total_collisions += 1
                    self.collision_heatmap[cy_i, cx_i] += 1
                    s1.collisions_count += 1
                    s2.collisions_count += 1

                    fog = self.terrain.get_fog_density(cx_f, cy_f)
                    ice = self.terrain.get_ice_intensity(cx_f, cy_f)
                    crash = False
                    if (max(s1.v, s2.v) >= c.crash_min_speed
                            and rel_speed >= c.crash_min_rel_speed
                            and min_dist <= c.crash_distance):
                        p_crash = min(0.95, c.p_crash_base + c.p_crash_fog_gain * fog + 0.25 * ice)
                        if self.rng.random() < p_crash:
                            crash = True
                            for s in (s1, s2):
                                if s.crash_recovery_timer <= 0.0:
                                    s.trigger_crash(float(self.rng.integers(c.recovery_min, c.recovery_max + 1)))
                            self.total_crashes += 1
                            self.crash_locations.append((cx_f, cy_f))

                    self.collision_events.append({
                        "step": self.simulation_step,
                        "time_s": self.sim_time,
                        "x": round(cx_f, 2),
                        "y": round(cy_f, 2),
                        "skier_a": s1.unique_id,
                        "skier_b": s2.unique_id,
                        "wave_a": s1.wave,
                        "wave_b": s2.wave,
                        "min_dist": round(min_dist, 3),
                        "rel_speed": round(rel_speed, 2),
                        "speed_a": round(s1.v, 2),
                        "speed_b": round(s2.v, 2),
                        "fog": round(fog, 2),
                        "ice": round(ice, 2),
                        "crash": crash,
                    })
                elif min_dist <= c.near_miss_distance:
                    near_contacts.add(key)
                    if key not in self._near_prev and key not in self._contacts_prev:
                        self.total_near_misses += 1
                        s1.near_misses_count += 1
                        s2.near_misses_count += 1

        self._contacts_prev = contacts
        self._near_prev = near_contacts

    def _handle_finished(self) -> None:
        done = [s for s in self.active_skiers if s.is_finished]
        if not done:
            return
        for s in done:
            self.active_skiers.remove(s)
            self.finished_skiers.append(s)
            last_cell = (
                int(np.clip(round(s.x), 0, self.terrain.width - 1)),
                int(np.clip(round(s.y), 0, self.terrain.length - 1)),
            )
            self.grid.remove_agent(s)
            s.pos = last_cell
            if 0 < s.wave <= len(self.waves):
                self.waves[s.wave - 1]["finished"] += 1

        for wv in self.waves:
            if wv["end_step"] is None and wv["released"] == wv["planned"] and wv["finished"] == wv["planned"]:
                self.terrain.commit_pending_degradation()
                wv["end_step"] = self.simulation_step
                wv["end_time"] = self.sim_time
                wv["surface_end"] = self.terrain.degradation_metrics()
                self.last_completed_wave = int(wv["wave"])

        if not self.active_skiers and not self.release_queue:
            self._clear_since_time = self.sim_time

    # ------------------------------------------------------------------
    # Historia telemetryczna i sterowanie na żywo
    # ------------------------------------------------------------------
    def _record_history(self) -> None:
        h = self.history
        deg = self.terrain.degradation_metrics()
        act = [s for s in self.active_skiers if s.crash_recovery_timer <= 0.0]
        h["step"].append(self.simulation_step)
        h["time_s"].append(self.sim_time)
        h["active"].append(len(self.active_skiers))
        h["finished"].append(len(self.finished_skiers))
        h["released"].append(len(self.all_skiers))
        h["mean_v"].append(float(np.mean([s.v for s in act])) if act else float("nan"))
        h["mean_ground_speed"].append(float(np.mean([s.ground_speed_history[-1] for s in act])) if act else float("nan"))
        h["collisions"].append(self.total_collisions)
        h["near_misses"].append(self.total_near_misses)
        h["crashes"].append(self.total_crashes)
        h["obstacle_hits"].append(self.total_obstacle_hits)
        h["iced_area_pct"].append(deg["iced_area_pct"])
        h["mogul_area_pct"].append(deg["mogul_area_pct"])
        h["degraded_area_pct"].append(deg["degraded_area_pct"])
        h["mean_snow"].append(deg["mean_snow"])
        h["wave"].append(self.wave_count)

    def _snapshot(self) -> None:
        self.snapshots.append((self.sim_time, self.terrain.snow.astype(np.float16), self.terrain.ice.astype(np.float16)))

    def groom(self) -> None:
        self.terrain.groom()

    def apply_live_config(self, cfg: SimConfig) -> None:
        cfg = cfg.copy()
        cfg.validate()
        if self.config.degradation.update_mode == "after_wave" and cfg.degradation.update_mode == "continuous":
            self.terrain.commit_pending_degradation()
        cfg.slope = self.config.slope
        cfg.simulation.dt = self.config.simulation.dt  # krok Δt pozostaje stały w ramach trwającego biegu
        self.config = cfg
        self.terrain.deg = cfg.degradation
        self.terrain.setup_fog(cfg.fog)

    @property
    def is_done(self) -> bool:
        return not self.release_queue and not self.active_skiers and not self.more_waves_allowed and self.wave_count > 0

    @property
    def all_finished(self) -> bool:
        return self.is_done

    def run_simulation(self, max_steps: Optional[int] = None) -> None:
        limit = max_steps if max_steps else (self.config.simulation.max_steps or None)
        if self.wave_count == 0 and not self.config.population.auto_waves:
            self.start_wave()
        if self.config.population.auto_waves and self.config.population.max_waves == 0 and limit is None:
            raise ValueError("Nieskończona liczba fal wymaga ustawienia max_waves lub max_steps.")
        while not self.is_done:
            if limit is not None and self.simulation_step >= limit:
                break
            self.step()

    def visibility_info(self) -> float:
        return visibility_for_density(self.config.fog.density, self.config.fog)

    def get_summary_stats(self) -> Dict[str, Any]:
        self.terrain.commit_pending_degradation()
        from skiing_simulation.report import compute_statistics
        return compute_statistics(self)
