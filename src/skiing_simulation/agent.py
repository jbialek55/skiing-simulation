"""Agent narciarza lub snowboardzisty (Skier).

Cykl pojedynczego kroku czasowego Δt (domyślnie 0.25 s), wykonywany synchronicznie w dwóch fazach:
  step()    – DECYZJA: aktualizacja fazy gładkiego łuku θ(φ), budowa ciągłej siatki sąsiedztwa,
              rozkładu bazowego B (Skew-Normal), maski terenu M_teren i antycypacyjnej maski kolizji M_kol,
              losowanie przemieszczenia z iloczynu Hadamarda oraz wygładzenie bezwładnością kierunkową.
  advance() – RUCH: przemieszczenie w przestrzeni ciągłej (x, y) ∈ ℝ², zapis śladu degradacji na siatce 1 m × 1 m
              oraz quasi-fizyczna aktualizacja prędkości (grawitacja, tarcie, opór powietrza, krawędziowanie,
              przyhamowanie przed wolniejszym ruchem, uślizg na lodzie i ograniczenie widoczności we mgle).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from mesa import Agent

from skiing_simulation.distributions import (
    TurnDirection,
    build_candidate_grid,
    compute_base_distribution_continuous,
    compute_gamma_x,
    desired_turn_angle_rad,
    sample_displacement,
    sample_turn_direction,
    sample_turn_variant,
)

if TYPE_CHECKING:
    from skiing_simulation.model import SkiModel

SkillLevel = Literal["beginner", "intermediate", "expert"]
SkiStyle = Literal["plow", "standard", "short_turns", "carving", "snowboard"]


def safe_speed(visibility: float, brake: float, reaction_time: float) -> float:
    """Prędkość bezpieczna wynikająca z warunku zatrzymania w granicach widoczności: v·t_r + v²/(2b) = R."""
    if not math.isfinite(visibility):
        return math.inf
    b = max(0.2, brake)
    return b * (-reaction_time + math.sqrt(reaction_time ** 2 + 2.0 * visibility / b))


class Skier(Agent):
    """Agent reprezentujący narciarza lub snowboardzistę na stoku."""

    def __init__(
        self,
        model: "SkiModel",
        pos_f: Tuple[float, float],
        skill_level: SkillLevel = "intermediate",
        style: SkiStyle = "standard",
        wave: int = 0,
    ) -> None:
        super().__init__(model)
        cfg = model.config
        self.skill_level = skill_level
        self.style = style
        self.wave = wave

        sp = cfg.skills[skill_level]
        st = cfg.styles[style]
        v_max = sp.v_max
        if st.v_max_cap > 0:
            v_max = min(v_max, st.v_max_cap)
        if st.v_max_floor > 0:
            v_max = max(v_max, st.v_max_floor)

        # Drobna indywidualizacja między osobami tej samej klasy (±6%), aby narciarze nie jechali identycznym rytmem
        indiv_v = float(model.rng.normal(1.0, 0.05))
        self.v_max_p = float(np.clip(v_max * indiv_v, 2.5, cfg.physics.v_hard_max))
        self.sigma_base = sp.sigma_base + st.sigma_add
        self.heading_inertia = float(sp.heading_inertia)
        self.ice_aversion = sp.ice_aversion
        self.mogul_aversion = sp.mogul_aversion
        self.fog_risk_factor = sp.fog_risk_factor
        self.skill_factor = sp.skill_factor
        self.speed_control = sp.speed_control
        self.brake_max = sp.brake_max

        self.k_h = st.k_h
        self.max_turn_angle_deg = float(st.max_turn_angle_deg * model.rng.normal(1.0, 0.06))
        self.base_turn_period_s = float(max(0.8, st.turn_period_s * model.rng.normal(1.0, 0.07)))
        self.asymmetry = st.asymmetry
        self.turn_probs = list(st.turn_length_probs) or None
        self.p_zw = cfg.physics.p_zw

        self.x: float = float(pos_f[0])
        self.y: float = float(pos_f[1])
        lb, rb = model.terrain.get_borders_float(self.y)
        self.lane_u: float = float(np.clip((self.x - lb) / max(1.0, rb - lb), 0.14, 0.86))

        self.v = float(min(cfg.population.start_speed, self.v_max_p))
        self.v_max = self.v_max_p
        start_fog = model.terrain.get_fog_density(self.x, self.y)
        if start_fog > 0.05:
            start_vis = model.terrain.get_visibility_range(self.x, self.y)
            self.v_max = self._target_speed(
                model.terrain.get_slope_angle(self.y),
                model.terrain.get_mogul_roughness(self.x, self.y),
                start_fog,
                start_vis,
                traffic_cap=math.inf,
            )
            self.v = min(self.v, self.v_max)

        self.heading_rad: float = 0.0
        self.vx: float = 0.0
        self.vy: float = self.v

        self.is_finished = False
        self.start_step: int = model.simulation_step
        self.start_time: float = model.sim_time
        self.finish_step: Optional[int] = None
        self.finish_time: Optional[float] = None

        # Kolizje i upadki
        self.crash_recovery_timer: float = 0.0
        self.crashes_count: int = 0
        self.collisions_count: int = 0
        self.near_misses_count: int = 0
        self.obstacle_hits: int = 0

        # Czas ekspozycji w sekundach
        self.time_on_ice: float = 0.0
        self.time_on_moguls: float = 0.0
        self.time_in_fog: float = 0.0
        self.ice_slips_count: int = 0
        self.distance: float = 0.0
        self.lateral_distance: float = 0.0

        # Stan bieżącego łuku
        self.current_direction: TurnDirection = "down"
        self.turn_length: int = 5
        self.turn_duration_s: float = self.base_turn_period_s
        self.turn_elapsed_s: float = self.base_turn_period_s + 1.0  # wymusza losowanie łuku na starcie
        self._prev_turn: Optional[TurnDirection] = None
        self._next_pos_f: Optional[Tuple[float, float]] = None

        # Telemetria ciągła
        self.trajectory: List[Tuple[float, float]] = [(self.x, self.y)]
        self.time_history: List[float] = [self.start_time]
        self.speed_history: List[float] = [self.v]
        self.ground_speed_history: List[float] = [self.v]
        self.fog_history: List[float] = [start_fog]
        self.turns_metrics: List[Dict[str, Any]] = []
        self._turn_speeds: List[float] = []
        self._turn_dx: float = 0.0
        self._turn_dy: float = 0.0

    # ------------------------------------------------------------------
    @property
    def pos_f(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def velocity_vec(self) -> Tuple[float, float]:
        if self.crash_recovery_timer > 0:
            return (0.0, 0.0)
        return (self.vx, self.vy)

    @property
    def descent_time(self) -> Optional[float]:
        if self.finish_time is None:
            return None
        return float(self.finish_time - self.start_time)

    def trigger_crash(self, recovery_seconds: float = 8.0) -> None:
        self.crash_recovery_timer = float(recovery_seconds)
        self.crashes_count += 1
        self.v = 0.0
        self.vx = 0.0
        self.vy = 0.0

    # ------------------------------------------------------------------
    # Faza 1 – decyzja o kolejnym punkcie trajektorii
    # ------------------------------------------------------------------
    def step(self) -> None:
        if self.is_finished:
            return
        if self.crash_recovery_timer > 0.0:
            self._next_pos_f = (self.x, self.y)
            return

        m = self.model
        cfg = m.config
        dt = cfg.simulation.dt
        beh = cfg.behavior
        terrain = m.terrain
        rng = m.rng

        x, y = self.x, self.y
        current_fog = terrain.get_fog_density(x, y)
        visibility = terrain.get_visibility_range(x, y)
        current_ice = terrain.get_ice_intensity(x, y)
        current_moguls = terrain.get_mogul_roughness(x, y)
        left_b, right_b = terrain.get_borders_float(y)
        trail_w = max(4.0, right_b - left_b)
        free_left = max(0.0, x - left_b)
        free_right = max(0.0, right_b - x)

        # 1. Inicjacja kolejnego łuku po zakończeniu poprzedniego (lub awaryjnie blisko krawędzi)
        near_left_wall = self.current_direction == "left" and free_left < terrain.r + 1.4
        near_right_wall = self.current_direction == "right" and free_right < terrain.r + 1.4
        if self.turn_elapsed_s >= self.turn_duration_s or near_left_wall or near_right_wall:
            self._finalize_turn_metric()
            safe_margin = max(terrain.r + 2.2, min(7.5, 0.18 * trail_w))
            self.current_direction = sample_turn_direction(
                self._prev_turn,
                free_left,
                free_right,
                rng,
                p_opposite=beh.p_turn_opposite,
                p_same=beh.p_turn_same,
                p_down_start=beh.p_down_start,
                safe_margin=safe_margin,
            )
            variant, factor = sample_turn_variant(self.v, self.v_max, rng, self.turn_probs)
            if current_moguls > beh.mogul_short_threshold and variant > beh.mogul_max_turn and self.style != "plow":
                variant = self._clip_variant(beh.mogul_max_turn)
                factor = min(factor, 0.72)
            if current_fog > cfg.fog.long_turn_threshold and self.skill_level != "expert" and variant > cfg.fog.long_turn_limit:
                variant = self._clip_variant(cfg.fog.long_turn_limit)
                factor = min(factor, 0.90)

            self.turn_length = variant
            if self.current_direction == "down":
                self.turn_duration_s = max(dt, 0.45 * self.base_turn_period_s)
            else:
                self.turn_duration_s = max(2.0 * dt, factor * self.base_turn_period_s)
                self._prev_turn = self.current_direction
            self.turn_elapsed_s = 0.0

        # 2. Docelowy kąt prowadzenia nart w bieżącej fazie łuku φ ∈ [0, 1]
        phase = min(1.0, (self.turn_elapsed_s + 0.5 * dt) / max(dt, self.turn_duration_s))
        lane_x = left_b + self.lane_u * trail_w
        corridor_offset = (x - lane_x) / max(3.0, 0.30 * trail_w)
        slope_angle = terrain.get_slope_angle(y)
        # Na bardziej stromym odcinku narciarze lekko poszerzają kąt łuku, by kontrolować prędkość
        steep_widen = float(np.clip(0.88 + 0.012 * (slope_angle - 15.0), 0.80, 1.22))

        theta_des = desired_turn_angle_rad(
            turn_type=self.current_direction,
            phase=phase,
            max_angle_deg=self.max_turn_angle_deg,
            corridor_offset_norm=corridor_offset,
            corridor_pull_deg=beh.corridor_pull_deg,
            steepness_widening=steep_widen,
            asymmetry=self.asymmetry,
        )

        # Na lodzie łuk „ucieka” w stronę linii spadku (mniejszy kąt poprzeczny, większy ześlizg w dół)
        if current_ice > beh.ice_pull_threshold:
            theta_des *= max(0.15, 1.0 - beh.ice_pull * current_ice)

        step_dist = max(0.35, self.v * dt)
        DX, DY, GX, GY = build_candidate_grid(x, y, step_dist)

        target_dx = step_dist * math.sin(theta_des)
        target_dy = step_dist * math.cos(theta_des)
        if current_ice > beh.ice_pull_threshold:
            target_dy = min(float(DY[-1, 0]), target_dy * (1.0 + beh.ice_mu_y_gain * current_ice * 0.35))

        # Skala rozrzutu skalowana z √Δt (proces dyfuzji w czasie ciągłym)
        sqrt_dt = math.sqrt(dt)
        sigma = (self.sigma_base + cfg.fog.sigma_gain * current_fog) * sqrt_dt
        if current_ice > beh.ice_pull_threshold:
            sigma += beh.ice_sigma_add * current_ice * sqrt_dt

        rel_pos = (x - left_b) / trail_w
        gamma_x = compute_gamma_x(rel_pos, beh.gamma_max)
        B = compute_base_distribution_continuous(
            DX, DY, target_dx, target_dy,
            gamma_x=gamma_x, gamma_y=beh.gamma_y,
            sigma_x=sigma, sigma_y=sigma,
        )

        # 3. Maski środowiska oraz antycypacyjna maska kolizji
        # We mgle efektywny dystans reakcji jest pomniejszony o drogę przebytą w czasie reakcji t_r
        if current_fog > 0.0:
            react_lag = 0.50 * self.v * cfg.fog.reaction_time * (current_fog ** 1.4)
            eff_vis: Optional[float] = max(2.2, visibility - react_lag)
        else:
            eff_vis = None

        M_env = terrain.evaluate_env_mask(
            x, y, GX, GY,
            ice_aversion=self.ice_aversion,
            mogul_aversion=self.mogul_aversion,
            visibility_range=eff_vis,
            fog_density=current_fog,
            contrast_loss=cfg.fog.contrast_loss,
        )
        ice_grip = max(0.15, 1.0 - cfg.physics.ice_grip_loss * current_ice)
        M_coll = m.evaluate_collision_mask(
            x, y, DX, DY, dt, self, visibility_range=eff_vis, grip=ice_grip, fog_density=current_fog
        )

        # 4. Wykładniki sterowności β (na lodzie spadek przyczepności osłabia również zdolność ominięcia!)
        ratio = self.v / max(1.0, self.v_max_p)
        s_eff = self.skill_factor * (0.30 + 0.70 * ice_grip)
        beta_coll = float(np.clip(s_eff * (beh.beta_coll_a - beh.beta_coll_b * ratio), beh.beta_coll_min * ice_grip, beh.beta_coll_max))
        beta_env = float(np.clip(s_eff * (beh.beta_env_a - beh.beta_env_b * ratio), beh.beta_env_min, beh.beta_env_max))

        raw_dx, raw_dy = sample_displacement(DX, DY, B, M_env, M_coll, beta_coll, beta_env, rng)

        # 5. Bezwładność kierunkowa (gładkie krzywe C¹; gdy w przednim stożku jest przeszkoda lub osoba – zwinny unik)
        raw_angle = math.atan2(raw_dx, max(1e-4, raw_dy))
        raw_len = math.hypot(raw_dx, raw_dy)
        mid_c = M_coll.shape[1] // 2
        cone_coll = float(M_coll[:, max(0, mid_c - 4): min(M_coll.shape[1], mid_c + 5)].min())
        cone_env = float(M_env[:, max(0, mid_c - 4): min(M_env.shape[1], mid_c + 5)].min())
        need_dodge = (cone_coll < 0.65) or (cone_env < 0.65)
        agility = (0.18 + 0.65 * (1.0 - ice_grip)) if need_dodge else 1.0
        base_inertia = self.heading_inertia + 0.18 * (1.0 - ice_grip)
        inertia = float(np.clip(base_inertia * agility, 0.0, 0.93))
        smooth_angle = inertia * self.heading_rad + (1.0 - inertia) * raw_angle

        cand_x = x + raw_len * math.sin(smooth_angle)
        cand_y = min(float(terrain.length - 1), y + max(0.08, raw_len * math.cos(smooth_angle)))

        # Wygładzenie nie może przeciąć granic ani WIDOCZNEJ przeszkody (o ile lód nie odebrał kontroli)
        hits_visible_obs = False
        if current_ice < 0.65:
            sdx, sdy = cand_x - x, cand_y - y
            s2 = max(1e-9, sdx * sdx + sdy * sdy)
            for obs in terrain.obstacles:
                d_to_obs = math.hypot(x - obs["cx"], y - obs["cy"]) - obs["radius"]
                if eff_vis is None or d_to_obs <= eff_vis:
                    ts = max(0.0, min(1.0, ((obs["cx"] - x) * sdx + (obs["cy"] - y) * sdy) / s2))
                    if math.hypot(x + ts * sdx - obs["cx"], y + ts * sdy - obs["cy"]) <= obs["radius"] + 0.35:
                        hits_visible_obs = True
                        break
        if hits_visible_obs or not terrain.is_inside_borders(cand_x, cand_y):
            cand_x = float(np.clip(x + raw_dx, 0.0, terrain.width - 1.0))
            cand_y = float(min(terrain.length - 1.0, y + max(0.08, raw_dy)))
            if not terrain.is_inside_borders(cand_x, cand_y):
                lb_c, rb_c = terrain.get_borders_float(cand_y)
                cand_x = float(np.clip(cand_x, lb_c + 1.0, rb_c - 1.0))

        # Jeśli maska ominęła przeszkodę/osobę, płynnie adaptuj środek korytarza narciarza do nowej linii
        if abs(raw_angle - theta_des) > math.radians(6.0):
            lb_n, rb_n = terrain.get_borders_float(cand_y)
            u_now = (cand_x - lb_n) / max(4.0, rb_n - lb_n)
            self.lane_u = float(np.clip(0.85 * self.lane_u + 0.15 * u_now, 0.12, 0.88))

        self._next_pos_f = (cand_x, cand_y)

    @staticmethod
    def _clip_variant(limit: int) -> int:
        allowed = [1, 3, 5, 7, 9]
        return max(l for l in allowed if l <= max(1, limit))

    # ------------------------------------------------------------------
    # Faza 2 – wykonanie ruchu, degradacja nawierzchni i fizyka prędkości
    # ------------------------------------------------------------------
    def advance(self) -> None:
        if self.is_finished or self._next_pos_f is None:
            return
        m = self.model
        dt = m.config.simulation.dt
        terrain = m.terrain
        old_x, old_y = self.x, self.y

        if self.crash_recovery_timer > 0.0:
            self.crash_recovery_timer = max(0.0, self.crash_recovery_timer - dt)
            if self.crash_recovery_timer <= 0.0:
                self.v = m.config.physics.restart_speed
                self.vx = 0.0
                self.vy = self.v
            self._record(old_x, old_y, 0.0, speed=0.0 if self.crash_recovery_timer > 0.0 else self.v, dt=dt)
            return

        new_x, new_y = self._next_pos_f
        dx = new_x - old_x
        dy = new_y - old_y
        ds = math.hypot(dx, dy)

        self.x, self.y = new_x, new_y
        grid_cell = (int(np.clip(round(new_x), 0, terrain.width - 1)), int(np.clip(round(new_y), 0, terrain.length - 1)))
        if grid_cell != self.pos:
            m.grid.move_agent(self, grid_cell)

        if ds > 1e-5:
            self.heading_rad = math.atan2(dx, max(1e-4, dy))

        if m.config.degradation.enabled:
            terrain.record_skier_action(old_x, old_y, new_x, new_y, self.v, self.current_direction)

        ice = terrain.get_ice_intensity(new_x, new_y)
        moguls = terrain.get_mogul_roughness(new_x, new_y)
        fog = terrain.get_fog_density(new_x, new_y)
        vis = terrain.get_visibility_range(new_x, new_y)
        angle = 0.5 * (terrain.get_slope_angle(old_y) + terrain.get_slope_angle(new_y))

        if ice > 0.25:
            self.time_on_ice += dt
        if moguls > 0.15:
            self.time_on_moguls += dt
        if fog > 0.10:
            self.time_in_fog += dt

        eff_vis_tr = max(2.2, vis - 0.50 * self.v * m.config.fog.reaction_time * (fog ** 1.4)) if fog > 0.0 else None
        traffic_cap = m.traffic_speed_cap(self, visibility_range=eff_vis_tr)
        self.v = self._update_speed(dx, dy, ds, dt, angle, ice, moguls, fog, vis, traffic_cap)
        self.vx = self.v * math.sin(self.heading_rad)
        self.vy = self.v * math.cos(self.heading_rad)

        self.distance += ds
        self.lateral_distance += abs(dx)
        self._turn_speeds.append(self.v)
        self._turn_dx += abs(dx)
        self._turn_dy += max(0.0, dy)
        self.turn_elapsed_s += dt
        self._record(new_x, new_y, ds, speed=self.v, dt=dt)

        if new_y >= terrain.length - 1.0 - 1e-3:
            self.is_finished = True
            self.finish_step = m.simulation_step
            self.finish_time = m.sim_time
            self._finalize_turn_metric()

    def _update_speed(
        self,
        dx: float,
        dy: float,
        ds: float,
        dt: float,
        angle_deg: float,
        ice: float,
        moguls: float,
        fog: float,
        vis: float,
        traffic_cap: float,
    ) -> float:
        """Fizyczna aktualizacja prędkości z krokiem Δt."""
        cfg = self.model.config
        ph = cfg.physics
        rng = self.model.rng
        a = math.radians(angle_deg)
        fall_frac = (max(0.0, dy) / ds) if ds > 1e-5 else 1.0
        mu = ph.mu_snow * (1.0 - ice) + ph.mu_ice * ice + ph.mu_moguls * moguls
        acc = ph.g * math.sin(a) * fall_frac - mu * ph.g * math.cos(a) - ph.air_drag * self.v * self.v
        grip = max(0.0, 1.0 - ph.ice_grip_loss * ice)

        v_new = self.v + acc * dt
        v_new -= self.k_h * grip * (abs(dx) / max(0.25, dy)) * dt

        # Prawdopodobieństwo uślizgu na lodzie przeliczone na krok Δt
        if ice > ph.ice_slip_threshold and rng.random() < (1.0 - (1.0 - ph.ice_slip_prob * ice) ** dt):
            self.ice_slips_count += 1
            v_new += ph.ice_slip_boost * math.sqrt(dt)

        self.v_max = self._target_speed(angle_deg, moguls, fog, vis, traffic_cap)
        if v_new > self.v_max:
            ctrl_rate = 1.0 - (1.0 - self.speed_control) ** dt
            reduction = min(ctrl_rate * (v_new - self.v_max), self.brake_max * dt) * grip
            v_new -= reduction

        p_zw_sec = min(0.90, self.p_zw + cfg.fog.p_zw_gain * fog)
        if rng.random() < (1.0 - (1.0 - p_zw_sec) ** dt):
            v_new -= ph.p_zw_drop * grip

        return float(np.clip(v_new, ph.v_min, ph.v_hard_max))

    def _target_speed(
        self, angle_deg: float, moguls: float, fog: float, vis: float, traffic_cap: float = math.inf
    ) -> float:
        ph = self.model.config.physics
        factor = 1.0
        for thr, f in zip(ph.caution_angles_deg, ph.caution_factors):
            if angle_deg >= thr:
                factor = f
        target = factor * self.v_max_p
        if moguls > ph.mogul_cap_threshold:
            target = min(target, ph.mogul_cap_base + ph.mogul_cap_span * (1.0 - moguls))
        if fog > 0.05:
            v_safe = safe_speed(vis, self.brake_max, self.model.config.fog.reaction_time)
            target = min(target, max(2.5, self.fog_risk_factor * v_safe))
        if math.isfinite(traffic_cap):
            target = min(target, max(ph.v_min, traffic_cap))
        return float(target)

    # ------------------------------------------------------------------
    def _record(self, x: float, y: float, ds: float, speed: float, dt: float) -> None:
        self.trajectory.append((float(x), float(y)))
        self.time_history.append(self.model.sim_time)
        self.speed_history.append(float(speed))
        self.ground_speed_history.append(float(ds / max(1e-6, dt)))
        self.fog_history.append(self.model.terrain.get_fog_density(x, y))

    def _finalize_turn_metric(self) -> None:
        if not self._turn_speeds or self._turn_dy < 0.5:
            self._turn_speeds = []
            self._turn_dx = 0.0
            self._turn_dy = 0.0
            return
        dy = max(0.5, self._turn_dy)
        x, y = self.x, self.y
        self.turns_metrics.append({
            "direction": self.current_direction,
            "style": self.style,
            "skill_level": self.skill_level,
            "length_steps": self.turn_length,
            "length_meters": float(math.hypot(self._turn_dx, self._turn_dy)),
            "avg_speed": float(np.mean(self._turn_speeds)),
            "dx_dy_ratio": float(self._turn_dx) / float(dy),
            "slope_inclination": self.model.terrain.get_slope_inclination(x, y),
            "slope_angle_deg": self.model.terrain.get_slope_angle(y),
            "end_y": float(y),
        })
        self._turn_speeds = []
        self._turn_dx = 0.0
        self._turn_dy = 0.0
