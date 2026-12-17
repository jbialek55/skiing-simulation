"""Rozkłady prawdopodobieństwa, kinematyka gładkich łuków i stochastyczna funkcja przejścia.

Zawiera:
- budowę ciągłej siatki sąsiedztwa prędkościowego wokół pozycji narciarza,
- sinusoidalny profil kąta fazowego łuku θ(φ) = ±θ_max · sin(πφ) zapewniający gładkie krzywe S,
- wybór kierunku i długości kolejnego skrętu z pełną świadomością odległości od granic trasy,
- wycentrowany dwuwymiarowy rozkład skośnie normalny (Skew-Normal) jako rozkład bazowy B,
- ważony iloczyn Hadamarda P = B ⊙ M_teren^β_ter ⊙ M_kol^β_kol oraz losowanie przemieszczenia.
"""

from __future__ import annotations

import math
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ndtr

TurnDirection = Literal["left", "right", "down"]

# Pięć wariantów mnożnika czasu trwania łuku (odpowiadających dawnym klasom 1, 3, 5, 7, 9)
TURN_VARIANTS: Tuple[int, ...] = (1, 3, 5, 7, 9)
TURN_PERIOD_FACTORS: Tuple[float, ...] = (0.50, 0.80, 1.00, 1.22, 1.45)


def build_candidate_grid(
    agent_x: float,
    agent_y: float,
    step_dist: float,
    nx_half: int = 12,
    ny_steps: int = 13,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Buduje ciągłą siatkę kandydatów przemieszczenia (DX, DY) oraz pozycji (GX, GY) przed narciarzem.

    Siatka o stałym rozmiarze (ny_steps × (2·nx_half + 1)) skaluje się płynnie z zasięgiem kroku
    d_step = v · Δt, eliminując skokowe zaokrąglenia do pełnych metrów.
    """
    d = max(0.35, float(step_dist))
    dx_1d = np.linspace(-0.92 * d, 0.92 * d, 2 * nx_half + 1)
    dy_1d = np.linspace(0.18 * d, 1.28 * d, ny_steps)
    DX = dx_1d[None, :]
    DY = dy_1d[:, None]
    return DX, DY, agent_x + DX, agent_y + DY


def desired_turn_angle_rad(
    turn_type: TurnDirection,
    phase: float,
    max_angle_deg: float,
    corridor_offset_norm: float,
    corridor_pull_deg: float,
    steepness_widening: float = 1.0,
    asymmetry: float = 0.0,
) -> float:
    """Wyznacza docelowy kąt prowadzenia nart θ [rad] względem linii spadku (θ > 0: w prawo, θ < 0: w lewo).

    phase ∈ [0, 1]: faza bieżącego skrętu; profil sin(π·phase) zeruje kąt na wejściu i wyjściu
    z łuku, gwarantując płynne, bezzałomowe przejście z lewej krawędzi na prawą (krzywa klasy C¹).
    corridor_offset_norm ∈ [-1, 1]: odchylenie narciarza od osi jego własnego korytarza jazdy.
    """
    if turn_type == "down":
        base_deg = 0.0
    else:
        sign = 1.0 if turn_type == "right" else -1.0
        asym_scale = (1.0 + asymmetry) if turn_type == "right" else max(0.5, 1.0 - asymmetry)
        base_deg = sign * max_angle_deg * steepness_widening * asym_scale * math.sin(math.pi * float(np.clip(phase, 0.0, 1.0)))

    # Łagodna siła przywracająca do własnego pasa jazdy (zapobiega odbijaniu się od bandy do bandy)
    restore_deg = -corridor_pull_deg * float(np.clip(corridor_offset_norm, -1.3, 1.3))
    total_deg = float(np.clip(base_deg + restore_deg, -58.0, 58.0))
    return math.radians(total_deg)


def compute_gamma_x(rel_pos: float, gamma_max: float = 3.0) -> float:
    """Płynna skośność γ_x zależna od położenia poprzecznego (0 = lewa granica, 1 = prawa granica)."""
    r = float(np.clip(rel_pos, 0.0, 1.0))
    if r < 0.25:
        return gamma_max * ((0.25 - r) / 0.25) ** 1.3
    if r > 0.75:
        return -gamma_max * ((r - 0.75) / 0.25) ** 1.3
    return 0.0


def sample_turn_direction(
    prev_turn: Optional[TurnDirection],
    free_left: float,
    free_right: float,
    rng: np.random.Generator,
    p_opposite: float = 0.92,
    p_same: float = 0.03,
    p_down_start: float = 0.05,
    safe_margin: float = 5.5,
) -> TurnDirection:
    """Losuje kierunek kolejnego łuku z uwzględnieniem rytmu slalomu ORAZ bliskości granic trasy."""
    # Jeżeli narciarz zbliżył się do jednej z krawędzi, zawsze inicjuje łuk do wnętrza trasy
    if free_left < safe_margin and free_right > free_left + 1.5:
        return "right"
    if free_right < safe_margin and free_left > free_right + 1.5:
        return "left"

    choices: List[TurnDirection] = ["left", "right", "down"]
    if prev_turn in ("left", "right"):
        p_opp = max(0.0, p_opposite)
        p_sm = max(0.0, p_same)
        p_dn = max(0.0, 1.0 - p_opp - p_sm)
        # Dodatkowa redukcja szansy pogłębienia skrętu w stronę bliższej krawędzi
        total_w = max(2.0, free_left + free_right)
        if prev_turn == "right":
            p_sm *= float(np.clip(free_right / (0.5 * total_w), 0.0, 1.0))
            probs = np.array([p_opp, p_sm, p_dn], dtype=float)
        else:
            p_sm *= float(np.clip(free_left / (0.5 * total_w), 0.0, 1.0))
            probs = np.array([p_sm, p_opp, p_dn], dtype=float)
    else:
        l = max(1.0, float(free_left))
        r = max(1.0, float(free_right))
        p_dn = float(np.clip(p_down_start, 0.0, 0.5))
        probs = np.array([(1.0 - p_dn) * l / (l + r), (1.0 - p_dn) * r / (l + r), p_dn], dtype=float)

    s = float(probs.sum())
    probs = probs / s if s > 0 else np.array([0.5, 0.5, 0.0])
    return choices[int(rng.choice(3, p=probs))]


def sample_turn_variant(
    v: float,
    v_max: float,
    rng: np.random.Generator,
    probs: Optional[Sequence[float]] = None,
) -> Tuple[int, float]:
    """Losuje wariant długości łuku (etykieta 1/3/5/7/9 oraz mnożnik czasu trwania łuku)."""
    if probs is not None and len(probs) == 5 and sum(probs) > 0:
        p = np.asarray(probs, dtype=float)
    else:
        ratio = v / max(1.0, v_max)
        if ratio < 0.5:
            p = np.array([0.10, 0.35, 0.35, 0.15, 0.05])
        elif ratio <= 0.8:
            p = np.array([0.05, 0.20, 0.45, 0.20, 0.10])
        else:
            p = np.array([0.02, 0.13, 0.35, 0.30, 0.20])
    p = np.clip(p, 0.0, None)
    p = p / p.sum()
    idx = int(rng.choice(5, p=p))
    return int(TURN_VARIANTS[idx]), float(TURN_PERIOD_FACTORS[idx])


def skewnorm_centered_pdf(x: np.ndarray, a: float, mean: float, scale: float) -> np.ndarray:
    """Wycentrowana gęstość rozkładu Skew-Normal o wartości oczekiwanej równej dokładnie `mean`."""
    sc = max(0.04, float(scale))
    delta = a / math.sqrt(1.0 + a * a)
    mean_shift = sc * math.sqrt(2.0 / math.pi) * delta
    loc = mean - mean_shift
    z = (x - loc) / sc
    return (2.0 / sc) * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) * ndtr(a * z)


def compute_base_distribution_continuous(
    DX: np.ndarray,
    DY: np.ndarray,
    target_dx: float,
    target_dy: float,
    gamma_x: float,
    gamma_y: float,
    sigma_x: float,
    sigma_y: float,
) -> np.ndarray:
    """Oblicza bazowy rozkład intencji B na ciągłej siatce przemieszczeń (DX, DY)."""
    pdf_x = skewnorm_centered_pdf(DX[0, :], gamma_x, target_dx, sigma_x)
    pdf_y = skewnorm_centered_pdf(DY[:, 0], gamma_y, target_dy, sigma_y)
    return np.outer(pdf_y, pdf_x)


def sample_displacement(
    DX: np.ndarray,
    DY: np.ndarray,
    base_dist: np.ndarray,
    env_mask: np.ndarray,
    collision_mask: np.ndarray,
    beta_coll: float,
    beta_env: float,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """Losuje przemieszczenie (dx, dy) [m] z rozkładu P = B ⊙ M_teren^β_ter ⊙ M_kol^β_kol.

    Punkty o env_mask = 0 (poza trasą lub w przeszkodzie) mają bezwzględnie zerowe prawdopodobieństwo.
    W sytuacji ciasnego otoczenia przez innych narciarzy wybierany jest najbezpieczniejszy dozwolony kierunek.
    """
    hard_env = env_mask <= 1e-9
    eff_env = np.power(np.clip(env_mask, 0.0, 1.0), beta_env)
    eff_coll = np.power(np.clip(collision_mask, 0.0, 1.0), beta_coll)

    P = base_dist * eff_env * eff_coll
    P[hard_env] = 0.0

    total = float(P.sum())
    if total <= 1e-14:
        # Tryb awaryjnego omijania: maksymalizuj odstęp kolizyjny przy zachowaniu granic trasy
        safe_score = np.where(hard_env, 0.0, env_mask * np.maximum(collision_mask, 1e-6) ** 2 * (base_dist + 1e-6))
        s2 = float(safe_score.sum())
        if s2 > 0.0:
            P = safe_score / s2
        else:
            valid = np.argwhere(~hard_env)
            if len(valid) == 0:
                return 0.0, float(DY[0, 0])
            # Wybierz dozwolony punkt o największej masce kolizji i najmniejszym odchyleniu
            best = max(valid, key=lambda rc: (float(collision_mask[rc[0], rc[1]]), -abs(float(DX[0, rc[1]]))))
            return float(DX[0, best[1]]), float(DY[best[0], 0])
    else:
        P = P / total

    flat = int(rng.choice(P.size, p=P.ravel()))
    ry, rx = np.unravel_index(flat, P.shape)
    return float(DX[0, rx]), float(DY[ry, 0])
