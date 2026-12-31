"""Konfiguracja modelu – jedno źródło prawdy dla wszystkich parametrów symulacji.

Każdy parametr jest polem dataclass z metadanymi:
  label   – czytelna polska nazwa (używana w interfejsie GUI oraz w dokumentacji README),
  unit    – jednostka fizyczna,
  min/max – dopuszczalny zakres wartości (walidowany w GUI oraz przy odczycie plików JSON),
  help    – dokładny opis roli i działania parametru w modelu.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

SKILLS: Tuple[str, ...] = ("beginner", "intermediate", "expert")
STYLES: Tuple[str, ...] = ("plow", "standard", "short_turns", "carving", "snowboard")

SKILL_LABELS: Dict[str, str] = {
    "beginner": "Początkujący",
    "intermediate": "Średniozaawansowany",
    "expert": "Ekspert",
}
STYLE_LABELS: Dict[str, str] = {
    "plow": "Pług",
    "standard": "Standard",
    "short_turns": "Śmig",
    "carving": "Carving",
    "snowboard": "Snowboard",
}


def param(
    default: Any = None,
    label: str = "",
    *,
    unit: str = "",
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    help: str = "",
    choices: Optional[List[str]] = None,
    kind: Optional[str] = None,
    factory: Any = None,
    columns: Optional[List[str]] = None,
) -> Any:
    """Tworzy pole dataclass z pełnymi metadanymi parametru."""
    md = {
        "label": label,
        "unit": unit,
        "min": lo,
        "max": hi,
        "help": help,
        "choices": choices,
        "kind": kind,
        "columns": columns,
    }
    if factory is not None:
        return field(default_factory=factory, metadata=md)
    return field(default=default, metadata=md)


# ---------------------------------------------------------------------------
# Geometria stoku
# ---------------------------------------------------------------------------


def _kasprowy_border_points() -> List[List[float]]:
    """Punkty kontrolne falistego korytarza alpejskiego."""
    pts = []
    for i in range(21):
        p = i / 20.0
        half_width = 14.0 + 3.0 * math.cos(2.0 * math.pi * p) + 1.5 * math.sin(math.pi * p)
        curvature = 2.5 * math.sin(3.0 * math.pi * p)
        pts.append([round(p, 3), round(2.0 * half_width, 2), round(curvature, 2)])
    return pts


@dataclass
class SlopeConfig:
    """Geometria stoku: wymiary, kształt krawędzi, profil nachylenia oraz przeszkody."""

    name: str = param(
        "Szeroki czysty stok (domyślny)",
        "Nazwa stoku",
        kind="str",
        help="Opisowa nazwa konfiguracji stoku wyświetlana w interfejsie oraz w raporcie końcowym.",
    )
    length: int = param(
        350,
        "Długość stoku",
        unit="m",
        lo=80,
        hi=2000,
        help="Długość trasy wzdłuż linii spadku (liczba wierszy siatki 1 m × 1 m). Linia mety leży na końcu stoku.",
    )
    width: int = param(
        60,
        "Szerokość obszaru siatki",
        unit="m",
        lo=16,
        hi=200,
        help="Całkowita szerokość siatki symulacji w metrach. Szerokość samej trasy zjazdowej określa profil krawędzi.",
    )
    buffer_r: int = param(
        3,
        "Szerokość strefy buforowej",
        unit="m",
        lo=1,
        hi=12,
        help="Szerokość pasa ostrzegawczego przy krawędziach trasy i przeszkodach, w którym dostępność p_c = d/r maleje do zera.",
    )
    base_altitude: float = param(
        1950.0,
        "Wysokość startu",
        unit="m n.p.m.",
        lo=0.0,
        hi=5000.0,
        help="Wysokość bezwzględna górnej krawędzi stoku służąca do wyznaczenia profilu wysokościowego h(y).",
    )
    start_zone_depth: int = param(
        10,
        "Głębokość strefy startowej",
        unit="m",
        lo=3,
        hi=60,
        help="Zakres początkowych metrów stoku, w którym pojawiają się nowo wypuszczani narciarze.",
    )
    border_smooth: bool = param(
        True,
        "Gładka interpolacja krawędzi",
        help="Gdy włączone, granice trasy między punktami kontrolnymi są gładko interpolowane metodą PCHIP; w przeciwnym razie liniowo.",
    )
    edge_noise_amp: float = param(
        0.0,
        "Nieregularność krawędzi",
        unit="m",
        lo=0.0,
        hi=6.0,
        help="Amplituda naturalnego pofalowania bocznych granic trasy (0 oznacza idealnie gładką granicę).",
    )
    edge_noise_wavelength: float = param(
        35.0,
        "Długość fali nieregularności",
        unit="m",
        lo=5.0,
        hi=300.0,
        help="Okres przestrzenny pofalowania krawędzi trasy – mniejsza wartość daje bardziej poszarpany brzeg.",
    )
    border_points: List[List[float]] = param(
        kind="points",
        factory=lambda: [[0.0, 48.0, 0.0], [0.5, 48.0, 0.0], [1.0, 48.0, 0.0]],
        label="Profil szerokości trasy",
        columns=["pozycja (0–1)", "szerokość [m]", "przesunięcie środka [m]"],
        help="Punkty kontrolne granic trasy: pozycja wzdłuż stoku (0 = start, 1 = meta), szerokość korytarza w metrach "
             "oraz przesunięcie osi trasy względem środka siatki. Mniejsza szerokość tworzy wąskie gardło.",
    )
    left_border_points: List[List[float]] = param(
        kind="points",
        factory=list,
        label="Niezależne punkty lewej krawędzi",
        columns=["pozycja (0–1)", "x_lewa [m]"],
        help="Opcjonalne niezależne punkty kontrolne lewej granicy trasy (do niesymetrycznego kształtowania krawędzi).",
    )
    right_border_points: List[List[float]] = param(
        kind="points",
        factory=list,
        label="Niezależne punkty prawej krawędzi",
        columns=["pozycja (0–1)", "x_prawa [m]"],
        help="Opcjonalne niezależne punkty kontrolne prawej granicy trasy (do niesymetrycznego kształtowania krawędzi).",
    )
    inclination_points: List[List[float]] = param(
        kind="points",
        factory=lambda: [[0.0, 19.5], [0.5, 18.0], [1.0, 15.0]],
        label="Profil nachylenia stoku",
        columns=["pozycja (0–1)", "kąt [°]"],
        help="Punkty kontrolne kąta nachylenia stoku w stopniach (interpolacja liniowa). Spadek wysokości na 1 m wynosi tan(kąt).",
    )
    obstacles: List[Dict[str, Any]] = param(
        kind="objects",
        factory=list,
        label="Przeszkody stałe",
        columns=["x", "y", "r", "label"],
        help="Okrągłe przeszkody stałe na stoku (słupy wyciągu, armatki śnieżne, drzewa): środek (x, y) [m], promień r [m], opis.",
    )
    ice_patches: List[Dict[str, Any]] = param(
        kind="objects",
        factory=list,
        label="Startowe plamy lodu",
        columns=["x", "y", "rx", "ry", "intensity"],
        help="Eliptyczne strefy oblodzenia istniejące przed pierwszym zjazdem: środek (x, y), półosie (rx, ry) [m], intensywność (0–1).",
    )
    mogul_fields: List[Dict[str, Any]] = param(
        kind="objects",
        factory=list,
        label="Startowe pola muld",
        columns=["x", "y", "rx", "ry", "intensity"],
        help="Eliptyczne pola muld istniejące na starcie symulacji: środek (x, y), półosie (rx, ry) [m], chropowatość (0–1).",
    )


# ---------------------------------------------------------------------------
# Populacja narciarzy i fale
# ---------------------------------------------------------------------------


@dataclass
class PopulationConfig:
    """Liczba narciarzy w fali, czas wypuszczania oraz struktura populacji."""

    skiers_per_wave: int = param(
        6,
        "Liczba narciarzy w fali",
        unit="osób",
        lo=1,
        hi=500,
        help="Liczba narciarzy (X) wypuszczanych na stok w ramach jednej fali.",
    )
    wave_duration: int = param(
        20,
        "Czas wypuszczania fali",
        unit="s",
        lo=0,
        hi=1800,
        help="Okres czasu symulacji, w którym kolejno startuje X narciarzy z danej fali (0 = start jednoczesny).",
    )
    release_mode: str = param(
        "uniform",
        "Tryb wypuszczania narciarzy",
        choices=["uniform", "random", "batches"],
        help="uniform – równe odstępy czasu w oknie fali; random – losowe chwile startu; batches – grupy o stałej liczebności.",
    )
    batch_size: int = param(
        3,
        "Liczebność partii",
        unit="osób",
        lo=1,
        hi=100,
        help="Liczba narciarzy wypuszczanych naraz w trybie partii (release_mode = batches).",
    )
    batch_interval: int = param(
        8,
        "Odstęp między partiami",
        unit="s",
        lo=1,
        hi=600,
        help="Odstęp czasu między kolejnymi grupami w trybie partii (release_mode = batches).",
    )
    auto_waves: bool = param(
        True,
        "Automatyczne kolejne fale",
        help="Gdy aktywne (i nie zaznaczono pauzy po fali w GUI), po zjeździe jednej fali automatycznie rusza następna.",
    )
    wave_trigger: str = param(
        "after_clear",
        "Warunek startu kolejnej fali",
        choices=["after_clear", "interval"],
        help="after_clear – kolejna fala rusza po zjeździe wszystkich narciarzy z poprzedniej fali; interval – w stałym cyklu czasowym.",
    )
    wave_gap: int = param(
        4,
        "Przerwa między falami",
        unit="s",
        lo=0,
        hi=600,
        help="Czas przerwy od opustoszenia stoku do wypuszczenia następnej automatycznej fali.",
    )
    max_waves: int = param(
        0,
        "Limit liczby fal",
        unit="",
        lo=0,
        hi=10000,
        help="Maksymalna liczba fal w przebiegu (0 = bez limitu w trybie interaktywnym).",
    )
    start_speed: float = param(
        4.5,
        "Prędkość początkowa",
        unit="m/s",
        lo=1.0,
        hi=15.0,
        help="Prędkość nadawana narciarzowi w momencie odepchnięcia w strefie startowej.",
    )
    start_clearance: float = param(
        4.5,
        "Bezpieczny odstęp na starcie",
        unit="m",
        lo=1.0,
        hi=15.0,
        help="Minimalna odległość od innych narciarzy wymagana przy wejściu na stok.",
    )
    share_beginner: float = param(
        0.25,
        "Udział początkujących",
        lo=0.0,
        hi=1.0,
        help="Względny udział narciarzy początkujących w populacji (udziały są automatycznie normalizowane).",
    )
    share_intermediate: float = param(
        0.50,
        "Udział średniozaawansowanych",
        lo=0.0,
        hi=1.0,
        help="Względny udział narciarzy średniozaawansowanych w populacji.",
    )
    share_expert: float = param(
        0.25,
        "Udział ekspertów",
        lo=0.0,
        hi=1.0,
        help="Względny udział narciarzy zaawansowanych (ekspertów) w populacji.",
    )
    styles_beginner: Dict[str, float] = param(
        kind="weights",
        factory=lambda: {"plow": 0.70, "snowboard": 0.30},
        label="Style jazdy – początkujący",
        help="Rozkład wag stylów jazdy losowanych wśród narciarzy początkujących.",
    )
    styles_intermediate: Dict[str, float] = param(
        kind="weights",
        factory=lambda: {"standard": 0.45, "short_turns": 0.25, "carving": 0.15, "snowboard": 0.15},
        label="Style jazdy – średniozaawansowani",
        help="Rozkład wag stylów jazdy losowanych wśród narciarzy średniozaawansowanych.",
    )
    styles_expert: Dict[str, float] = param(
        kind="weights",
        factory=lambda: {"carving": 0.50, "short_turns": 0.35, "snowboard": 0.15},
        label="Style jazdy – eksperci",
        help="Rozkład wag stylów jazdy losowanych wśród ekspertów.",
    )


@dataclass
class SkillProfile:
    """Parametry indywidualne zależne od poziomu umiejętności narciarza."""

    v_max: float = param(
        11.5,
        "Prędkość komfortowa v_max",
        unit="m/s",
        lo=2.5,
        hi=32.0,
        help="Docelowa prędkość zjazdu na równym, czystym stoku, powyżej której narciarz aktywnie wytraca prędkość.",
    )
    sigma_base: float = param(
        0.22,
        "Rozrzut prowadzenia nart σ",
        unit="m",
        lo=0.05,
        hi=2.5,
        help="Odchylenie losowe od idealnego łuku skrętu w pojedynczym kroku – mniejsza wartość oznacza czystszy, gładszy ślad.",
    )
    heading_inertia: float = param(
        0.68,
        "Płynność łuku (bezwładność kierunkowa)",
        lo=0.0,
        hi=0.92,
        help="Waga zachowania dotychczasowego wektora kierunku ruchu między krokami – zapewnia gładkie, różniczkowalne krzywe zjazdu.",
    )
    ice_aversion: float = param(
        0.65,
        "Unikanie lodu",
        lo=0.0,
        hi=1.0,
        help="Stopień unikania oblodzonych fragmentów trasy w masce środowiskowej.",
    )
    mogul_aversion: float = param(
        0.55,
        "Unikanie muld",
        lo=0.0,
        hi=1.0,
        help="Stopień unikania zmuldzonych fragmentów trasy w masce środowiskowej.",
    )
    fog_risk_factor: float = param(
        0.95,
        "Skłonność do ryzyka we mgle",
        lo=0.3,
        hi=2.0,
        help="Mnożnik prędkości bezpiecznej we mgle (<1 jazda zachowawcza, >1 jazda szybciej niż pozwala zasięg wzroku).",
    )
    skill_factor: float = param(
        1.0,
        "Współczynnik sterowności",
        lo=0.2,
        hi=3.0,
        help="Skaluje skuteczność reakcji narciarza na maskę kolizji i maskę terenu.",
    )
    speed_control: float = param(
        0.70,
        "Skuteczność kontroli prędkości",
        lo=0.1,
        hi=1.0,
        help="Część nadwyżki prędkości ponad prędkość docelową wytracana w ciągu 1 sekundy na przyczepnym śniegu.",
    )
    brake_max: float = param(
        5.5,
        "Maksymalne opóźnienie hamowania",
        unit="m/s²",
        lo=1.0,
        hi=12.0,
        help="Maksymalna siła hamowania awaryjnego oraz hamowania przed wolniejszym narciarzem.",
    )


def _default_skills() -> Dict[str, SkillProfile]:
    return {
        "beginner": SkillProfile(
            v_max=7.2, sigma_base=0.30, heading_inertia=0.65,
            ice_aversion=0.90, mogul_aversion=0.85, fog_risk_factor=0.75,
            skill_factor=0.85, speed_control=0.78, brake_max=4.5,
        ),
        "intermediate": SkillProfile(
            v_max=11.5, sigma_base=0.20, heading_inertia=0.70,
            ice_aversion=0.65, mogul_aversion=0.55, fog_risk_factor=0.95,
            skill_factor=1.15, speed_control=0.68, brake_max=5.8,
        ),
        "expert": SkillProfile(
            v_max=16.0, sigma_base=0.14, heading_inertia=0.74,
            ice_aversion=0.35, mogul_aversion=0.25, fog_risk_factor=1.35,
            skill_factor=1.45, speed_control=0.58, brake_max=7.0,
        ),
    }


@dataclass
class StyleProfile:
    """Parametry geometryczne i dynamiczne stylu jazdy."""

    k_h: float = param(
        0.80,
        "Współczynnik hamowania skrętem k_h",
        unit="m/s²",
        lo=0.0,
        hi=3.0,
        help="Wytracanie prędkości proporcjonalne do odchylenia bocznego |Δx|/Δy podczas skrętu.",
    )
    max_turn_angle_deg: float = param(
        26.0,
        "Maksymalny kąt wychylenia łuku",
        unit="°",
        lo=5.0,
        hi=55.0,
        help="Szczytowy kąt odchylenia nart od linii spadku w środkowej fazie skrętu – decyduje o szerokości krzywych zjazdowych.",
    )
    turn_period_s: float = param(
        3.0,
        "Średni czas jednego łuku",
        unit="s",
        lo=0.8,
        hi=10.0,
        help="Typowy czas trwania pojedynczego skrętu (od wejścia w łuk do zmiany krawędzi na przeciwną).",
    )
    v_max_cap: float = param(
        0.0,
        "Górny limit prędkości stylu",
        unit="m/s",
        lo=0.0,
        hi=35.0,
        help="Jeżeli > 0, ogranicza prędkość docelową z góry (np. dla jazdy pługiem).",
    )
    v_max_floor: float = param(
        0.0,
        "Dolny limit prędkości stylu",
        unit="m/s",
        lo=0.0,
        hi=35.0,
        help="Jeżeli > 0, podnosi prędkość docelową od dołu (np. dla szybkiej jazdy carvingowej).",
    )
    sigma_add: float = param(
        0.0,
        "Dodatkowy rozrzut toru",
        unit="m",
        lo=0.0,
        hi=1.5,
        help="Dodatkowe odchylenie losowe dodawane do rozrzutu bazowego danego narciarza.",
    )
    asymmetry: float = param(
        0.0,
        "Asymetria skrętu (frontside / backside)",
        lo=0.0,
        hi=0.35,
        help="Względna różnica głębokości skrętu w prawo i w lewo (charakterystyczna dla snowboardu).",
    )
    turn_length_probs: List[float] = param(
        kind="floats",
        factory=list,
        label="Rozkład mnożników długości łuku",
        help="Prawdopodobieństwa wyboru 5 wariantów długości łuku (od krótkiego do bardzo długiego). Puste = dobór wg prędkości.",
    )


def _default_styles() -> Dict[str, StyleProfile]:
    return {
        "plow": StyleProfile(
            k_h=1.25, max_turn_angle_deg=17.0, turn_period_s=3.0, v_max_cap=6.8,
            turn_length_probs=[0.30, 0.45, 0.20, 0.05, 0.00],
        ),
        "standard": StyleProfile(
            k_h=0.80, max_turn_angle_deg=26.0, turn_period_s=3.1,
        ),
        "short_turns": StyleProfile(
            k_h=0.95, max_turn_angle_deg=22.0, turn_period_s=1.8,
            turn_length_probs=[0.25, 0.55, 0.15, 0.05, 0.00],
        ),
        "carving": StyleProfile(
            k_h=0.45, max_turn_angle_deg=34.0, turn_period_s=4.0, v_max_floor=13.5,
            turn_length_probs=[0.00, 0.10, 0.30, 0.40, 0.20],
        ),
        "snowboard": StyleProfile(
            k_h=0.75, max_turn_angle_deg=28.0, turn_period_s=3.5, sigma_add=0.04, asymmetry=0.08,
            turn_length_probs=[0.05, 0.20, 0.40, 0.25, 0.10],
        ),
    }


# ---------------------------------------------------------------------------
# Fizyka ruchu, mgła, degradacja, kolizje, decyzje
# ---------------------------------------------------------------------------


@dataclass
class PhysicsConfig:
    """Parametry fizyki ruchu narciarza wzdłuż stoku."""

    g: float = param(
        9.81,
        "Przyspieszenie ziemskie g",
        unit="m/s²",
        lo=1.0,
        hi=20.0,
        help="Stała grawitacji napędzająca ruch: a_g = g · sin(α) · (Δy / Δs).",
    )
    mu_snow: float = param(
        0.06,
        "Tarcie o ubity śnieg μ_s",
        lo=0.0,
        hi=0.5,
        help="Współczynnik tarcia ślizgowego nart na równym, ubitym śniegu.",
    )
    mu_ice: float = param(
        0.02,
        "Tarcie o lód μ_i",
        lo=0.0,
        hi=0.5,
        help="Współczynnik tarcia na lodzie (niższy od śniegu – lód zmniejsza opór ślizgu i jednocześnie odbiera krawędź).",
    )
    mu_moguls: float = param(
        0.22,
        "Opór luźnego śniegu i muld μ_m",
        lo=0.0,
        hi=1.0,
        help="Dodatkowy współczynnik oporu proporcjonalny do wysokości odsypów śnieżnych i muld B.",
    )
    air_drag: float = param(
        0.008,
        "Opór aerodynamiczny c",
        unit="1/m",
        lo=0.0,
        hi=0.05,
        help="Współczynnik oporu powietrza a_air = c · v² zależny od sylwetki narciarza.",
    )
    ice_grip_loss: float = param(
        0.82,
        "Utrata przyczepności krawędzi na lodzie",
        lo=0.0,
        hi=1.0,
        help="Określa jak bardzo lód osłabia hamowanie i skręt: przyczepność = 1 − strata · I.",
    )
    ice_slip_threshold: float = param(
        0.35,
        "Próg oblodzenia dla uślizgu",
        lo=0.0,
        hi=1.0,
        help="Stopień oblodzenia I, powyżej którego może nastąpić nagły uślizg krawędzi narty.",
    )
    ice_slip_prob: float = param(
        0.30,
        "Częstość uślizgów na lodzie",
        lo=0.0,
        hi=1.0,
        help="Bazowe prawdopodobieństwo uślizgu na sekundę jazdy po lodzie powyżej progu.",
    )
    ice_slip_boost: float = param(
        1.5,
        "Przyrost prędkości przy uślizgu",
        unit="m/s",
        lo=0.0,
        hi=8.0,
        help="Niezamierzone przyspieszenie ześlizgowe w chwili utraty krawędzi na lodzie.",
    )
    p_zw: float = param(
        0.10,
        "Szansa losowego przyhamowania p_zw",
        lo=0.0,
        hi=1.0,
        help="Prawdopodobieństwo drobnego asekuracyjnego zwolnienia na sekundę jazdy.",
    )
    p_zw_drop: float = param(
        0.5,
        "Wielkość losowego przyhamowania",
        unit="m/s",
        lo=0.0,
        hi=4.0,
        help="Spadek prędkości podczas pojedynczego przyhamowania asekuracyjnego.",
    )
    v_min: float = param(
        1.2,
        "Prędkość minimalna w ruchu",
        unit="m/s",
        lo=0.2,
        hi=5.0,
        help="Minimalna prędkość jadącego narciarza (nie dotyczy postoju po upadku).",
    )
    v_hard_max: float = param(
        32.0,
        "Bezwzględny limit prędkości",
        unit="m/s",
        lo=5.0,
        hi=60.0,
        help="Górne ograniczenie numeryczne prędkości zjazdu.",
    )
    restart_speed: float = param(
        2.2,
        "Prędkość startu po upadku",
        unit="m/s",
        lo=0.5,
        hi=10.0,
        help="Prędkość początkowa, z jaką narciarz wznawia jazdę po podniesieniu się ze stoku.",
    )
    caution_angles_deg: List[float] = param(
        kind="floats",
        factory=lambda: [24.0, 28.0, 32.0],
        label="Progi dużej stromizny",
        unit="°",
        help="Kąty nachylenia stoku, powyżej których narciarze redukują prędkość docelową.",
    )
    caution_factors: List[float] = param(
        kind="floats",
        factory=lambda: [0.92, 0.84, 0.74],
        label="Mnożniki prędkości na stromiźnie",
        help="Współczynniki redukcji prędkości docelowej po przekroczeniu kolejnych progów stromizny.",
    )
    mogul_cap_threshold: float = param(
        0.22,
        "Próg muld ograniczający prędkość",
        lo=0.0,
        hi=1.0,
        help="Poziom zmuldzenia B, powyżej którego narciarz zwalnia ze względu na nierówności.",
    )
    mogul_cap_base: float = param(
        4.0,
        "Minimalny limit prędkości w muldach",
        unit="m/s",
        lo=1.0,
        hi=20.0,
        help="Dolny pułap prędkości w głębokich muldach: limit = baza + zakres · (1 − B).",
    )
    mogul_cap_span: float = param(
        4.0,
        "Zakres limitu prędkości w muldach",
        unit="m/s",
        lo=0.0,
        hi=20.0,
        help="Rozpiętość limitu prędkości w zależności od wysokości muld.",
    )


@dataclass
class FogConfig:
    """Mgła: gęstość, rozkład na stoku oraz wpływ na widoczność, prędkość i skręty."""

    density: float = param(
        0.0,
        "Gęstość mgły F",
        lo=0.0,
        hi=1.0,
        help="Natężenie mgły od 0.0 (pełna przejrzystość powietrza) do 1.0 (bardzo gęsta mgła, widoczność kilku metrów).",
    )
    mode: str = param(
        "global",
        "Rozkład mgły na stoku",
        choices=["global", "top", "zone", "bottom"],
        help="global – cały stok; top – górna część stoku; zone – środkowy pas mgły; bottom – dolna część stoku.",
    )
    zone_start: float = param(
        0.28,
        "Początek strefy mgły",
        lo=0.0,
        hi=1.0,
        help="Względna pozycja początku mgły wzdłuż stoku (0 = start, 1 = meta) dla trybów zone oraz bottom.",
    )
    zone_end: float = param(
        0.65,
        "Koniec strefy mgły",
        lo=0.0,
        hi=1.0,
        help="Względna pozycja końca mgły wzdłuż stoku dla trybów zone oraz top.",
    )
    transition: float = param(
        0.08,
        "Szerokość strefy przejściowej",
        lo=0.0,
        hi=0.5,
        help="Ułamek długości stoku, na którym mgła łagodnie narasta lub zanika.",
    )
    r_min: float = param(
        4.5,
        "Minimalna widoczność we mgle",
        unit="m",
        lo=1.5,
        hi=50.0,
        help="Zasięg wzroku narciarza przy maksymalnej gęstości mgły (F = 1.0).",
    )
    r_clear: float = param(
        180.0,
        "Widoczność przy przejrzystym powietrzu",
        unit="m",
        lo=30.0,
        hi=1000.0,
        help="Zasięg pełnej widoczności przy zanikającej mgle (F → 0).",
    )
    exponent: float = param(
        2.4,
        "Wykładnik spadku widoczności",
        lo=0.5,
        hi=5.0,
        help="Określa jak szybko spada zasięg wzroku wraz ze wzrostem gęstości mgły: R = r_min + (r_clear − r_min)·(1 − F)^k.",
    )
    reaction_time: float = param(
        0.9,
        "Czas reakcji we mgle",
        unit="s",
        lo=0.1,
        hi=3.0,
        help="Czas reakcji uwzględniany przy wyznaczaniu bezpiecznej prędkości zatrzymania w granicach widoczności.",
    )
    sigma_gain: float = param(
        0.35,
        "Wzrost niepewności toru we mgle",
        unit="m",
        lo=0.0,
        hi=3.0,
        help="Dodatkowy rozrzut kierunku jazdy we mgle wynikający z utraty punktów odniesienia.",
    )
    p_zw_gain: float = param(
        0.18,
        "Częstsze przyhamowania we mgle",
        lo=0.0,
        hi=1.0,
        help="Wzrost prawdopodobieństwa asekuracyjnego przyhamowania w gęstej mgle.",
    )
    contrast_loss: float = param(
        0.90,
        "Utrata kontrastu śniegu we mgle",
        lo=0.0,
        hi=1.0,
        help="Stopień pogorszenia dostrzegania plam lodu i muld pod nartami we mgle.",
    )
    long_turn_threshold: float = param(
        0.50,
        "Próg skracania łuków we mgle",
        lo=0.0,
        hi=1.0,
        help="Gęstość mgły, powyżej której ostrożniejsi narciarze przechodzą na krótsze skręty.",
    )
    long_turn_limit: int = param(
        5,
        "Limit długości łuku we mgle",
        unit="etapów",
        lo=1,
        hi=9,
        help="Maksymalny wariant długości łuku wybierany przez nie-ekspertów w gęstej mgle.",
    )


@dataclass
class DegradationConfig:
    """Degradacja stoku: ścieranie śniegu do lodu w miejscu przejazdu i spychanie śniegu pod narty."""

    enabled: bool = param(
        True,
        "Degradacja nawierzchni włączona",
        help="Gdy wyłączone, przejazdy narciarzy nie zmieniają pokrywy śnieżnej ani oblodzenia.",
    )
    update_mode: str = param(
        "continuous",
        "Tryb aktualizacji stoku",
        choices=["continuous", "after_wave"],
        help="continuous – ślady aktualizują stok na bieżąco w każdym kroku; after_wave – aktualizacja następuje po zjeździe całej fali.",
    )
    scrape_rate: float = param(
        0.145,
        "Intensywność ścierania śniegu k_s",
        lo=0.0,
        hi=2.5,
        help="Ilość śniegu zdzierana w osi pojedynczego przejazdu nart – dobrana tak, by degradacja powstawała dopiero po wielu przejazdach.",
    )
    scrape_radius: float = param(
        1.8,
        "Promień pasa ścierania",
        unit="m",
        lo=0.5,
        hi=5.0,
        help="Szerokość strefy ścierania śniegu wokół linii przejazdu narciarza.",
    )
    speed_ref: float = param(
        12.0,
        "Prędkość odniesienia dla zużycia",
        unit="m/s",
        lo=2.0,
        hi=40.0,
        help="Prędkość referencyjna skalująca siłę nacisku nart na podłoże.",
    )
    base_wear: float = param(
        0.25,
        "Zużycie przy jeździe na wprost",
        lo=0.0,
        hi=2.0,
        help="Bazowe ścieranie śniegu wynikające z samego ślizgu nart.",
    )
    edge_wear: float = param(
        0.65,
        "Zużycie przy krawędziowaniu w skręcie",
        lo=0.0,
        hi=2.5,
        help="Dodatkowe zdzieranie i spychanie śniegu proporcjonalne do ostrości skrętu |Δx|/Δy.",
    )
    push_fraction: float = param(
        0.78,
        "Udział śniegu spychanego pod narty",
        lo=0.0,
        hi=1.0,
        help="Część zdartego śniegu przesuwana w dół pod krawędź narty (reszta ulega ubiciu lub rozproszeniu).",
    )
    push_offset: float = param(
        2.1,
        "Odległość spychania pod nartę",
        unit="m",
        lo=0.5,
        hi=8.0,
        help="Przesunięcie odkładanego śniegu prostopadle w dół stoku względem krawędzi śladu narty.",
    )
    push_down: float = param(
        0.8,
        "Opad spychanego śniegu w dół",
        unit="m",
        lo=0.0,
        hi=5.0,
        help="Dodatkowe przesunięcie odsypu śnieżnego zgodnie z kierunkiem spadku stoku.",
    )
    push_radius: float = param(
        1.9,
        "Szerokość odsypu (muldy)",
        unit="m",
        lo=0.5,
        hi=5.0,
        help="Promień strefy, w której gromadzi się śnieg zepchnięty spod nart.",
    )
    ice_threshold: float = param(
        0.78,
        "Próg odsłonięcia lodu S*",
        lo=0.1,
        hi=0.98,
        help="Poziom wytarcia pokrywy śnieżnej S (startowo 1.0), poniżej którego w intensywnie eksploatowanym miejscu wyłania się lód.",
    )
    ice_rate: float = param(
        1.05,
        "Tempo narastania lodu",
        lo=0.0,
        hi=2.5,
        help="Szybkość wyślizgiwania lodu po przekroczeniu progu wytarcia pokrywy śnieżnej.",
    )
    ice_cover_by_snow: float = param(
        1.6,
        "Zasypywanie lodu świeżym odsypem",
        lo=0.0,
        hi=20.0,
        help="Stopień przykrywania istniejącego lodu przez śnieg zepchnięty z wyższych partii skrętu.",
    )
    mogul_threshold: float = param(
        1.09,
        "Próg formowania muld S_m",
        lo=1.01,
        hi=1.80,
        help="Grubość pokrywy śnieżnej S powyżej 1.0, od której wielokrotnie spychany w to samo miejsce śnieg tworzy muldy.",
    )
    pile_full: float = param(
        1.42,
        "Wysokość pełnej muldy",
        lo=1.05,
        hi=4.0,
        help="Grubość pokrywy śnieżnej S odpowiadająca maksymalnej chropowatości muldy (B = 1.0).",
    )
    snow_max: float = param(
        2.4,
        "Maksymalna grubość pokrywy śnieżnej",
        lo=1.1,
        hi=8.0,
        help="Górny limit nagromadzenia zepchniętego śniegu w jednym miejscu.",
    )


@dataclass
class CollisionConfig:
    """Parametry uważnego unikania innych narciarzy oraz detekcji kolizji i upadków."""

    contact_distance: float = param(
        0.80,
        "Promień fizycznej kolizji",
        unit="m",
        lo=0.3,
        hi=3.0,
        help="Minimalna odległość środków dwóch narciarzy oznaczająca faktyczny kontakt fizyczny (kolizję).",
    )
    near_miss_distance: float = param(
        1.85,
        "Promień bliskiego minięcia",
        unit="m",
        lo=0.8,
        hi=5.0,
        help="Odległość rejestrowana w statystykach jako bliskie minięcie bez zderzenia.",
    )
    crash_distance: float = param(
        0.75,
        "Dystans groźnego zderzenia",
        unit="m",
        lo=0.2,
        hi=3.0,
        help="Odległość bezpośredniego uderzenia mogącego zakończyć się upadkiem na stoku.",
    )
    crash_min_speed: float = param(
        7.0,
        "Minimalna prędkość dla upadku",
        unit="m/s",
        lo=0.0,
        hi=30.0,
        help="Prędkość szybszego z uczestników wymagana, aby kolizja mogła spowodować groźny upadek.",
    )
    crash_min_rel_speed: float = param(
        3.8,
        "Minimalna prędkość względna upadku",
        unit="m/s",
        lo=0.0,
        hi=30.0,
        help="Różnica wektorów prędkości dwóch narciarzy wymagana do wystąpienia upadku.",
    )
    p_crash_base: float = param(
        0.15,
        "Bazowa szansa upadku przy zderzeniu",
        lo=0.0,
        hi=1.0,
        help="Prawdopodobieństwo upadku przy groźnym zderzeniu w warunkach dobrej widoczności.",
    )
    p_crash_fog_gain: float = param(
        0.55,
        "Wzrost szansy upadku we mgle",
        lo=0.0,
        hi=1.0,
        help="Dodatkowy wzrost ryzyka upadku we mgle (brak czasu na odruchową amortyzację zderzenia).",
    )
    recovery_min: int = param(
        6,
        "Minimalny czas pozbierania się",
        unit="s",
        lo=1,
        hi=120,
        help="Najkrótszy czas postoju na stoku po upadku w wyniku kolizji.",
    )
    recovery_max: int = param(
        11,
        "Maksymalny czas pozbierania się",
        unit="s",
        lo=1,
        hi=120,
        help="Najdłuższy czas postoju na stoku po upadku w wyniku kolizji.",
    )
    obstacle_recovery_min: int = param(
        8,
        "Minimalny postój po uderzeniu w przeszkodę",
        unit="s",
        lo=1,
        hi=300,
        help="Najkrótszy czas postoju po zderzeniu z przeszkodą stałą.",
    )
    obstacle_recovery_max: int = param(
        14,
        "Maksymalny postój po uderzeniu w przeszkodę",
        unit="s",
        lo=1,
        hi=300,
        help="Najdłuższy czas postoju po zderzeniu z przeszkodą stałą.",
    )
    body_radius: float = param(
        2.1,
        "Twarda strefa osobista narciarza",
        unit="m",
        lo=0.8,
        hi=6.0,
        help="Minimalny dystans bezpieczeństwa, którego uważny narciarz bezwzględnie unika przy widocznym sąsiedzie.",
    )
    prediction_radius: float = param(
        2.4,
        "Strefa przewidywanego toru",
        unit="m",
        lo=0.5,
        hi=7.0,
        help="Promień ochrony wokół przewidywanego położenia innego narciarza podczas wyprzedzania.",
    )
    lookahead_time: float = param(
        2.4,
        "Horyzont antycypacji ruchu",
        unit="s",
        lo=0.5,
        hi=6.0,
        help="Czas wyprzedzenia, na jaki uważny narciarz przewiduje tory innych osób przed sobą.",
    )
    traffic_brake_distance: float = param(
        14.0,
        "Zasięg przyhamowania za wolniejszym",
        unit="m",
        lo=2.0,
        hi=40.0,
        help="Odległość w korytarzu jazdy, poniżej której narciarz jadący z góry dostosowuje prędkość do wolniejszego przed nim.",
    )
    ellipse_long_min: float = param(
        5.0,
        "Minimalna długość strefy komfortu",
        unit="m",
        lo=1.0,
        hi=25.0,
        help="Minimalna półoś podłużna elipsy łagodnego omijania innego narciarza.",
    )
    ellipse_long_gain: float = param(
        1.5,
        "Wydłużenie strefy komfortu z prędkością",
        unit="s",
        lo=0.0,
        hi=5.0,
        help="Współczynnik skalujący długość strefy omijania wraz z prędkością.",
    )
    ellipse_lat_min: float = param(
        3.2,
        "Minimalna szerokość strefy komfortu",
        unit="m",
        lo=1.0,
        hi=12.0,
        help="Minimalna półoś poprzeczna elipsy łagodnego omijania innego narciarza.",
    )
    ellipse_lat_gain: float = param(
        0.45,
        "Poszerzenie strefy komfortu z prędkością",
        unit="s",
        lo=0.0,
        hi=3.0,
        help="Współczynnik skalujący szerokość strefy omijania wraz z prędkością.",
    )
    fallen_radius: float = param(
        2.5,
        "Strefa zakazu wokół leżącego",
        unit="m",
        lo=0.8,
        hi=8.0,
        help="Promień bezwzględnego omijania widocznego narciarza leżącego po upadku.",
    )
    fallen_fade: float = param(
        7.0,
        "Zasięg wczesnego omijania leżącego",
        unit="m",
        lo=2.0,
        hi=20.0,
        help="Odległość, od której nadjeżdżający narciarze zaczynają łagodnie omijać leżącą osobę.",
    )


@dataclass
class BehaviorConfig:
    """Parametry procesu decyzyjnego, rytmu skrętów i wykładników sterowności β."""

    corridor_pull_deg: float = param(
        14.0,
        "Trzymanie własnego korytarza jazdy",
        unit="°",
        lo=0.0,
        hi=35.0,
        help="Siła łagodnego powrotu do osi własnego pasa zjazdu – zapobiega chaotycznemu odbijaniu się od krawędzi do krawędzi.",
    )
    gamma_max: float = param(
        3.0,
        "Odpychanie od granic trasy γ_max",
        lo=0.0,
        hi=15.0,
        help="Skośność rozkładu odpychająca tor jazdy od bliskiej krawędzi stoku.",
    )
    gamma_y: float = param(
        1.5,
        "Skośność podłużna γ_y",
        lo=0.0,
        hi=10.0,
        help="Asymetria rozkładu w osi podłużnej stoku.",
    )
    p_turn_opposite: float = param(
        0.92,
        "Regularność zmiany krawędzi (slalom)",
        lo=0.0,
        hi=1.0,
        help="Prawdopodobieństwo płynnego przejścia w skręt przeciwny po zakończeniu łuku (wysoka wartość = rytmiczne krzywe S).",
    )
    p_turn_same: float = param(
        0.03,
        "Szansa pogłębienia tego samego skrętu",
        lo=0.0,
        hi=1.0,
        help="Prawdopodobieństwo wykonania kolejnego łuku w tę samą stronę (gdy pozwala na to szerokość stoku).",
    )
    p_down_start: float = param(
        0.05,
        "Szansa odcinka prostego między łukami",
        lo=0.0,
        hi=1.0,
        help="Prawdopodobieństwo krótkiego przejazdu w linii spadku przed inicjacją skrętu.",
    )
    ice_pull: float = param(
        0.55,
        "Ześlizg do linii spadku na lodzie",
        lo=0.0,
        hi=1.0,
        help="Stopień prostowania skrętu na oblodzonym śniegu wskutek uciekania krawędzi.",
    )
    ice_pull_threshold: float = param(
        0.30,
        "Próg oblodzenia zaburzający skręt",
        lo=0.0,
        hi=1.0,
        help="Poziom oblodzenia I, powyżej którego narciarz zaczyna tracić precyzję łuku.",
    )
    ice_mu_y_gain: float = param(
        0.35,
        "Wydłużenie ześlizgu w dół na lodzie",
        lo=0.0,
        hi=2.0,
        help="Wzrost składowej ruchu w dół stoku podczas poślizgu na lodzie.",
    )
    ice_sigma_add: float = param(
        0.35,
        "Wzrost rozrzutu toru na lodzie",
        unit="m",
        lo=0.0,
        hi=3.0,
        help="Dodatkowa niestabilność kierunku jazdy na silnie oblodzonej nawierzchni.",
    )
    mogul_short_threshold: float = param(
        0.35,
        "Próg muld wymuszający krótsze skręty",
        lo=0.0,
        hi=1.0,
        help="Chropowatość B, powyżej której narciarze skracają promień i czas skrętu.",
    )
    mogul_max_turn: int = param(
        3,
        "Limit długości łuku w muldach",
        unit="etapów",
        lo=1,
        hi=9,
        help="Maksymalny wariant długości skrętu w strefie głębokich muld.",
    )
    beta_coll_a: float = param(
        1.65,
        "Sterowność unikania kolizji – baza",
        lo=0.1,
        hi=5.0,
        help="Bazowy wykładnik β_kol: wyższa wartość oznacza bardziej zdecydowane omijanie innych narciarzy.",
    )
    beta_coll_b: float = param(
        0.45,
        "Spadek sterowności z prędkością",
        lo=0.0,
        hi=3.0,
        help="Określa jak bardzo duży pęd narciarza utrudnia gwałtowny manewr omijania.",
    )
    beta_coll_min: float = param(
        0.45,
        "Minimalny wykładnik unikania kolizji",
        lo=0.05,
        hi=5.0,
        help="Dolna granica wykładnika β_kol (dodatkowo redukowana na lodzie przy utracie krawędzi).",
    )
    beta_coll_max: float = param(
        2.4,
        "Maksymalny wykładnik unikania kolizji",
        lo=0.2,
        hi=5.0,
        help="Górna granica wykładnika β_kol dla uważnego narciarza.",
    )
    beta_env_a: float = param(
        1.30,
        "Wrażliwość na nawierzchnię – baza",
        lo=0.1,
        hi=5.0,
        help="Bazowy wykładnik β_ter określający siłę reakcji na krawędzie, lód i muldy.",
    )
    beta_env_b: float = param(
        0.45,
        "Spadek wrażliwości na teren z prędkością",
        lo=0.0,
        hi=3.0,
        help="Osłabienie możliwości ominięcia złej nawierzchni przy bardzo dużej prędkości.",
    )
    beta_env_min: float = param(
        0.35,
        "Minimalny wykładnik maski terenu",
        lo=0.05,
        hi=5.0,
        help="Dolna granica wykładnika β_ter.",
    )
    beta_env_max: float = param(
        1.9,
        "Maksymalny wykładnik maski terenu",
        lo=0.2,
        hi=5.0,
        help="Górna granica wykładnika β_ter.",
    )


@dataclass
class SimulationConfig:
    """Parametry numeryczne i sterujące przebiegiem symulacji."""

    dt: float = param(
        0.25,
        "Krok czasowy fizyki Δt",
        unit="s",
        lo=0.1,
        hi=1.0,
        help="Długość pojedynczego kroku obliczeniowego w sekundach (0.25 s zapewnia bardzo gładkie krzywe zjazdowe).",
    )
    seed: int = param(
        42,
        "Ziarno generatora losowego",
        lo=-1,
        hi=2**31 - 1,
        help="Stałe ziarno gwarantuje powtarzalność eksperymentu (−1 oznacza losowe ziarno przy każdym uruchomieniu).",
    )
    max_steps: int = param(
        0,
        "Limit kroków symulacji",
        unit="kroków",
        lo=0,
        hi=10**7,
        help="Maksymalna liczba kroków w trybie wsadowym (0 oznacza bieg aż do zjazdu wszystkich zaplanowanych fal).",
    )
    snapshot_stride: int = param(
        4,
        "Okres zapisu migawek nawierzchni",
        unit="kroków",
        lo=1,
        hi=100,
        help="Co ile kroków zapisywana jest migawka stoku do późniejszego eksportu animacji GIF.",
    )


@dataclass
class SimConfig:
    """Kompletna konfiguracja całego modelu symulacji."""

    slope: SlopeConfig = field(default_factory=SlopeConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    skills: Dict[str, SkillProfile] = field(default_factory=_default_skills)
    styles: Dict[str, StyleProfile] = field(default_factory=_default_styles)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    fog: FogConfig = field(default_factory=FogConfig)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    collision: CollisionConfig = field(default_factory=CollisionConfig)
    behavior: BehaviorConfig = field(default_factory=BehaviorConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)

    # --- serializacja -----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return _to_plain(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimConfig":
        cfg = cls()
        for name in ("slope", "population", "physics", "fog", "degradation", "collision", "behavior", "simulation"):
            if name in data and isinstance(data[name], dict):
                _update_dataclass(getattr(cfg, name), data[name])
        for name, ctor in (("skills", SkillProfile), ("styles", StyleProfile)):
            if name in data and isinstance(data[name], dict):
                target = getattr(cfg, name)
                for key, values in data[name].items():
                    if key not in target:
                        target[key] = ctor()
                    if isinstance(values, dict):
                        _update_dataclass(target[key], values)
        cfg.validate()
        return cfg

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SimConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def copy(self) -> "SimConfig":
        return copy.deepcopy(self)

    # --- walidacja --------------------------------------------------------
    def validate(self) -> List[str]:
        """Przycina wartości do dozwolonych zakresów i zwraca listę ostrzeżeń."""
        warnings: List[str] = []
        for section_name, obj in self.sections():
            warnings.extend(_clamp_dataclass(obj, section_name))
        s = self.slope
        if len(s.border_points) == 0:
            s.border_points = [[0.0, 0.78 * s.width, 0.0], [1.0, 0.78 * s.width, 0.0]]
            warnings.append("Pusty profil szerokości – ustawiono stałą szerokość trasy.")
        if len(s.inclination_points) == 0:
            s.inclination_points = [[0.0, 18.0], [1.0, 18.0]]
            warnings.append("Pusty profil nachylenia – ustawiono stały kąt 18°.")
        for p in s.inclination_points:
            if p[1] < 0.0 or p[1] > 60.0:
                warnings.append(f"Kąt nachylenia {p[1]}° poza zakresem 0–60° – skorygowano.")
                p[1] = float(min(60.0, max(0.0, p[1])))
        for p in s.border_points:
            if p[1] < 4.0:
                warnings.append(f"Szerokość trasy {p[1]} m < 4 m – skorygowano do 4 m.")
                p[1] = 4.0
        if len(self.physics.caution_angles_deg) != len(self.physics.caution_factors):
            n = min(len(self.physics.caution_angles_deg), len(self.physics.caution_factors))
            self.physics.caution_angles_deg = self.physics.caution_angles_deg[:n]
            self.physics.caution_factors = self.physics.caution_factors[:n]
            warnings.append("Wyrównano długość list progów stromizny i mnożników prędkości.")
        for st_name, st in self.styles.items():
            if st.turn_length_probs and (len(st.turn_length_probs) != 5 or sum(st.turn_length_probs) <= 0):
                warnings.append(f"Styl {st_name}: rozkład długości łuku wymaga 5 nieujemnych wag – przywrócono domyślny.")
                st.turn_length_probs = []
        p = self.population
        if p.share_beginner + p.share_intermediate + p.share_expert <= 0:
            p.share_beginner, p.share_intermediate, p.share_expert = 0.25, 0.50, 0.25
            warnings.append("Suma udziałów grup umiejętności wynosiła 0 – przywrócono wartości domyślne.")
        c = self.collision
        if c.recovery_max < c.recovery_min:
            c.recovery_max = c.recovery_min
        if c.obstacle_recovery_max < c.obstacle_recovery_min:
            c.obstacle_recovery_max = c.obstacle_recovery_min
        if c.near_miss_distance < c.contact_distance:
            c.near_miss_distance = c.contact_distance + 0.5
        if self.degradation.pile_full <= self.degradation.mogul_threshold + 0.05:
            self.degradation.pile_full = round(self.degradation.mogul_threshold + 0.25, 2)
        if self.fog.zone_end < self.fog.zone_start:
            self.fog.zone_start, self.fog.zone_end = self.fog.zone_end, self.fog.zone_start
        return warnings

    def sections(self) -> Iterator[Tuple[str, Any]]:
        yield "slope", self.slope
        yield "population", self.population
        for k, v in self.skills.items():
            yield f"skills.{k}", v
        for k, v in self.styles.items():
            yield f"styles.{k}", v
        yield "physics", self.physics
        yield "fog", self.fog
        yield "degradation", self.degradation
        yield "collision", self.collision
        yield "behavior", self.behavior
        yield "simulation", self.simulation


# ---------------------------------------------------------------------------
# Gotowe szablony stoków
# ---------------------------------------------------------------------------


def preset_slope(name: str) -> SlopeConfig:
    """Zwraca gotowy szablon konfiguracji stoku."""
    if name in ("Szeroki czysty stok (domyślny)", "Prosty szeroki stok"):
        return SlopeConfig(name="Szeroki czysty stok (domyślny)")
    if name in ("Alpejski ze słupami wyciągu", "Kasprowy (domyślny)"):
        return SlopeConfig(
            name="Alpejski ze słupami wyciągu",
            length=350,
            width=52,
            border_points=_kasprowy_border_points(),
            inclination_points=[[0.0, 24.5], [0.5, 21.5], [1.0, 15.0]],
            obstacles=[
                {"x": 25.0, "y": 115.0, "r": 1.8, "label": "Słup wyciągu 1"},
                {"x": 27.0, "y": 235.0, "r": 1.8, "label": "Słup wyciągu 2"},
            ],
            ice_patches=[],
            mogul_fields=[],
        )
    if name == "Wąskie gardło":
        return SlopeConfig(
            name="Wąskie gardło",
            length=400,
            width=56,
            border_points=[
                [0.0, 44.0, 0.0],
                [0.32, 44.0, 0.0],
                [0.46, 15.0, 3.0],
                [0.56, 15.0, 3.0],
                [0.70, 44.0, 0.0],
                [1.0, 44.0, 0.0],
            ],
            inclination_points=[[0.0, 19.0], [0.42, 23.0], [0.58, 23.0], [1.0, 15.5]],
            obstacles=[],
            ice_patches=[],
            mogul_fields=[],
        )
    if name == "Stromy z wypłaszczeniem":
        return SlopeConfig(
            name="Stromy z wypłaszczeniem",
            length=450,
            width=56,
            border_points=[[0.0, 40.0, 0.0], [0.5, 44.0, -3.0], [1.0, 46.0, 2.0]],
            inclination_points=[[0.0, 28.0], [0.35, 26.0], [0.55, 13.0], [0.75, 8.0], [1.0, 6.0]],
            edge_noise_amp=1.2,
            edge_noise_wavelength=28.0,
            obstacles=[],
            ice_patches=[],
            mogul_fields=[],
        )
    raise ValueError(f"Nieznany szablon stoku: {name}")


SLOPE_PRESETS: Tuple[str, ...] = (
    "Szeroki czysty stok (domyślny)",
    "Wąskie gardło",
    "Alpejski ze słupami wyciągu",
    "Stromy z wypłaszczeniem",
)


# ---------------------------------------------------------------------------
# Narzędzia pomocnicze i generator tabel dokumentacji
# ---------------------------------------------------------------------------


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def _update_dataclass(obj: Any, data: Dict[str, Any]) -> None:
    by_name = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        f = by_name.get(key)
        if f is None:
            continue
        current = getattr(obj, key)
        if isinstance(current, bool):
            setattr(obj, key, bool(value))
        elif isinstance(current, int) and not isinstance(current, bool):
            setattr(obj, key, int(round(float(value))))
        elif isinstance(current, float):
            setattr(obj, key, float(value))
        else:
            setattr(obj, key, copy.deepcopy(value))


def _clamp_dataclass(obj: Any, section: str) -> List[str]:
    warnings = []
    for f in fields(obj):
        lo, hi = f.metadata.get("min"), f.metadata.get("max")
        val = getattr(obj, f.name)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            choices = f.metadata.get("choices")
            if choices and val not in choices:
                warnings.append(f"{section}.{f.name}: wartość '{val}' spoza {choices} – ustawiono '{choices[0]}'.")
                setattr(obj, f.name, choices[0])
            continue
        new = val
        if lo is not None and val < lo:
            new = lo
        if hi is not None and val > hi:
            new = hi
        if new != val:
            warnings.append(f"{section}.{f.name} = {val} spoza zakresu [{lo}, {hi}] – przycięto do {new}.")
            setattr(obj, f.name, type(val)(new))
    return warnings


def iter_param_specs(obj: Any) -> Iterator[Tuple[str, Any, Dict[str, Any]]]:
    for f in fields(obj):
        yield f.name, getattr(obj, f.name), dict(f.metadata)


def _fmt_default(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, dict):
        return ", ".join(f"{k}={w:g}" for k, w in v.items())
    if isinstance(v, list):
        if v and isinstance(v[0], (list, dict)):
            return f"{len(v)} poz."
        return "[" + ", ".join(f"{x:g}" for x in v) + "]" if v else "(brak)"
    return str(v)


def markdown_param_tables(cfg: Optional[SimConfig] = None) -> str:
    """Generuje kompletne tabele Markdown ze wszystkimi parametrami modelu."""
    cfg = cfg or SimConfig()
    titles = {
        "slope": "Geometria stoku (`slope`)",
        "population": "Populacja i fale narciarzy (`population`)",
        "physics": "Fizyka ruchu (`physics`)",
        "fog": "Mgła i widoczność (`fog`)",
        "degradation": "Degradacja nawierzchni (`degradation`)",
        "collision": "Unikanie i detekcja kolizji (`collision`)",
        "behavior": "Proces decyzyjny i skręty (`behavior`)",
        "simulation": "Parametry numeryczne symulacji (`simulation`)",
    }
    out: List[str] = []
    for key, title in titles.items():
        obj = getattr(cfg, key)
        out.append(f"#### {title}\n")
        out.append("| Parametr | Nazwa | Domyślnie | Zakres | Jednostka | Opis działania |")
        out.append("|---|---|---|---|---|---|")
        for name, value, md in iter_param_specs(obj):
            rng = ""
            if md.get("choices"):
                rng = " / ".join(md["choices"])
            elif md.get("min") is not None:
                rng = f"{md['min']:g} – {md['max']:g}"
            out.append(f"| `{name}` | {md['label']} | {_fmt_default(value)} | {rng} | {md.get('unit') or '—'} | {md['help']} |")
        out.append("")
        if key == "population":
            out.append("#### Profile umiejętności (`skills.<poziom>`)\n")
            names = [n for n, _, _ in iter_param_specs(SkillProfile())]
            out.append("| Parametr | Nazwa | " + " | ".join(SKILL_LABELS[s] for s in SKILLS) + " | Zakres | Jednostka | Opis działania |")
            out.append("|---|---|" + "---|" * len(SKILLS) + "---|---|---|")
            for n in names:
                md = dict(next(f for f in fields(SkillProfile) if f.name == n).metadata)
                vals = " | ".join(_fmt_default(getattr(cfg.skills[s], n)) for s in SKILLS)
                out.append(f"| `{n}` | {md['label']} | {vals} | {md['min']:g} – {md['max']:g} | {md.get('unit') or '—'} | {md['help']} |")
            out.append("")
            out.append("#### Profile stylów jazdy (`styles.<styl>`)\n")
            names = [n for n, _, _ in iter_param_specs(StyleProfile())]
            out.append("| Parametr | Nazwa | " + " | ".join(STYLE_LABELS[s] for s in STYLES) + " | Opis działania |")
            out.append("|---|---|" + "---|" * len(STYLES) + "---|")
            for n in names:
                md = dict(next(f for f in fields(StyleProfile) if f.name == n).metadata)
                vals = " | ".join(_fmt_default(getattr(cfg.styles[s], n)) for s in STYLES)
                out.append(f"| `{n}` | {md['label']} | {vals} | {md['help']} |")
            out.append("")
    return "\n".join(out)
