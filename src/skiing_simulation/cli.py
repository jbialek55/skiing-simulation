"""Interfejs wiersza poleceń (CLI) oraz launcher aplikacji GUI symulatora stoku narciarskiego."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

from skiing_simulation.config import SLOPE_PRESETS, SimConfig, preset_slope
from skiing_simulation.model import SkiModel
from skiing_simulation.report import compute_statistics, format_report_text, save_report
from skiing_simulation.visualizer import SkiVisualizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skiing-simulation",
        description=(
            "Wieloagentowy symulator zjazdów narciarzy na degradującym się stoku 2.5D. "
            "Uruchom bez argumentów lub z flagą --gui, aby otworzyć aplikację okienkową, "
            "albo z flagą --batch (lub parametrami przebiegu), aby wykonać symulację w konsoli."
        ),
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--gui", action="store_true", help="Uruchom aplikację okienkową GUI.")
    mode_grp.add_argument("--batch", "--no-gui", dest="batch", action="store_true",
                          help="Uruchom symulację wsadowo w terminalu (bez okna GUI) i wygeneruj raport.")

    parser.add_argument("--config", type=str, default=None,
                        help="Ścieżka do pliku JSON z konfiguracją parametrów modelu.")
    parser.add_argument("--save-config", type=str, default=None,
                        help="Zapisz wynikową konfigurację do podanego pliku JSON.")
    parser.add_argument("--preset", type=str, choices=list(SLOPE_PRESETS), default=None,
                        help="Wybierz gotowy szablon stoku.")

    # Parametry stoku
    parser.add_argument("--width", type=int, default=None, help="Szerokość obszaru siatki stoku w metrach (domyślnie: 60).")
    parser.add_argument("--length", type=int, default=None, help="Długość stoku w metrach (domyślnie: 350).")
    parser.add_argument("--buffer-r", type=int, default=None, help="Szerokość strefy buforowej przy krawędziach [m] (domyślnie: 3).")
    parser.add_argument("--slope-angle", type=float, default=None,
                        help="Ustaw stały kąt nachylenia stoku [°] na całej długości.")
    parser.add_argument("--features", action=argparse.BooleanOptionalAction, default=None,
                        help="Włącz/wyłącz wszystkie przeszkody i startowe strefy na stoku.")
    parser.add_argument("--initial-surface", action=argparse.BooleanOptionalAction, default=None,
                        help="Włącz/wyłącz startowe plamy lodu i muld (--no-initial-surface = czysty sztruks na starcie).")

    # Parametry fal i populacji
    parser.add_argument("--skiers", type=int, default=None,
                        help="Liczba narciarzy X w jednej fali (domyślnie: 6).")
    parser.add_argument("--waves", type=int, default=None,
                        help="Liczba fal narciarzy do wypuszczenia w trybie wsadowym (domyślnie: 3 w trybie --batch).")
    parser.add_argument("--wave-duration", type=int, default=None,
                        help="Czas wypuszczania jednej fali narciarzy [s] (domyślnie: 20).")
    parser.add_argument("--release-mode", type=str, choices=["uniform", "random", "batches"], default=None,
                        help="Sposób wypuszczania narciarzy w fali.")
    parser.add_argument("--batch-size", type=int, default=None, help="Wielkość partii (dla release-mode=batches).")
    parser.add_argument("--batch-interval", type=int, default=None, help="Odstęp między partiami [s] (dla batches).")

    # Pogoda i degradacja
    parser.add_argument("--fog", type=float, default=None,
                        help="Gęstość mgły 0.0 (brak) – 1.0 (gęsta mgła, widoczność ~4 m).")
    parser.add_argument("--fog-mode", type=str, choices=["global", "top", "bottom", "zone"], default=None,
                        help="Zasięg mgły na stoku.")
    parser.add_argument("--degradation", action=argparse.BooleanOptionalAction, default=None,
                        help="Włącz/wyłącz dynamiczną degradację stoku.")
    parser.add_argument("--degradation-mode", type=str, choices=["continuous", "after_wave"], default=None,
                        help="Moment aktualizacji stoku: continuous (co krok) lub after_wave (po zjeździe fali).")

    # Przebieg i pliki wyjściowe
    parser.add_argument("--seed", type=int, default=None, help="Ziarno generatora losowego (domyślnie: 42).")
    parser.add_argument("--steps", "--max-steps", dest="max_steps", type=int, default=None,
                        help="Limit kroków obliczeniowych symulacji (domyślnie: aż zjadą wszystkie zaplanowane fale).")
    parser.add_argument("--output", type=str, default=None,
                        help="Ścieżka zapisu wykresu diagnostycznego PNG (domyślnie: data/simulation_result.png).")
    parser.add_argument("--report", type=str, default=None,
                        help="Ścieżka zapisu raportu (.md oraz .json, domyślnie: data/simulation_report.md).")
    parser.add_argument("--gif", type=str, default=None,
                        help="Opcjonalna ścieżka do wygenerowania animacji GIF (np. data/simulation_demo.gif).")
    return parser


def apply_args_to_config(args: argparse.Namespace) -> SimConfig:
    cfg = SimConfig.load(args.config) if args.config else SimConfig()

    if args.preset:
        cfg.slope = preset_slope(args.preset)
    if args.width is not None:
        cfg.slope.width = args.width
        for pt in cfg.slope.border_points:
            pt[1] = min(float(pt[1]), max(6.0, float(args.width) - 8.0))
    if args.length is not None:
        cfg.slope.length = args.length
    if args.buffer_r is not None:
        cfg.slope.buffer_r = args.buffer_r
    if args.slope_angle is not None:
        cfg.slope.inclination_points = [[0.0, float(args.slope_angle)], [1.0, float(args.slope_angle)]]
    if args.features is False:
        cfg.slope.obstacles = []
        cfg.slope.ice_patches = []
        cfg.slope.mogul_fields = []
    if args.initial_surface is False:
        cfg.slope.ice_patches = []
        cfg.slope.mogul_fields = []

    if args.skiers is not None:
        cfg.population.skiers_per_wave = args.skiers
    if args.waves is not None:
        cfg.population.max_waves = args.waves
        cfg.population.auto_waves = args.waves > 1
    if args.wave_duration is not None:
        cfg.population.wave_duration = args.wave_duration
    if args.release_mode is not None:
        cfg.population.release_mode = args.release_mode
    if args.batch_size is not None:
        cfg.population.batch_size = args.batch_size
    if args.batch_interval is not None:
        cfg.population.batch_interval = args.batch_interval

    if args.fog is not None:
        cfg.fog.density = args.fog
    if args.fog_mode is not None:
        cfg.fog.mode = args.fog_mode
    if args.degradation is not None:
        cfg.degradation.enabled = args.degradation
    if args.degradation_mode is not None:
        cfg.degradation.update_mode = args.degradation_mode

    if args.seed is not None:
        cfg.simulation.seed = args.seed
    if args.max_steps is not None:
        cfg.simulation.max_steps = args.max_steps

    cfg.validate()
    if args.save_config:
        cfg.save(args.save_config)
    return cfg


def _has_batch_flags(argv: List[str]) -> bool:
    batch_triggers = {
        "--batch", "--no-gui", "--skiers", "--waves", "--steps", "--max-steps",
        "--output", "--report", "--gif", "--fog", "--degradation-mode",
    }
    return any(tok.split("=")[0] in batch_triggers for tok in argv)


def main_gui(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = apply_args_to_config(args)
    from skiing_simulation.gui import launch_gui
    return launch_gui(cfg)


def main(argv: Optional[List[str]] = None) -> int:
    import sys
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    cfg = apply_args_to_config(args)

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.name == "nt")
    want_gui = args.gui or (not args.batch and not _has_batch_flags(raw_argv) and has_display)

    if want_gui:
        from skiing_simulation.gui import launch_gui
        return launch_gui(cfg)

    # W trybie wsadowym bez jawnego limitu fal ustawiamy domyślnie 3 fale (chyba że podano --skiers bez --waves -> 1 fala lub --waves N)
    if cfg.population.auto_waves and cfg.population.max_waves == 0 and cfg.simulation.max_steps == 0:
        cfg.population.max_waves = 1 if (args.skiers is not None and args.waves is None) else 3
        cfg.population.auto_waves = cfg.population.max_waves > 1

    output_png = Path(args.output or "data/simulation_result.png")
    report_path = Path(args.report or "data/simulation_report.md")

    model = SkiModel(cfg, record_snapshots=bool(args.gif))
    waves_planned = cfg.population.max_waves if cfg.population.auto_waves else 1
    print("=" * 78)
    print(f"  Symulacja Zjazdów Narciarskich — stok: {cfg.slope.name}")
    print(f"  Plan: {waves_planned} fal × {cfg.population.skiers_per_wave} narciarzy "
          f"(czas fali: {cfg.population.wave_duration} s, mgła: {cfg.fog.density*100:.0f}%)")
    print("=" * 78)

    model.run_simulation(max_steps=args.max_steps)
    stats = compute_statistics(model)
    print(format_report_text(stats))

    saved_reports = save_report(model, report_path, stats=stats)
    visualizer = SkiVisualizer(model)
    saved_png = visualizer.render_dashboard(output_path=output_png)

    print(f"\nZapisano wykres diagnostyczny: {saved_png}")
    print(f"Zapisano raport Markdown:      {saved_reports['markdown']}")
    print(f"Zapisano pełne dane JSON:      {saved_reports['json']}")

    if args.gif:
        print(f"Generowanie animacji GIF:      {args.gif} ...")
        saved_gif = visualizer.render_animation(output_path=args.gif, fps=10)
        print(f"Zapisano animację GIF:         {saved_gif}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
