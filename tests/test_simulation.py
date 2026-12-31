"""Testy jednostkowe i integracyjne modelu symulacji zjazdów narciarzy."""

from __future__ import annotations

import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from skiing_simulation.cli import main as cli_main
from skiing_simulation.config import SLOPE_PRESETS, SimConfig, markdown_param_tables, preset_slope
from skiing_simulation.model import SkiModel
from skiing_simulation.report import compute_statistics, format_report_markdown, format_report_text, save_report
from skiing_simulation.terrain import Slope
from skiing_simulation.visualizer import SkiVisualizer


class TestSkiSimulation(unittest.TestCase):
    def test_config_roundtrip_and_validation(self) -> None:
        cfg = SimConfig()
        # Sprawdzenie nowych parametrów bazowych
        self.assertEqual(cfg.population.skiers_per_wave, 6)
        self.assertEqual(cfg.population.wave_duration, 20)
        self.assertEqual(cfg.fog.density, 0.0)
        self.assertEqual(len(cfg.slope.obstacles), 0)
        self.assertEqual(len(cfg.slope.ice_patches), 0)
        self.assertEqual(len(cfg.slope.mogul_fields), 0)

        cfg.fog.density = 1.8
        warnings = cfg.validate()
        self.assertGreaterEqual(len(warnings), 1)
        self.assertEqual(cfg.fog.density, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.json"
            cfg.save(p)
            loaded = SimConfig.load(p)
            self.assertEqual(loaded.to_dict(), cfg.to_dict())

        tables = markdown_param_tables()
        self.assertIn("`skiers_per_wave`", tables)
        self.assertIn("`heading_inertia`", tables)
        self.assertIn("`max_turn_angle_deg`", tables)

    def test_presets_and_asymmetric_borders(self) -> None:
        for name in SLOPE_PRESETS:
            sc = preset_slope(name)
            slope = Slope(sc)
            self.assertEqual(slope.length, sc.length)
            self.assertEqual(slope.width, sc.width)
            self.assertTrue(np.all(slope.right_f > slope.left_f))

        # Niesymetryczna modyfikacja wyłącznie lewej krawędzi nie zmienia prawej krawędzi
        asym = SimConfig().slope
        asym.left_border_points = [[0.0, 6.0], [0.5, 25.0], [1.0, 6.0]]
        asym.right_border_points = [[0.0, 54.0], [0.5, 54.0], [1.0, 54.0]]
        sl_asym = Slope(asym)
        self.assertTrue(np.allclose(sl_asym.right_f, 54.0))
        self.assertAlmostEqual(float(sl_asym.left_f[sl_asym.length // 2]), 25.0, delta=0.25)

        bn = Slope(preset_slope("Wąskie gardło"))
        mid_w = bn.trail_width[bn.length // 2]
        top_w = bn.trail_width[5]
        self.assertLess(mid_w, top_w * 0.5)

    def test_smooth_s_curves_and_attentive_zero_collisions_in_clear_weather(self) -> None:
        cfg = SimConfig()
        cfg.population.max_waves = 4
        cfg.population.skiers_per_wave = 6
        cfg.simulation.seed = 42

        m = SkiModel(cfg)
        m.run_simulation()
        self.assertEqual(len(m.finished_skiers), 24)
        # W dobrych warunkach uważni narciarze unikają kolizji
        self.assertEqual(m.total_collisions, 0)

        # Weryfikacja gładkości krzywych zjazdowych: zmiany kąta między krokami są łagodne (brak ostrych załamań)
        for skier in m.finished_skiers:
            pts = np.asarray(skier.trajectory, dtype=float)
            self.assertGreater(len(pts), 40)
            diffs = np.diff(pts, axis=0)
            angles = np.degrees(np.arctan2(diffs[:, 0], np.maximum(1e-4, diffs[:, 1])))
            d_angles = np.abs(np.diff(angles))
            # Średnia zmiana kąta między podkrokami 0.25 s musi być bardzo mała (< 6°)
            self.assertLess(float(np.mean(d_angles)), 6.0)

    def test_single_pass_clean_vs_multipass_degradation(self) -> None:
        cfg = SimConfig()
        slope = Slope(cfg.slope, cfg.fog, cfg.degradation, seed=1)

        # Pojedynczy przejazd nie tworzy ani muld, ani lodu
        slope.record_skier_action(22.0, 40.0, 30.0, 50.0, v=12.0, turn_type="right")
        dm_single = slope.degradation_metrics()
        self.assertEqual(dm_single["iced_area_pct"], 0.0)
        self.assertEqual(dm_single["mogul_area_pct"], 0.0)

        # Dopiero wielokrotna eksploatacja tego samego miejsca odsłania lód i usypuje muldy pod torem
        for _ in range(15):
            slope.record_skier_action(22.0, 40.0, 30.0, 50.0, v=13.0, turn_type="right")

        self.assertLess(slope.snow[45, 26], 0.65)
        self.assertGreater(slope.ice[45, 26], 0.25)

        pushed_zone = slope.snow[46:53, 21:26]
        uphill_zone = slope.snow[39:44, 27:32]
        self.assertGreater(float(pushed_zone.max()), cfg.degradation.mogul_threshold + 0.08)
        self.assertLessEqual(float(uphill_zone.max()), 1.001)

    def test_after_wave_degradation_mode(self) -> None:
        cfg = SimConfig()
        cfg.degradation.update_mode = "after_wave"
        cfg.population.skiers_per_wave = 6
        cfg.population.wave_duration = 5
        cfg.population.auto_waves = False

        m = SkiModel(cfg)
        m.start_wave()
        m.step()
        m.step()
        self.assertTrue(np.allclose(m.terrain.snow, 1.0))
        m.run_simulation()
        self.assertLess(float(m.terrain.snow.min()), 0.95)
        self.assertGreater(m.terrain.total_scraped, 0.0)

    def test_fog_reduces_speed_and_extreme_conditions_cause_collisions(self) -> None:
        speeds = {}
        for fog_val in (0.0, 0.85):
            cfg = SimConfig()
            cfg.fog.density = fog_val
            cfg.population.auto_waves = False
            cfg.population.skiers_per_wave = 10
            cfg.simulation.seed = 123
            m = SkiModel(cfg)
            m.run_simulation()
            speeds[fog_val] = compute_statistics(m)["average_speed_kmh"]
        self.assertLess(speeds[0.85], speeds[0.0] * 0.72)

        # W ekstremalnej mgle z przeszkodą w wąskim gardle pojawiają się kolizje / wypadki
        bad = SimConfig()
        bad.slope = preset_slope("Wąskie gardło")
        bad.slope.obstacles = [{"x": 31.0, "y": 205.0, "r": 1.8, "label": "Przeszkoda"}]
        bad.fog.density = 0.90
        bad.fog.mode = "zone"
        bad.population.skiers_per_wave = 14
        bad.population.wave_duration = 10
        bad.population.max_waves = 2
        mb = SkiModel(bad)
        mb.run_simulation()
        self.assertGreater(mb.total_collisions + mb.total_obstacle_hits, 0)

    def test_determinism_report_and_visuals(self) -> None:
        cfg = SimConfig()
        cfg.slope = preset_slope("Wąskie gardło")
        cfg.population.auto_waves = True
        cfg.population.max_waves = 3
        cfg.population.skiers_per_wave = 8
        cfg.population.wave_duration = 12
        cfg.simulation.seed = 77

        m1 = SkiModel(cfg, record_snapshots=True)
        m1.run_simulation()
        m2 = SkiModel(cfg)
        m2.run_simulation()

        s1 = compute_statistics(m1)
        s2 = compute_statistics(m2)
        self.assertEqual(s1["finished_skiers"], 24)
        self.assertEqual(s1["total_steps"], s2["total_steps"])
        self.assertAlmostEqual(s1["average_speed_kmh"], s2["average_speed_kmh"], places=6)
        self.assertGreater(s1["by_wave"][2]["degraded_end_pct"], s1["by_wave"][0]["degraded_end_pct"])

        txt = format_report_text(s1)
        md = format_report_markdown(s1)
        self.assertIn("RAPORT Z SYMULACJI", txt)
        self.assertIn("## 4. Degradacja nawierzchni stoku", md)

        with tempfile.TemporaryDirectory() as tmp:
            rep = save_report(m1, Path(tmp) / "rep.md", stats=s1)
            self.assertTrue(rep["markdown"].exists())
            self.assertTrue(rep["json"].exists())
            vis = SkiVisualizer(m1)
            png = vis.render_dashboard(Path(tmp) / "dash.png", dpi=80)
            gif = vis.render_animation(Path(tmp) / "anim.gif", fps=8, dpi=60, max_anim_frames=20)
            self.assertTrue(png.exists() and png.stat().st_size > 5000)
            self.assertTrue(gif.exists() and gif.stat().st_size > 5000)

    def test_cli_batch_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "out.png"
            out_rep = Path(tmp) / "rep.md"
            rc = cli_main([
                "--batch", "--preset", "Szeroki czysty stok (domyślny)",
                "--skiers", "6", "--waves", "2", "--wave-duration", "15",
                "--output", str(out_png), "--report", str(out_rep),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_png.exists())
            self.assertTrue(out_rep.exists())

    @unittest.skipUnless(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"), "Brak serwera X/Wayland")
    def test_gui_smoke(self) -> None:
        import tkinter as tk
        from skiing_simulation.gui import SkiSimulationApp

        root = tk.Tk()
        root.withdraw()
        try:
            app = SkiSimulationApp(root)
            app.step_once()
            app._on_quick_live_slider(0.0)
            app._toggle_draw_tools()
            app._toggle_draw_tools()
            app.groom_slope()
            app.rebuild_simulation()
            self.assertEqual(app.model.simulation_step, 0)
        finally:
            app._on_close()


if __name__ == "__main__":
    unittest.main()
