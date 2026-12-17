"""Wieloagentowy model symulacji zjazdów narciarzy na degradującym się stoku 2.5D."""

from skiing_simulation.agent import Skier, SkillLevel, SkiStyle
from skiing_simulation.config import SLOPE_PRESETS, SimConfig, preset_slope
from skiing_simulation.model import SkiModel
from skiing_simulation.report import compute_statistics, format_report_markdown, format_report_text, save_report
from skiing_simulation.terrain import Slope
from skiing_simulation.visualizer import SkiVisualizer

__all__ = [
    "SLOPE_PRESETS",
    "SimConfig",
    "SkiModel",
    "SkiStyle",
    "SkiVisualizer",
    "Skier",
    "SkillLevel",
    "Slope",
    "compute_statistics",
    "format_report_markdown",
    "format_report_text",
    "preset_slope",
    "save_report",
]
