"""Aplikacja okienkowa GUI (Tkinter + Matplotlib) w ciemnym, granatowo-turkusowym motywie.

Układ interfejsu:
- Górny pasek: 5 głównych przycisków sterowania oraz 5 kart wskaźników KPI aktualizowanych na żywo,
- Lewy panel boczny: przejrzyste suwaki najważniejszych parametrów stoku, fali narciarzy, mgły i degradacji,
  rozwijana sekcja rysowania przewężeń i przeszkód myszką na mapie oraz przycisk okna pełnej kalibracji,
- Prawa przestrzeń robocza: duża mapa stoku (narciarze jako kropki na degradującym się śniegu),
  pomocniczy widok gładkich krzywych zjazdu obok stoku oraz wykresy prędkości i degradacji w czasie.
"""

from __future__ import annotations

import copy
import math
import tkinter as tk
from dataclasses import fields
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from skiing_simulation.config import (
    SKILL_LABELS,
    SKILLS,
    SLOPE_PRESETS,
    STYLE_LABELS,
    STYLES,
    DegradationConfig,
    SimConfig,
    preset_slope,
)
from skiing_simulation.model import SkiModel
from skiing_simulation.report import compute_statistics, format_report_text, save_report
from skiing_simulation.visualizer import (
    SKILL_COLORS_DARK,
    SKILL_COLORS_SNOW,
    THEME_BG,
    THEME_BORDER,
    THEME_GRID,
    THEME_MUTED,
    THEME_PANEL,
    THEME_TEXT,
    SkiVisualizer,
    build_surface_rgb,
    draw_clean_piste_background,
    draw_fog_overlay,
    draw_slope_frame,
    style_dark_axes,
)

# Kolory interfejsu Tkinter (czarny – głęboki granat – turkus)
UI_BG = "#090f1d"
UI_SIDEBAR = "#0e172a"
UI_CARD = "#15223b"
UI_INPUT = "#0b1324"
UI_BORDER = "#223659"
UI_ACCENT = "#06b6d4"
UI_ACCENT_BRIGHT = "#22d3ee"
UI_TEAL = "#14b8a6"
UI_DANGER = "#f43f5e"
UI_TEXT = "#f1f5f9"
UI_MUTED = "#94a3b8"

FOG_MODE_TO_PL = {
    "global": "Cały stok",
    "top": "Górna część stoku",
    "zone": "Środkowy pas mgły",
    "bottom": "Dolna część stoku",
}
PL_TO_FOG_MODE = {v: k for k, v in FOG_MODE_TO_PL.items()}

BASE_SCRAPE_RATE = DegradationConfig().scrape_rate


def configure_dark_ttk(root: tk.Tk) -> ttk.Style:
    """Konfiguruje spójny granatowo-turkusowy styl widżetów ttk."""
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    root.configure(bg=UI_BG)
    style.configure(".", background=UI_CARD, foreground=UI_TEXT, fieldbackground=UI_INPUT, bordercolor=UI_BORDER)
    style.configure("TFrame", background=UI_BG)
    style.configure("Sidebar.TFrame", background=UI_SIDEBAR)
    style.configure("Card.TFrame", background=UI_CARD)
    style.configure("TLabel", background=UI_CARD, foreground=UI_TEXT, font=("DejaVu Sans", 9))
    style.configure("Muted.TLabel", background=UI_CARD, foreground=UI_MUTED, font=("DejaVu Sans", 8))
    style.configure("Section.TLabel", background=UI_CARD, foreground=UI_ACCENT_BRIGHT, font=("DejaVu Sans", 9, "bold"))

    style.configure(
        "TButton",
        background="#1c2e4f",
        foreground=UI_TEXT,
        bordercolor=UI_BORDER,
        lightcolor="#1c2e4f",
        darkcolor="#1c2e4f",
        padding=(10, 6),
        font=("DejaVu Sans", 9),
    )
    style.map(
        "TButton",
        background=[("active", "#27406b"), ("pressed", "#162642")],
        foreground=[("active", "#ffffff")],
    )

    style.configure(
        "Primary.TButton",
        background="#0891b2",
        foreground="#ffffff",
        bordercolor=UI_ACCENT_BRIGHT,
        lightcolor="#0891b2",
        darkcolor="#0891b2",
        padding=(12, 6),
        font=("DejaVu Sans", 9, "bold"),
    )
    style.map(
        "Primary.TButton",
        background=[("active", "#06b6d4"), ("pressed", "#0e7490")],
    )

    style.configure(
        "Report.TButton",
        background="#0f766e",
        foreground="#ffffff",
        bordercolor="#14b8a6",
        lightcolor="#0f766e",
        darkcolor="#0f766e",
        padding=(12, 6),
        font=("DejaVu Sans", 9, "bold"),
    )
    style.map(
        "Report.TButton",
        background=[("active", "#14b8a6"), ("pressed", "#115e59")],
    )

    style.configure(
        "TCheckbutton",
        background=UI_CARD,
        foreground=UI_TEXT,
        indicatorbackground=UI_INPUT,
        indicatorforeground=UI_ACCENT_BRIGHT,
        font=("DejaVu Sans", 9),
    )
    style.map("TCheckbutton", background=[("active", UI_CARD)], foreground=[("active", "#ffffff")])

    style.configure(
        "TRadiobutton",
        background=UI_CARD,
        foreground=UI_TEXT,
        indicatorbackground=UI_INPUT,
        indicatorforeground=UI_ACCENT_BRIGHT,
        font=("DejaVu Sans", 8),
    )
    style.map("TRadiobutton", background=[("active", UI_CARD)], foreground=[("active", "#ffffff")])

    style.configure(
        "TCombobox",
        fieldbackground=UI_INPUT,
        background="#1c2e4f",
        foreground=UI_TEXT,
        arrowcolor=UI_ACCENT_BRIGHT,
        bordercolor=UI_BORDER,
        padding=4,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", UI_INPUT)],
        foreground=[("readonly", UI_TEXT)],
        selectbackground=[("readonly", UI_INPUT)],
        selectforeground=[("readonly", UI_ACCENT_BRIGHT)],
    )
    root.option_add("*TCombobox*Listbox.background", UI_INPUT)
    root.option_add("*TCombobox*Listbox.foreground", UI_TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", "#0891b2")
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    style.configure("TNotebook", background=UI_BG, bordercolor=UI_BORDER)
    style.configure("TNotebook.Tab", background="#132038", foreground=UI_MUTED, padding=(10, 5), font=("DejaVu Sans", 9))
    style.map("TNotebook.Tab", background=[("selected", UI_CARD)], foreground=[("selected", UI_ACCENT_BRIGHT)])

    style.configure(
        "Treeview",
        background=UI_INPUT,
        fieldbackground=UI_INPUT,
        foreground=UI_TEXT,
        bordercolor=UI_BORDER,
        rowheight=22,
    )
    style.configure("Treeview.Heading", background="#1c2e4f", foreground=UI_ACCENT_BRIGHT, font=("DejaVu Sans", 8, "bold"))
    style.map("Treeview", background=[("selected", "#0891b2")], foreground=[("selected", "#ffffff")])

    style.configure("TSpinbox", fieldbackground=UI_INPUT, background="#1c2e4f", foreground=UI_TEXT, arrowcolor=UI_ACCENT_BRIGHT)
    style.configure("TEntry", fieldbackground=UI_INPUT, foreground=UI_TEXT)
    return style


class ModernSlider(tk.Frame):
    """Płaski, czytelny suwak z nazwą parametru oraz bieżącą wartością w kolorze turkusowym."""

    def __init__(
        self,
        parent: tk.Widget,
        label: str,
        from_: float,
        to: float,
        initial: float,
        resolution: float = 1.0,
        fmt: str = "{:.0f}",
        on_change: Optional[Callable[[float], None]] = None,
    ) -> None:
        super().__init__(parent, bg=UI_CARD)
        self.fmt = fmt
        self.on_change = on_change
        self._suppress = False
        self.var = tk.DoubleVar(value=initial)

        top = tk.Frame(self, bg=UI_CARD)
        top.pack(fill="x")
        tk.Label(top, text=label, bg=UI_CARD, fg=UI_TEXT, font=("DejaVu Sans", 8)).pack(side="left")
        self.val_lbl = tk.Label(top, text=self.fmt.format(initial), bg=UI_CARD, fg=UI_ACCENT_BRIGHT, font=("DejaVu Sans Mono", 8, "bold"))
        self.val_lbl.pack(side="right")

        self.scale = tk.Scale(
            self,
            from_=from_,
            to=to,
            resolution=resolution,
            orient="horizontal",
            variable=self.var,
            showvalue=False,
            bg=UI_CARD,
            fg=UI_TEXT,
            troughcolor=UI_INPUT,
            activebackground=UI_ACCENT_BRIGHT,
            highlightthickness=0,
            bd=0,
            sliderrelief="flat",
            width=9,
            sliderlength=16,
            command=self._handle,
        )
        self.scale.pack(fill="x", pady=(1, 3))

    def _handle(self, raw_val: str) -> None:
        v = float(raw_val)
        self.val_lbl.configure(text=self.fmt.format(v))
        if not self._suppress and self.on_change is not None:
            self.on_change(v)

    def set_value(self, v: float) -> None:
        self._suppress = True
        try:
            self.var.set(v)
            self.val_lbl.configure(text=self.fmt.format(v))
        finally:
            self._suppress = False

    def get_value(self) -> float:
        return float(self.var.get())


class KpiCard(tk.Frame):
    """Karta wskaźnika KPI na górnym pasku symulatora."""

    def __init__(self, parent: tk.Widget, title: str, initial_main: str = "—", initial_sub: str = "") -> None:
        super().__init__(parent, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, padx=10, pady=5)
        accent_bar = tk.Frame(self, bg=UI_ACCENT, height=2)
        accent_bar.pack(fill="x", side="top", pady=(0, 4))
        tk.Label(self, text=title, bg=UI_CARD, fg=UI_MUTED, font=("DejaVu Sans", 7, "bold")).pack(anchor="w")
        self.main_var = tk.StringVar(value=initial_main)
        self.sub_var = tk.StringVar(value=initial_sub)
        tk.Label(self, textvariable=self.main_var, bg=UI_CARD, fg=UI_TEXT, font=("DejaVu Sans", 11, "bold")).pack(anchor="w")
        tk.Label(self, textvariable=self.sub_var, bg=UI_CARD, fg=UI_ACCENT_BRIGHT, font=("DejaVu Sans", 8)).pack(anchor="w")

    def update_card(self, main_txt: str, sub_txt: str = "") -> None:
        self.main_var.set(main_txt)
        self.sub_var.set(sub_txt)


class ScrollableFrame(tk.Frame):
    """Przewijany kontener pionowy o ciemnym tle."""

    def __init__(self, parent: tk.Widget, bg_color: str = UI_SIDEBAR) -> None:
        super().__init__(parent, bg=bg_color)
        self.canvas = tk.Canvas(self, bg=bg_color, highlightthickness=0, borderwidth=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg_color, padx=8, pady=6)

        self.inner_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")

        self.inner.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.inner_id, width=e.width))


class PointsListEditor(tk.Frame):
    """Tabelaryczny edytor punktów kontrolnych (w oknie kalibracji zaawansowanej)."""

    def __init__(
        self,
        parent: tk.Widget,
        title: str,
        columns: List[Tuple[str, str, int]],
        is_dict: bool,
        default_row: Callable[[], Any],
        on_change: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, padx=6, pady=6)
        self.columns = columns
        self.is_dict = is_dict
        self.default_row = default_row
        self.on_change = on_change
        self.items: List[Any] = []

        tk.Label(self, text=title, bg=UI_CARD, fg=UI_ACCENT_BRIGHT, font=("DejaVu Sans", 8, "bold")).pack(anchor="w", pady=(0, 4))
        col_ids = [c[0] for c in columns]
        tf = tk.Frame(self, bg=UI_CARD)
        tf.pack(fill="x")
        self.tree = ttk.Treeview(tf, columns=col_ids, show="headings", height=4, selectmode="browse")
        for cid, heading, width in columns:
            self.tree.heading(cid, text=heading)
            self.tree.column(cid, width=width, anchor="center", stretch=True)
        vsb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="x", expand=True)
        vsb.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", lambda _e: self._edit_selected())

        btns = tk.Frame(self, bg=UI_CARD)
        btns.pack(fill="x", pady=(4, 0))
        ttk.Button(btns, text="+ Dodaj", command=self._add_item).pack(side="left", padx=(0, 3))
        ttk.Button(btns, text="Edytuj", command=self._edit_selected).pack(side="left", padx=3)
        ttk.Button(btns, text="Usuń", command=self._remove_selected).pack(side="left", padx=3)
        ttk.Button(btns, text="Wyczyść", command=self._clear_all).pack(side="left", padx=3)

    def set_items(self, items: List[Any]) -> None:
        self.items = copy.deepcopy(items)
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        for idx, item in enumerate(self.items):
            if self.is_dict:
                vals = [self._fmt(item.get(cid, "")) for cid, _, _ in self.columns]
            else:
                vals = [self._fmt(item[i] if i < len(item) else "") for i in range(len(self.columns))]
            self.tree.insert("", "end", iid=str(idx), values=vals)

    def get_items(self) -> List[Any]:
        return copy.deepcopy(self.items)

    @staticmethod
    def _fmt(val: Any) -> str:
        if isinstance(val, float):
            return f"{val:.3g}" if abs(val) < 1 else f"{val:.2f}".rstrip("0").rstrip(".")
        return str(val)

    def _notify(self) -> None:
        self.set_items(self.items)
        if self.on_change:
            self.on_change()

    def _add_item(self) -> None:
        edited = self._prompt_row(self.default_row(), "Dodaj pozycję")
        if edited is not None:
            self.items.append(edited)
            if not self.is_dict:
                self.items.sort(key=lambda r: float(r[0]))
            self._notify()

    def _edit_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        edited = self._prompt_row(self.items[idx], "Edytuj pozycję")
        if edited is not None:
            self.items[idx] = edited
            if not self.is_dict:
                self.items.sort(key=lambda r: float(r[0]))
            self._notify()

    def _remove_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        if not self.is_dict and len(self.items) <= 1:
            return
        del self.items[int(sel[0])]
        self._notify()

    def _clear_all(self) -> None:
        self.items = [] if self.is_dict else [self.default_row()]
        self._notify()

    def _prompt_row(self, initial: Any, title: str) -> Optional[Any]:
        dlg = tk.Toplevel(self)
        dlg.title(title)
        dlg.configure(bg=UI_CARD)
        dlg.transient(self.winfo_toplevel())
        dlg.grab_set()
        dlg.resizable(False, False)

        frm = tk.Frame(dlg, bg=UI_CARD, padx=14, pady=12)
        frm.pack(fill="both", expand=True)
        vars_list: List[Tuple[str, tk.StringVar, bool]] = []
        for i, (cid, heading, _) in enumerate(self.columns):
            val = initial.get(cid, "") if self.is_dict else (initial[i] if i < len(initial) else 0.0)
            is_str = cid == "label" or isinstance(val, str)
            sv = tk.StringVar(value=str(val))
            tk.Label(frm, text=heading + ":", bg=UI_CARD, fg=UI_TEXT).grid(row=i, column=0, sticky="w", pady=4, padx=(0, 8))
            ent = ttk.Entry(frm, textvariable=sv, width=22)
            ent.grid(row=i, column=1, sticky="ew", pady=4)
            if i == 0:
                ent.focus_set()
            vars_list.append((cid, sv, is_str))

        result: Dict[str, Any] = {"ok": None}

        def on_ok() -> None:
            try:
                if self.is_dict:
                    result["ok"] = {
                        cid: (sv.get().strip() if is_str else float(sv.get().replace(",", ".")))
                        for cid, sv, is_str in vars_list
                    }
                else:
                    result["ok"] = [float(sv.get().replace(",", ".")) for _, sv, _ in vars_list]
                dlg.destroy()
            except ValueError:
                messagebox.showerror("Niepoprawna wartość", "Wpisz poprawne liczby w polach numerycznych.", parent=dlg)

        bar = tk.Frame(frm, bg=UI_CARD)
        bar.grid(row=len(self.columns), column=0, columnspan=2, pady=(10, 0), sticky="e")
        ttk.Button(bar, text="Zatwierdź", style="Primary.TButton", command=on_ok).pack(side="left", padx=4)
        ttk.Button(bar, text="Anuluj", command=dlg.destroy).pack(side="left")
        dlg.bind("<Return>", lambda _e: on_ok())
        dlg.bind("<Escape>", lambda _e: dlg.destroy())
        self.wait_window(dlg)
        return result["ok"]


class SkiSimulationApp:
    """Główne okno symulatora zjazdów narciarzy."""

    def __init__(self, root: tk.Tk, initial_config: Optional[SimConfig] = None) -> None:
        self.root = root
        self.root.title("Symulator Stoku Narciarskiego 2.5D")
        self.root.geometry("1520x900")
        self.root.minsize(1200, 720)
        configure_dark_ttk(self.root)

        self.config = (initial_config or SimConfig()).copy()
        self.model = SkiModel(self.config, record_snapshots=True)

        self.is_running = False
        self._after_id: Optional[str] = None
        self._draw_tools_open = False
        self._dragging_border_side: Optional[str] = None
        self._dragging_border_idx: Optional[int] = None

        # Zmienne głównego interfejsu
        self.speed_mult_var = 5.0
        self.pause_after_wave_var = tk.BooleanVar(value=True)
        self.curves_scope_var = tk.StringVar(value="current")
        self.mouse_tool_var = tk.StringVar(value="inspect")
        preset_init = self.config.slope.name if self.config.slope.name in SLOPE_PRESETS else SLOPE_PRESETS[0]
        self.preset_var = tk.StringVar(value=preset_init)
        self.fog_mode_pl_var = tk.StringVar(value=FOG_MODE_TO_PL.get(self.config.fog.mode, "Cały stok"))
        self.status_var = tk.StringVar(value="Gotowy do startu. Wybierz parametry po lewej lub kliknij „Start” / „Nowa fala”.")
        self.cursor_var = tk.StringVar(value="Najedź kursorem na stok, aby sprawdzić parametry nawierzchni")

        self._build_layout()
        self._init_matplotlib_scene()
        self._update_views(full_redraw=True)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ==================================================================
    # Układ okna: Pasek KPI u góry | Czysty panel suwaków | Duże wykresy
    # ==================================================================
    def _build_layout(self) -> None:
        # 1. Górny pasek sterowania i kart KPI
        header = tk.Frame(self.root, bg=UI_BG, padx=12, pady=8)
        header.pack(side="top", fill="x")

        ctrl_box = tk.Frame(header, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, padx=10, pady=8)
        ctrl_box.pack(side="left", fill="y", padx=(0, 10))

        title_row = tk.Frame(ctrl_box, bg=UI_CARD)
        title_row.pack(fill="x", pady=(0, 6))
        tk.Label(
            title_row, text="SYMULATOR STOKU NARCIARSKIEGO",
            bg=UI_CARD, fg=UI_TEXT, font=("DejaVu Sans", 9, "bold"),
        ).pack(side="left")
        self.state_badge = tk.Label(
            title_row, text="GOTOWY", bg="#0e7490", fg="#ffffff",
            font=("DejaVu Sans", 7, "bold"), padx=6, pady=1,
        )
        self.state_badge.pack(side="right", padx=(8, 0))

        btn_row = tk.Frame(ctrl_box, bg=UI_CARD)
        btn_row.pack(fill="x")
        self.btn_run = ttk.Button(btn_row, text="▶ Start", style="Primary.TButton", command=self.toggle_run)
        self.btn_run.pack(side="left", padx=(0, 4))
        ttk.Button(btn_row, text="🎿 Nowa fala", command=self.trigger_wave).pack(side="left", padx=3)
        ttk.Button(btn_row, text="⏭ Krok", command=self.step_once).pack(side="left", padx=3)
        ttk.Button(btn_row, text="🔄 Reset", command=self.rebuild_simulation).pack(side="left", padx=3)
        ttk.Button(btn_row, text="📊 Raport", style="Report.TButton", command=self.finish_and_report).pack(side="left", padx=(6, 0))

        # 5 kart KPI
        kpi_bar = tk.Frame(header, bg=UI_BG)
        kpi_bar.pack(side="left", fill="both", expand=True)
        for col in range(5):
            kpi_bar.columnconfigure(col, weight=1, uniform="kpi")

        self.kpi_time = KpiCard(kpi_bar, "CZAS I FALA", "0.0 s", "Fala 0")
        self.kpi_skiers = KpiCard(kpi_bar, "NARCIARZE", "0 na stoku", "0 ukończyło")
        self.kpi_speed = KpiCard(kpi_bar, "ŚREDNIA PRĘDKOŚĆ", "— km/h", "w ruchu")
        self.kpi_safety = KpiCard(kpi_bar, "KOLIZJE / UPADKI", "0 / 0", "bliskie minięcia: 0")
        self.kpi_deg = KpiCard(kpi_bar, "DEGRADACJA TRASY", "Lód 0.0%", "Muldy 0.0%")

        for idx, card in enumerate((self.kpi_time, self.kpi_skiers, self.kpi_speed, self.kpi_safety, self.kpi_deg)):
            card.grid(row=0, column=idx, sticky="nsew", padx=4)

        # 2. Główny obszar: lewy panel boczny | prawa przestrzeń wykresów
        body = tk.Frame(self.root, bg=UI_BG, padx=10, pady=2)
        body.pack(fill="both", expand=True)

        sidebar_wrap = tk.Frame(body, bg=UI_SIDEBAR, width=326, highlightbackground=UI_BORDER, highlightthickness=1)
        sidebar_wrap.pack(side="left", fill="y", padx=(0, 10))
        sidebar_wrap.pack_propagate(False)

        viz_wrap = tk.Frame(body, bg=UI_BG)
        viz_wrap.pack(side="left", fill="both", expand=True)

        self._build_sidebar(sidebar_wrap)
        self._build_visualization_area(viz_wrap)

        # 3. Dolny pasek statusu
        footer = tk.Frame(self.root, bg=UI_SIDEBAR, highlightbackground=UI_BORDER, highlightthickness=1, padx=12, pady=5)
        footer.pack(side="bottom", fill="x")
        tk.Label(footer, textvariable=self.status_var, bg=UI_SIDEBAR, fg=UI_TEXT, font=("DejaVu Sans", 8)).pack(side="left")
        tk.Label(footer, textvariable=self.cursor_var, bg=UI_SIDEBAR, fg=UI_ACCENT_BRIGHT, font=("DejaVu Sans Mono", 8)).pack(side="right")

    def _make_card(self, parent: tk.Widget, title: str) -> tk.Frame:
        card = tk.Frame(parent, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, padx=10, pady=8)
        card.pack(fill="x", pady=(0, 8))
        tk.Label(card, text=title, bg=UI_CARD, fg=UI_ACCENT_BRIGHT, font=("DejaVu Sans", 9, "bold")).pack(anchor="w", pady=(0, 6))
        return card

    def _build_sidebar(self, parent: tk.Frame) -> None:
        sf = ScrollableFrame(parent, bg_color=UI_SIDEBAR)
        sf.pack(fill="both", expand=True)
        p = sf.inner

        # --- KARTA 1: STOK NARCIARSKI ---
        c_slope = self._make_card(p, "1. Geometria stoku")
        tk.Label(c_slope, text="Szablon trasy", bg=UI_CARD, fg=UI_MUTED, font=("DejaVu Sans", 8)).pack(anchor="w")
        preset_cb = ttk.Combobox(c_slope, textvariable=self.preset_var, values=list(SLOPE_PRESETS), state="readonly")
        preset_cb.pack(fill="x", pady=(2, 6))
        preset_cb.bind("<<ComboboxSelected>>", self._on_preset_selected)

        self.sl_length = ModernSlider(
            c_slope, "Długość stoku", 100, 800, self.config.slope.length,
            resolution=10, fmt="{:.0f} m", on_change=self._on_quick_slope_slider,
        )
        self.sl_length.pack(fill="x")

        init_trail_w = float(np.median([pt[1] for pt in self.config.slope.border_points]))
        self.sl_width = ModernSlider(
            c_slope, "Szerokość trasy", 12, 80, init_trail_w,
            resolution=2, fmt="{:.0f} m", on_change=self._on_quick_slope_slider,
        )
        self.sl_width.pack(fill="x")

        init_angle = float(np.mean([pt[1] for pt in self.config.slope.inclination_points]))
        self.sl_angle = ModernSlider(
            c_slope, "Średnie nachylenie", 8, 35, init_angle,
            resolution=0.5, fmt="{:.1f}°", on_change=self._on_quick_slope_slider,
        )
        self.sl_angle.pack(fill="x")

        # Rozwijana sekcja edycji myszką na mapie (domyślnie schowana – brak przeładowania!)
        self.btn_toggle_draw = ttk.Button(
            c_slope, text="✏ Edytuj kształt i przeszkody na mapie ▾", command=self._toggle_draw_tools
        )
        self.btn_toggle_draw.pack(fill="x", pady=(4, 0))

        self.draw_panel = tk.Frame(c_slope, bg=UI_CARD, pady=6)
        tools = [
            ("inspect", "Podgląd parametrów komórki"),
            ("border", "Krawędź lewa lub prawa osobno (LPM: przesuń, PPM: usuń pkt)"),
            ("obstacle", "Przeszkoda / słup (LPM: dodaj, PPM: usuń)"),
            ("ice", "Plama lodu (LPM: dodaj, PPM: usuń)"),
            ("mogul", "Pole muld (LPM: dodaj, PPM: usuń)"),
        ]
        for val, txt in tools:
            ttk.Radiobutton(
                self.draw_panel, text=txt, value=val, variable=self.mouse_tool_var,
                command=lambda: self._update_views(full_redraw=False),
            ).pack(anchor="w", pady=1)
        ttk.Button(self.draw_panel, text="+ Wstaw wąskie gardło...", command=self._add_bottleneck_dialog).pack(fill="x", pady=(5, 0))

        # --- KARTA 2: FALA NARCIARZY ---
        c_wave = self._make_card(p, "2. Fala narciarzy i ruch")
        self.sl_skiers = ModernSlider(
            c_wave, "Liczba narciarzy w fali (X)", 1, 40, self.config.population.skiers_per_wave,
            resolution=1, fmt="{:.0f} osób", on_change=self._on_quick_live_slider,
        )
        self.sl_skiers.pack(fill="x")

        self.sl_duration = ModernSlider(
            c_wave, "Czas wypuszczania fali", 0, 90, self.config.population.wave_duration,
            resolution=1, fmt="{:.0f} s", on_change=self._on_quick_live_slider,
        )
        self.sl_duration.pack(fill="x")

        self.sl_speed_mult = ModernSlider(
            c_wave, "Tempo animacji", 1, 20, self.speed_mult_var,
            resolution=1, fmt="{:.0f}×", on_change=self._on_speed_mult,
        )
        self.sl_speed_mult.pack(fill="x")

        ttk.Checkbutton(
            c_wave, text="Pauza po zjeździe każdej fali", variable=self.pause_after_wave_var
        ).pack(anchor="w", pady=(3, 0))

        # --- KARTA 3: POGODA I NAWIERZCHNIA ---
        c_env = self._make_card(p, "3. Pogoda i degradacja śniegu")
        self.sl_fog = ModernSlider(
            c_env, "Gęstość mgły", 0, 100, self.config.fog.density * 100.0,
            resolution=5, fmt="{:.0f}%", on_change=self._on_quick_live_slider,
        )
        self.sl_fog.pack(fill="x")

        tk.Label(c_env, text="Strefa występowania mgły", bg=UI_CARD, fg=UI_MUTED, font=("DejaVu Sans", 8)).pack(anchor="w")
        fog_cb = ttk.Combobox(c_env, textvariable=self.fog_mode_pl_var, values=list(FOG_MODE_TO_PL.values()), state="readonly")
        fog_cb.pack(fill="x", pady=(2, 6))
        fog_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_quick_live_slider(0.0))

        init_deg_mult = self.config.degradation.scrape_rate / max(1e-6, BASE_SCRAPE_RATE)
        self.sl_deg = ModernSlider(
            c_env, "Tempo degradacji stoku", 0.0, 2.5, init_deg_mult,
            resolution=0.1, fmt="{:.1f}×", on_change=self._on_quick_live_slider,
        )
        self.sl_deg.pack(fill="x")

        ttk.Button(c_env, text="🚜 Ratrakuj śnieg (odśwież trasę)", command=self.groom_slope).pack(fill="x", pady=(4, 0))

        # --- PRZYCISK ZAAWANSOWANEJ KALIBRACJI ---
        adv_box = tk.Frame(p, bg=UI_SIDEBAR, pady=4)
        adv_box.pack(fill="x")
        ttk.Button(
            adv_box,
            text="⚙ Zaawansowana kalibracja i pliki JSON...",
            command=self.open_advanced_calibration_window,
        ).pack(fill="x")

    def _toggle_draw_tools(self) -> None:
        self._draw_tools_open = not self._draw_tools_open
        if self._draw_tools_open:
            self.draw_panel.pack(fill="x")
            self.btn_toggle_draw.configure(text="✏ Ukryj narzędzia rysowania na mapie ▴")
        else:
            self.draw_panel.pack_forget()
            self.mouse_tool_var.set("inspect")
            self.btn_toggle_draw.configure(text="✏ Edytuj kształt i przeszkody na mapie ▾")
            self._update_views(full_redraw=False)

    def _build_visualization_area(self, parent: tk.Frame) -> None:
        top_strip = tk.Frame(parent, bg=UI_BG, pady=2)
        top_strip.pack(side="top", fill="x")

        scope_frame = tk.Frame(top_strip, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, padx=8, pady=3)
        scope_frame.pack(side="left")
        tk.Label(scope_frame, text="Krzywe zjazdu:", bg=UI_CARD, fg=UI_MUTED, font=("DejaVu Sans", 8)).pack(side="left", padx=(0, 6))
        ttk.Radiobutton(
            scope_frame, text="Wyróżnij bieżącą falę", value="current",
            variable=self.curves_scope_var, command=lambda: self._update_views(full_redraw=False),
        ).pack(side="left", padx=4)
        ttk.Radiobutton(
            scope_frame, text="Wszystkie fale jednakowo", value="all",
            variable=self.curves_scope_var, command=lambda: self._update_views(full_redraw=False),
        ).pack(side="left", padx=4)

        legend_frame = tk.Frame(top_strip, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, padx=10, pady=3)
        legend_frame.pack(side="right")
        for lbl, col in (
            ("● Początkujący", "#2dd4bf"),
            ("● Średniozaawansowany", "#38bdf8"),
            ("● Ekspert", "#fb7185"),
            ("■ Lód", "#0284c7"),
            ("■ Zepchnięty śnieg / Muldy", "#f59e0b"),
        ):
            tk.Label(legend_frame, text=lbl, bg=UI_CARD, fg=col, font=("DejaVu Sans", 8, "bold")).pack(side="left", padx=6)

        canvas_card = tk.Frame(parent, bg=THEME_BG, highlightbackground=UI_BORDER, highlightthickness=1)
        canvas_card.pack(fill="both", expand=True, pady=(4, 2))

        self.fig = plt.Figure(figsize=(11.6, 7.6), dpi=100, facecolor=THEME_BG)
        gs = self.fig.add_gridspec(
            2, 3, width_ratios=[1.14, 1.10, 1.05], height_ratios=[1.0, 1.0],
            left=0.048, right=0.985, top=0.94, bottom=0.075, wspace=0.24, hspace=0.30,
        )
        self.ax_slope = self.fig.add_subplot(gs[:, 0])
        self.ax_curves = self.fig.add_subplot(gs[:, 1])
        self.ax_speed = self.fig.add_subplot(gs[0, 2])
        self.ax_deg = self.fig.add_subplot(gs[1, 2])

        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_card)
        self.canvas.get_tk_widget().configure(bg=THEME_BG, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.canvas.mpl_connect("motion_notify_event", self._on_canvas_motion)
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self.canvas.mpl_connect("button_release_event", self._on_canvas_release)

    # ==================================================================
    # Scena Matplotlib i płynna aktualizacja widoków
    # ==================================================================
    def _init_matplotlib_scene(self) -> None:
        t = self.model.terrain
        for ax in (self.ax_slope, self.ax_curves, self.ax_speed, self.ax_deg):
            ax.clear()

        # Panel 1: Stok (kropki + degradacja)
        self.surface_img = self.ax_slope.imshow(
            build_surface_rgb(t), aspect="auto", extent=[0, t.width, t.length, 0], zorder=1,
        )
        draw_slope_frame(self.ax_slope, t, show_obstacle_labels=True)
        self._fog_artists_slope = draw_fog_overlay(self.ax_slope, t, show_badge=True)

        (self._ctrl_left_line,) = self.ax_slope.plot([], [], "s", markersize=5, color="#22d3ee", markeredgecolor="#090f1d", zorder=10)
        (self._ctrl_right_line,) = self.ax_slope.plot([], [], "s", markersize=5, color="#22d3ee", markeredgecolor="#090f1d", zorder=10)

        self._dot_lines = {}
        for sk in SKILLS:
            (ln,) = self.ax_slope.plot(
                [], [], linestyle="None", marker="o", markersize=8.0,
                markerfacecolor=SKILL_COLORS_SNOW[sk], markeredgecolor="#ffffff", markeredgewidth=1.1, zorder=9,
            )
            self._dot_lines[sk] = ln
        (self._fallen_line,) = self.ax_slope.plot(
            [], [], linestyle="None", marker="*", markersize=13.5,
            markerfacecolor="#f43f5e", markeredgecolor="#fde047", markeredgewidth=1.0, zorder=11,
        )
        self.ax_slope.set_title("Mapa stoku (kropki + degradacja śniegu)", fontsize=9.8, fontweight="bold")

        # Panel 2: Widok pomocniczy krzywych zjazdu obok stoku
        draw_clean_piste_background(self.ax_curves, t)
        draw_slope_frame(self.ax_curves, t, show_obstacle_labels=False)
        self._fog_artists_curves = draw_fog_overlay(self.ax_curves, t, show_badge=False)
        self._curve_artists: Dict[int, Any] = {}
        (self._coll_markers,) = self.ax_curves.plot(
            [], [], linestyle="None", marker="x", markersize=7, color="#e11d48", markeredgewidth=1.6, zorder=9,
        )
        (self._crash_markers,) = self.ax_curves.plot(
            [], [], linestyle="None", marker="*", markersize=11.5,
            markerfacecolor="#f43f5e", markeredgecolor="#fde047", markeredgewidth=0.9, zorder=10,
        )
        self.ax_curves.set_title("Widok pomocniczy: krzywe zjazdu", fontsize=9.8, fontweight="bold")

        # Panel 3: Prędkości narciarzy
        style_dark_axes(self.ax_speed)
        self.ax_speed.set_title("Prędkości narciarzy [km/h]", fontsize=9.5, fontweight="bold")
        self.ax_speed.set_xlabel("Czas symulacji [s]", fontsize=8.2)
        self.ax_speed.set_ylabel("Prędkość [km/h]", fontsize=8.2)
        self.ax_speed.set_ylim(0, 72)
        self.ax_speed.grid(True, linestyle=":", color=THEME_GRID, alpha=0.65)
        self._speed_artists: Dict[int, Any] = {}
        (self._mean_speed_line,) = self.ax_speed.plot(
            [], [], color="#f8fafc", linewidth=2.0, linestyle="--", label="Średnia prędkość", zorder=8,
        )
        leg_s = self.ax_speed.legend(loc="upper right", fontsize=7.5, facecolor=THEME_BG, edgecolor=THEME_GRID)
        for tx in leg_s.get_texts():
            tx.set_color(THEME_TEXT)

        # Panel 4: Degradacja nawierzchni
        style_dark_axes(self.ax_deg)
        self.ax_deg.set_title("Postęp degradacji nawierzchni [%]", fontsize=9.5, fontweight="bold")
        self.ax_deg.set_xlabel("Czas symulacji [s]", fontsize=8.2)
        self.ax_deg.set_ylabel("Powierzchnia trasy [%]", fontsize=8.2)
        self.ax_deg.grid(True, linestyle=":", color=THEME_GRID, alpha=0.65)
        (self._ice_hist_line,) = self.ax_deg.plot([], [], color="#38bdf8", linewidth=2.0, label="Lód [%]")
        (self._mog_hist_line,) = self.ax_deg.plot([], [], color="#f59e0b", linewidth=2.0, label="Muldy [%]")
        (self._deg_hist_line,) = self.ax_deg.plot([], [], color="#2dd4bf", linestyle="--", linewidth=1.4, label="Łącznie [%]")
        self._drawn_wave_count = 0
        leg_d = self.ax_deg.legend(loc="upper left", fontsize=7.5, facecolor=THEME_BG, edgecolor=THEME_GRID)
        for tx in leg_d.get_texts():
            tx.set_color(THEME_TEXT)

    def _refresh_fog_artists(self) -> None:
        for art in getattr(self, "_fog_artists_slope", []):
            art.remove()
        for art in getattr(self, "_fog_artists_curves", []):
            art.remove()
        self._fog_artists_slope = draw_fog_overlay(self.ax_slope, self.model.terrain, show_badge=True)
        self._fog_artists_curves = draw_fog_overlay(self.ax_curves, self.model.terrain, show_badge=False)

    def _update_views(self, full_redraw: bool = False) -> None:
        if full_redraw:
            self._init_matplotlib_scene()

        m = self.model
        t = m.terrain

        # 1. Nawierzchnia stoku i niezależne punkty edycji lewej oraz prawej granicy
        self.surface_img.set_data(build_surface_rgb(t))
        if self.mouse_tool_var.get() == "border":
            l_pts, r_pts = self._get_effective_side_points()
            self._ctrl_left_line.set_data([p[1] for p in l_pts], [p[0] * (t.length - 1) for p in l_pts])
            self._ctrl_right_line.set_data([p[1] for p in r_pts], [p[0] * (t.length - 1) for p in r_pts])
        else:
            self._ctrl_left_line.set_data([], [])
            self._ctrl_right_line.set_data([], [])

        # 2. Kropki aktywnych narciarzy
        by_sk: Dict[str, Tuple[List[float], List[float]]] = {sk: ([], []) for sk in SKILLS}
        fx, fy = [], []
        for s in m.active_skiers:
            if s.crash_recovery_timer > 0.0:
                fx.append(s.x)
                fy.append(s.y)
            else:
                by_sk[s.skill_level][0].append(s.x)
                by_sk[s.skill_level][1].append(s.y)
        for sk in SKILLS:
            self._dot_lines[sk].set_data(by_sk[sk][0], by_sk[sk][1])
        self._fallen_line.set_data(fx, fy)

        # 3. Gładkie krzywe zjazdu i prędkości
        cur_wave = m.wave_count
        scope = self.curves_scope_var.get()
        for s in m.all_skiers:
            uid = s.unique_id
            if uid not in self._curve_artists:
                (cln,) = self.ax_curves.plot([], [], color=SKILL_COLORS_SNOW.get(s.skill_level, "#1e40af"), zorder=5)
                self._curve_artists[uid] = cln
                (sln,) = self.ax_speed.plot([], [], color=SKILL_COLORS_DARK.get(s.skill_level, "#38bdf8"), zorder=4)
                self._speed_artists[uid] = sln

            pts = np.asarray(s.trajectory, dtype=float)
            cln = self._curve_artists[uid]
            sln = self._speed_artists[uid]
            is_cur = (s.wave == cur_wave) or (scope == "all")
            cln.set_alpha(0.88 if is_cur else 0.18)
            cln.set_linewidth(1.65 if is_cur else 0.9)
            cln.set_data(pts[:, 0], pts[:, 1])

            if is_cur and len(s.speed_history) > 1:
                sln.set_alpha(0.55 if len(m.all_skiers) <= 20 else 0.32)
                sln.set_linewidth(1.15)
                sln.set_data(s.time_history, np.asarray(s.speed_history) * 3.6)
            else:
                sln.set_data([], [])

        if m.collision_events:
            self._coll_markers.set_data([e["x"] for e in m.collision_events], [e["y"] for e in m.collision_events])
        else:
            self._coll_markers.set_data([], [])
        if m.crash_locations:
            self._crash_markers.set_data([p[0] for p in m.crash_locations], [p[1] for p in m.crash_locations])
        else:
            self._crash_markers.set_data([], [])

        # 4. Wykresy czasu
        hist = m.history
        times = np.asarray(hist["time_s"], dtype=float)
        xmax = max(25.0, float(m.sim_time) + 4.0)
        self.ax_speed.set_xlim(0, xmax)
        self._mean_speed_line.set_data(times, np.asarray(hist["mean_v"], dtype=float) * 3.6)

        self.ax_deg.set_xlim(0, xmax)
        iced = np.asarray(hist["iced_area_pct"], dtype=float)
        mogs = np.asarray(hist["mogul_area_pct"], dtype=float)
        degr = np.asarray(hist["degraded_area_pct"], dtype=float)
        self._ice_hist_line.set_data(times, iced)
        self._mog_hist_line.set_data(times, mogs)
        self._deg_hist_line.set_data(times, degr)
        self.ax_deg.set_ylim(0, max(6.0, float(np.nanmax(degr)) * 1.20 if degr.size else 6.0))

        while self._drawn_wave_count < len(m.waves):
            wv = m.waves[self._drawn_wave_count]
            self.ax_deg.axvline(wv.get("start_time", 0.0), color="#475569", linestyle=":", linewidth=1.0)
            self._drawn_wave_count += 1

        # 5. Aktualizacja kart KPI
        dm = t.degradation_metrics()
        act_v = [s.v * 3.6 for s in m.active_skiers if s.crash_recovery_timer <= 0.0]
        v_main = f"{np.mean(act_v):.1f} km/h" if act_v else (
            f"{np.mean([v for s in m.all_skiers for v in s.speed_history])*3.6:.1f} km/h" if m.all_skiers else "— km/h"
        )
        v_sub = "aktywni na stoku" if act_v else ("średnia z przebiegu" if m.all_skiers else "oczekiwanie")
        vis = t.min_visibility
        vis_txt = f"widoczność {vis:.0f} m" if math.isfinite(vis) else "pełna widoczność"

        self.kpi_time.update_card(f"{m.sim_time:.1f} s", f"Fala #{m.wave_count}  •  {vis_txt}")
        self.kpi_skiers.update_card(
            f"{len(m.active_skiers)} na stoku",
            f"meta: {len(m.finished_skiers)}/{len(m.all_skiers)} (w kolejce: {len(m.release_queue)})",
        )
        self.kpi_speed.update_card(v_main, v_sub)
        self.kpi_safety.update_card(
            f"{m.total_collisions} / {m.total_crashes}",
            f"bliskie minięcia: {m.total_near_misses}",
        )
        self.kpi_deg.update_card(
            f"Lód {dm['iced_area_pct']:.1f}%",
            f"Muldy i odsypy {dm['mogul_area_pct']:.1f}%",
        )

        self.canvas.draw_idle()

    # ==================================================================
    # Obsługa suwaków głównego panelu
    # ==================================================================
    def _get_effective_side_points(self) -> Tuple[List[List[float]], List[List[float]]]:
        """Zwraca niezależne listy punktów [pozycja, x] dla lewej i prawej granicy trasy."""
        s = self.config.slope
        if s.left_border_points and s.right_border_points:
            return copy.deepcopy(s.left_border_points), copy.deepcopy(s.right_border_points)
        l_pts: List[List[float]] = []
        r_pts: List[List[float]] = []
        for pt in s.border_points:
            pos = float(pt[0])
            w = float(pt[1])
            off = float(pt[2]) if len(pt) > 2 else 0.0
            c = s.width / 2.0 + off
            l_pts.append([round(pos, 3), round(max(0.5, c - w / 2.0), 2)])
            r_pts.append([round(pos, 3), round(min(s.width - 0.5, c + w / 2.0), 2)])
        return l_pts, r_pts

    def _ensure_asymmetric_borders(self) -> None:
        if not (self.config.slope.left_border_points and self.config.slope.right_border_points):
            l_pts, r_pts = self._get_effective_side_points()
            self.config.slope.left_border_points = l_pts
            self.config.slope.right_border_points = r_pts

    def _sync_sliders_from_config(self) -> None:
        self.sl_length.set_value(float(self.config.slope.length))
        med_w = float(np.median(self.model.terrain.trail_width)) if hasattr(self, "model") else (
            float(np.median([pt[1] for pt in self.config.slope.border_points])) if self.config.slope.border_points else 48.0
        )
        self.sl_width.set_value(med_w)
        mean_ang = float(np.mean([pt[1] for pt in self.config.slope.inclination_points])) if self.config.slope.inclination_points else 18.0
        self.sl_angle.set_value(mean_ang)
        self.sl_skiers.set_value(float(self.config.population.skiers_per_wave))
        self.sl_duration.set_value(float(self.config.population.wave_duration))
        self.sl_fog.set_value(self.config.fog.density * 100.0)
        self.fog_mode_pl_var.set(FOG_MODE_TO_PL.get(self.config.fog.mode, "Cały stok"))
        self.sl_deg.set_value(self.config.degradation.scrape_rate / max(1e-6, BASE_SCRAPE_RATE))

    def _on_speed_mult(self, val: float) -> None:
        self.speed_mult_var = max(1.0, float(val))

    def _on_quick_live_slider(self, _val: float) -> None:
        self.config.population.skiers_per_wave = int(round(self.sl_skiers.get_value()))
        self.config.population.wave_duration = int(round(self.sl_duration.get_value()))
        self.config.fog.density = round(self.sl_fog.get_value() / 100.0, 3)
        self.config.fog.mode = PL_TO_FOG_MODE.get(self.fog_mode_pl_var.get(), "global")
        mult = self.sl_deg.get_value()
        self.config.degradation.enabled = mult > 0.01
        self.config.degradation.scrape_rate = round(BASE_SCRAPE_RATE * mult, 4)

        self.model.apply_live_config(self.config)
        self._refresh_fog_artists()
        self._update_views(full_redraw=False)

    def _on_quick_slope_slider(self, _val: float) -> None:
        new_len = int(round(self.sl_length.get_value()))
        target_w = float(self.sl_width.get_value())
        target_ang = float(self.sl_angle.get_value())

        self.config.slope.length = new_len
        old_grid_w = float(self.config.slope.width)
        pts = self.config.slope.border_points
        cur_med = float(np.median(self.model.terrain.trail_width)) if hasattr(self, "model") else (
            float(np.median([p[1] for p in pts])) if pts else target_w
        )
        scale_w = target_w / max(4.0, cur_med)
        max_w = 12.0
        for p in pts:
            p[1] = round(max(6.0, float(p[1]) * scale_w), 2)
            off = abs(float(p[2])) if len(p) > 2 else 0.0
            max_w = max(max_w, p[1] + 2.0 * off)

        if self.config.slope.left_border_points and self.config.slope.right_border_points:
            old_c = old_grid_w / 2.0
            span_need = 12.0
            for p in self.config.slope.left_border_points:
                dist = (p[1] - old_c) * scale_w
                span_need = max(span_need, 2.0 * abs(dist))
                p[1] = dist  # tymczasowo względem środka
            for p in self.config.slope.right_border_points:
                dist = (p[1] - old_c) * scale_w
                span_need = max(span_need, 2.0 * abs(dist))
                p[1] = dist
            new_grid_w = int(max(24, math.ceil(max(max_w, span_need) + 12.0)))
            new_c = new_grid_w / 2.0
            for p in self.config.slope.left_border_points:
                p[1] = round(float(np.clip(new_c + p[1], 0.5, new_grid_w - 4.5)), 2)
            for p in self.config.slope.right_border_points:
                p[1] = round(float(np.clip(new_c + p[1], 4.5, new_grid_w - 0.5)), 2)
            self.config.slope.width = new_grid_w
        else:
            self.config.slope.width = int(max(24, math.ceil(max_w + 12.0)))

        ipts = self.config.slope.inclination_points
        cur_ang = float(np.mean([p[1] for p in ipts])) if ipts else target_ang
        delta_ang = target_ang - cur_ang
        for p in ipts:
            p[1] = round(float(np.clip(p[1] + delta_ang, 2.0, 50.0)), 2)

        if self.model.simulation_step == 0 and not self.model.all_skiers:
            self.rebuild_simulation()
        else:
            self.status_var.set("Zmieniono wymiary lub nachylenie stoku – kliknij „Reset”, aby przebudować siatkę trasy.")

    def _on_preset_selected(self, _event: Any) -> None:
        name = self.preset_var.get()
        if name in SLOPE_PRESETS:
            self.config.slope = preset_slope(name)
            self._sync_sliders_from_config()
            self.rebuild_simulation()

    # ==================================================================
    # Sterowanie przebiegiem (Start, Pauza, Fale, Krok, Reset)
    # ==================================================================
    def _set_badge(self, text: str, bg: str) -> None:
        self.state_badge.configure(text=text, bg=bg)

    def toggle_run(self) -> None:
        if self.is_running:
            self.pause()
        else:
            self.start()

    def start(self) -> None:
        self._on_quick_live_slider(0.0)
        if self.model.wave_count == 0 and not self.model.release_queue and not self.model.active_skiers:
            self.model.start_wave()
        elif not self.model.release_queue and not self.model.active_skiers:
            self.model.start_wave()
        self.is_running = True
        self.btn_run.configure(text="⏸ Pauza")
        self._set_badge(f"FALA #{self.model.wave_count} W RUCHU", "#0d9488")
        self.status_var.set(f"Trwa zjazd fali #{self.model.wave_count} ({self.config.population.skiers_per_wave} narciarzy)...")
        self._schedule_tick()

    def pause(self) -> None:
        self.is_running = False
        self.btn_run.configure(text="▶ Start")
        self._set_badge("PAUZA", "#b45309")
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

    def _schedule_tick(self) -> None:
        if not self.is_running:
            return
        self._after_id = self.root.after(45, self._tick)

    def _tick(self) -> None:
        self._after_id = None
        if not self.is_running:
            return
        # Przy dt = 0.25 s wykonujemy odpowiednią liczbę podkroków na klatkę (~22 klatki/s)
        substeps = max(1, int(round(self.speed_mult_var * 0.22 / max(0.05, self.model.dt))))
        prev_completed = self.model.last_completed_wave
        paused_on_wave = False

        for _ in range(substeps):
            self.model.step()
            if self.model.last_completed_wave > prev_completed and self.pause_after_wave_var.get():
                paused_on_wave = True
                break
            if self.model.is_done:
                break

        self._update_views(full_redraw=False)

        if paused_on_wave:
            self.pause()
            w_num = self.model.last_completed_wave
            dm = self.model.terrain.degradation_metrics()
            self._set_badge(f"PO FALI #{w_num}", "#0891b2")
            self.status_var.set(
                f"Fala #{w_num} zjechała do mety. Stok zaktualizowany (lód: {dm['iced_area_pct']:.1f}%, "
                f"muldy: {dm['mogul_area_pct']:.1f}%). Kliknij „Nowa fala” lub „Start”, aby wypuścić kolejną grupę."
            )
            return

        if self.model.is_done:
            self.pause()
            self._set_badge("ZAKOŃCZONO", "#0f766e")
            self.status_var.set("Wszystkie zaplanowane fale ukończyły zjazd. Kliknij „Raport”, aby zobaczyć pełne statystyki.")
            return

        self._schedule_tick()

    def step_once(self) -> None:
        self.pause()
        self._on_quick_live_slider(0.0)
        if self.model.wave_count == 0 and not self.model.release_queue and not self.model.active_skiers:
            self.model.start_wave()
        # Pojedynczy krok = 1.0 s czasu symulacji (np. 4 podkroki po 0.25 s) dla wyraźnego postępu
        steps_1s = max(1, int(round(1.0 / max(0.05, self.model.dt))))
        for _ in range(steps_1s):
            self.model.step()
            if self.model.is_done:
                break
        self._update_views(full_redraw=False)
        self.status_var.set(f"Wykonano krok +1.0 s (czas symulacji: {self.model.sim_time:.1f} s).")

    def trigger_wave(self) -> None:
        self._on_quick_live_slider(0.0)
        wid = self.model.start_wave()
        if not self.is_running:
            self.is_running = True
            self.btn_run.configure(text="⏸ Pauza")
            self._schedule_tick()
        self._set_badge(f"FALA #{wid} W RUCHU", "#0d9488")
        self.status_var.set(
            f"Wypuszczono falę #{wid} ({self.config.population.skiers_per_wave} narciarzy w {self.config.population.wave_duration} s)."
        )

    def groom_slope(self) -> None:
        self.model.groom()
        self._update_views(full_redraw=False)
        self.status_var.set("Nawierzchnia stoku została wyratrakowana do świeżego śniegu.")

    def rebuild_simulation(self) -> None:
        self.pause()
        self.config.validate()
        self._sync_sliders_from_config()
        self.model = SkiModel(self.config, record_snapshots=True)
        self._set_badge("GOTOWY", "#0e7490")
        self._update_views(full_redraw=True)
        self.status_var.set(f"Zbudowano stok: {self.config.slope.name} ({self.config.slope.length} m).")

    # ==================================================================
    # Interaktywne rysowanie na mapie stoku
    # ==================================================================
    def _add_bottleneck_dialog(self) -> None:
        pos = simpledialog.askfloat(
            "Wąskie gardło", "Pozycja przewężenia wzdłuż stoku (0.10 – 0.90):",
            initialvalue=0.50, minvalue=0.10, maxvalue=0.90, parent=self.root,
        )
        if pos is None:
            return
        narrow_w = simpledialog.askfloat(
            "Wąskie gardło", "Szerokość trasy w przewężeniu [m]:",
            initialvalue=14.0, minvalue=5.0, maxvalue=float(self.config.slope.width - 6), parent=self.root,
        )
        if narrow_w is None:
            return
        pts = copy.deepcopy(self.config.slope.border_points)
        base_w = float(np.median([p[1] for p in pts])) if pts else 44.0
        span = 0.09
        pts = [p for p in pts if abs(float(p[0]) - pos) > span * 1.1]
        pts.extend([
            [round(max(0.0, pos - span), 3), round(base_w, 1), 0.0],
            [round(pos, 3), round(narrow_w, 1), 0.0],
            [round(min(1.0, pos + span), 3), round(base_w, 1), 0.0],
        ])
        pts.sort(key=lambda r: float(r[0]))
        self.config.slope.border_points = pts
        self.config.slope.left_border_points = []
        self.config.slope.right_border_points = []
        self.rebuild_simulation()

    def _on_canvas_motion(self, event: Any) -> None:
        if event.inaxes not in (self.ax_slope, self.ax_curves) or event.xdata is None or event.ydata is None:
            return
        t = self.model.terrain
        x = float(np.clip(event.xdata, 0.0, t.width - 1.0))
        y = float(np.clip(event.ydata, 0.0, t.length - 1.0))

        # Płynne przeciąganie uchwytu wybranej (lewej albo prawej) krawędzi stoku
        if (
            self._dragging_border_side in ("left", "right")
            and self._dragging_border_idx is not None
            and event.inaxes == self.ax_slope
            and self.model.simulation_step == 0
        ):
            yi = int(np.clip(round(y), 0, t.length - 1))
            rel_y = round(y / max(1.0, t.length - 1.0), 3)
            if self._dragging_border_side == "left":
                pts_side = self.config.slope.left_border_points
                new_x = round(float(np.clip(x, 0.5, t.right_f[yi] - 4.0)), 2)
            else:
                pts_side = self.config.slope.right_border_points
                new_x = round(float(np.clip(x, t.left_f[yi] + 4.0, t.width - 0.5)), 2)
            if 0 <= self._dragging_border_idx < len(pts_side):
                # Skrajne punkty (start=0.0, meta=1.0) przesuwają się tylko w poziomie
                fixed_end = pts_side[self._dragging_border_idx][0] in (0.0, 1.0) and self._dragging_border_idx in (0, len(pts_side) - 1)
                pts_side[self._dragging_border_idx][1] = new_x
                if not fixed_end:
                    pts_side[self._dragging_border_idx][0] = rel_y
                self.model = SkiModel(self.config, record_snapshots=True)
                self._update_views(full_redraw=True)
                return

        xi, yi = int(round(x)), int(round(y))
        lb, rb = t.get_borders_float(y)
        self.cursor_var.set(
            f"x={x:4.1f} m, y={y:5.1f} m | szer.={rb-lb:4.1f} m | wys.={t.get_altitude(x, y):6.1f} m | "
            f"kąt={t.get_slope_angle(y):4.1f}° | śnieg={t.snow[yi, xi]:.2f} | lód={t.get_ice_intensity(x, y):.2f} | "
            f"muldy={t.get_mogul_roughness(x, y):.2f}"
        )

    def _on_canvas_release(self, _event: Any) -> None:
        if self._dragging_border_side is not None:
            self.config.slope.left_border_points.sort(key=lambda r: float(r[0]))
            self.config.slope.right_border_points.sort(key=lambda r: float(r[0]))
            self._dragging_border_side = None
            self._dragging_border_idx = None
            self.rebuild_simulation()

    def _on_canvas_click(self, event: Any) -> None:
        if event.inaxes != self.ax_slope or event.xdata is None or event.ydata is None:
            return
        tool = self.mouse_tool_var.get()
        if tool == "inspect":
            return
        if self.model.simulation_step > 0 or self.model.all_skiers:
            if not messagebox.askyesno(
                "Edycja geometrii stoku",
                "Modyfikacja kształtu stoku zresetuje bieżący przebieg symulacji. Czy kontynuować?",
                parent=self.root,
            ):
                return

        t = self.model.terrain
        x = float(np.clip(event.xdata, 0.0, t.width - 1.0))
        y = float(np.clip(event.ydata, 0.0, t.length - 1.0))
        yi = int(np.clip(round(y), 0, t.length - 1))
        rel_y = round(y / max(1.0, t.length - 1.0), 3)

        if tool == "border":
            self._ensure_asymmetric_borders()
            # Rozstrzygnięcie, czy kliknięto bliżej lewej czy prawej krawędzi stoku
            mid_x = 0.5 * (t.left_f[yi] + t.right_f[yi])
            side = "left" if x < mid_x else "right"
            pts_side = self.config.slope.left_border_points if side == "left" else self.config.slope.right_border_points

            if event.button == 3:
                if len(pts_side) > 2:
                    idx = int(np.argmin([abs(float(p[0]) - rel_y) for p in pts_side]))
                    del pts_side[idx]
                    self.rebuild_simulation()
            elif event.button == 1:
                if side == "left":
                    new_x = round(float(np.clip(x, 0.5, t.right_f[yi] - 4.0)), 2)
                else:
                    new_x = round(float(np.clip(x, t.left_f[yi] + 4.0, t.width - 0.5)), 2)
                idx_near = int(np.argmin([abs(float(p[0]) - rel_y) for p in pts_side])) if pts_side else -1
                if idx_near >= 0 and abs(float(pts_side[idx_near][0]) - rel_y) < 0.045:
                    if pts_side[idx_near][0] not in (0.0, 1.0):
                        pts_side[idx_near][0] = rel_y
                    pts_side[idx_near][1] = new_x
                    drag_idx = idx_near
                else:
                    pts_side.append([rel_y, new_x])
                    pts_side.sort(key=lambda r: float(r[0]))
                    drag_idx = next(i for i, p in enumerate(pts_side) if p[0] == rel_y and p[1] == new_x)
                self.rebuild_simulation()
                self._dragging_border_side = side
                self._dragging_border_idx = drag_idx

        elif tool == "obstacle":
            obs = copy.deepcopy(self.config.slope.obstacles)
            if event.button == 3 and obs:
                del obs[int(np.argmin([math.hypot(o["x"] - x, o["y"] - y) for o in obs]))]
            elif event.button == 1:
                obs.append({"x": round(x, 1), "y": round(y, 1), "r": 1.8, "label": f"Przeszkoda {len(obs)+1}"})
            self.config.slope.obstacles = obs
            self.rebuild_simulation()

        elif tool == "ice":
            patches = copy.deepcopy(self.config.slope.ice_patches)
            if event.button == 3 and patches:
                del patches[int(np.argmin([math.hypot(p["x"] - x, p["y"] - y) for p in patches]))]
            elif event.button == 1:
                patches.append({"x": round(x, 1), "y": round(y, 1), "rx": 4.5, "ry": 14.0, "intensity": 0.80})
            self.config.slope.ice_patches = patches
            self.rebuild_simulation()

        elif tool == "mogul":
            mogs = copy.deepcopy(self.config.slope.mogul_fields)
            if event.button == 3 and mogs:
                del mogs[int(np.argmin([math.hypot(p["x"] - x, p["y"] - y) for p in mogs]))]
            elif event.button == 1:
                mogs.append({"x": round(x, 1), "y": round(y, 1), "rx": 5.0, "ry": 15.0, "intensity": 0.70})
            self.config.slope.mogul_fields = mogs
            self.rebuild_simulation()

    # ==================================================================
    # Okno zaawansowanej kalibracji wszystkich współczynników modelu
    # ==================================================================
    def open_advanced_calibration_window(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Zaawansowana kalibracja wszystkich parametrów modelu")
        win.geometry("820x720")
        win.configure(bg=UI_BG)
        win.transient(self.root)

        bindings: List[Callable[[], None]] = []
        help_var = tk.StringVar(
            value="Kliknij wybrane pole, aby zobaczyć jego zakres wartości, jednostkę oraz dokładny opis matematyczny."
        )

        top = tk.Frame(win, bg=UI_BG, padx=10, pady=8)
        top.pack(fill="x")
        tk.Label(
            top, text="PEŁNA KALIBRACJA PARAMETRÓW MODELU",
            bg=UI_BG, fg=UI_ACCENT_BRIGHT, font=("DejaVu Sans", 10, "bold"),
        ).pack(side="left")
        ttk.Button(top, text="Wczytaj plik JSON...", command=lambda: self._load_json_into_adv(win)).pack(side="right", padx=3)
        ttk.Button(top, text="Zapisz plik JSON...", command=lambda: self._save_json_from_adv(bindings, editors, win)).pack(side="right", padx=3)

        nb = ttk.Notebook(win)
        nb.pack(fill="both", expand=True, padx=10, pady=4)

        def make_tab(title: str) -> tk.Frame:
            sf = ScrollableFrame(nb, bg_color=UI_CARD)
            nb.add(sf, text=title)
            return sf.inner

        def add_fields(parent: tk.Widget, getter: Callable[[], Any], sec_title: str) -> None:
            box = tk.Frame(parent, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, padx=10, pady=8)
            box.pack(fill="x", pady=5)
            tk.Label(box, text=sec_title, bg=UI_CARD, fg=UI_ACCENT_BRIGHT, font=("DejaVu Sans", 9, "bold")).grid(
                row=0, column=0, columnspan=2, sticky="w", pady=(0, 6)
            )
            obj = getter()
            row = 1
            for f in fields(obj):
                md = f.metadata
                kind = md.get("kind")
                if kind in ("points", "objects"):
                    continue
                label_txt = md.get("label") or f.name
                unit = md.get("unit") or ""
                lo, hi = md.get("min"), md.get("max")
                choices = md.get("choices")
                rng_txt = f" [zakres: {lo:g}–{hi:g}{' ' + unit if unit else ''}]" if lo is not None and hi is not None else (
                    f" [opcje: {', '.join(choices)}]" if choices else ""
                )
                full_help = f"{label_txt} ({f.name}){rng_txt} — {md.get('help') or ''}"

                val = getattr(obj, f.name)
                lbl = tk.Label(box, text=f"{label_txt} [{unit}]" if unit else label_txt, bg=UI_CARD, fg=UI_TEXT, font=("DejaVu Sans", 8))
                lbl.grid(row=row, column=0, sticky="w", pady=2, padx=(0, 12))
                lbl.bind("<Button-1>", lambda _e, h=full_help: help_var.set(h))
                fname = f.name

                if isinstance(val, bool):
                    bv = tk.BooleanVar(value=val)
                    w = ttk.Checkbutton(box, variable=bv)
                    w.grid(row=row, column=1, sticky="w", pady=2)
                    w.bind("<FocusIn>", lambda _e, h=full_help: help_var.set(h))
                    bindings.append(lambda g=getter, n=fname, v=bv: setattr(g(), n, bool(v.get())))
                elif choices:
                    sv = tk.StringVar(value=str(val))
                    w = ttk.Combobox(box, textvariable=sv, values=list(choices), state="readonly", width=22)
                    w.grid(row=row, column=1, sticky="ew", pady=2)
                    w.bind("<FocusIn>", lambda _e, h=full_help: help_var.set(h))
                    bindings.append(lambda g=getter, n=fname, v=sv: setattr(g(), n, v.get().strip()))
                elif kind == "weights" and isinstance(val, dict):
                    sv = tk.StringVar(value=", ".join(f"{k}:{w_v:g}" for k, w_v in val.items()))
                    w = ttk.Entry(box, textvariable=sv, width=28)
                    w.grid(row=row, column=1, sticky="ew", pady=2)
                    w.bind("<FocusIn>", lambda _e, h=full_help: help_var.set(h + " (format: styl:waga, styl:waga)"))
                    bindings.append(lambda g=getter, n=fname, v=sv: setattr(g(), n, _parse_weights(v.get(), getattr(g(), n))))
                elif kind == "floats" and isinstance(val, list):
                    sv = tk.StringVar(value=", ".join(f"{x:g}" for x in val))
                    w = ttk.Entry(box, textvariable=sv, width=28)
                    w.grid(row=row, column=1, sticky="ew", pady=2)
                    w.bind("<FocusIn>", lambda _e, h=full_help: help_var.set(h))
                    bindings.append(lambda g=getter, n=fname, v=sv: setattr(g(), n, _parse_floats(v.get(), getattr(g(), n))))
                elif isinstance(val, int):
                    sv = tk.StringVar(value=str(val))
                    w = ttk.Spinbox(box, from_=int(lo or -999999), to=int(hi or 999999), increment=1, textvariable=sv, width=18)
                    w.grid(row=row, column=1, sticky="ew", pady=2)
                    w.bind("<FocusIn>", lambda _e, h=full_help: help_var.set(h))
                    bindings.append(lambda g=getter, n=fname, v=sv: setattr(g(), n, _safe_int(v.get(), getattr(g(), n))))
                elif isinstance(val, float):
                    sv = tk.StringVar(value=f"{val:g}")
                    inc = 0.05 if (hi is not None and hi <= 3.0) else 0.5
                    w = ttk.Spinbox(box, from_=float(lo or -1e6), to=float(hi or 1e6), increment=inc, textvariable=sv, width=18)
                    w.grid(row=row, column=1, sticky="ew", pady=2)
                    w.bind("<FocusIn>", lambda _e, h=full_help: help_var.set(h))
                    bindings.append(lambda g=getter, n=fname, v=sv: setattr(g(), n, _safe_float(v.get(), getattr(g(), n))))
                else:
                    sv = tk.StringVar(value=str(val))
                    w = ttk.Entry(box, textvariable=sv, width=24)
                    w.grid(row=row, column=1, sticky="ew", pady=2)
                    w.bind("<FocusIn>", lambda _e, h=full_help: help_var.set(h))
                    bindings.append(lambda g=getter, n=fname, v=sv: setattr(g(), n, v.get().strip()))
                row += 1
            box.columnconfigure(1, weight=1)

        t_slope = make_tab("Stok i punkty")
        add_fields(t_slope, lambda: self.config.slope, "Wymiary i właściwości stoku")
        ed_border = PointsListEditor(
            t_slope, "Punkty kontrolne szerokości i osi trasy",
            [("pos", "Pozycja (0–1)", 100), ("w", "Szerokość [m]", 110), ("off", "Środek Δx [m]", 110)],
            is_dict=False, default_row=lambda: [0.5, 36.0, 0.0],
        )
        ed_border.set_items(self.config.slope.border_points)
        ed_border.pack(fill="x", pady=4)

        ed_incl = PointsListEditor(
            t_slope, "Punkty kontrolne kąta nachylenia",
            [("pos", "Pozycja (0–1)", 140), ("ang", "Kąt nachylenia [°]", 150)],
            is_dict=False, default_row=lambda: [0.5, 18.0],
        )
        ed_incl.set_items(self.config.slope.inclination_points)
        ed_incl.pack(fill="x", pady=4)

        ed_obs = PointsListEditor(
            t_slope, "Przeszkody stałe (słupy, armatki)",
            [("x", "x [m]", 70), ("y", "y [m]", 75), ("r", "Promień [m]", 85), ("label", "Opis", 150)],
            is_dict=True, default_row=lambda: {"x": 30.0, "y": 175.0, "r": 1.8, "label": "Słup"},
        )
        ed_obs.set_items(self.config.slope.obstacles)
        ed_obs.pack(fill="x", pady=4)

        ed_ice = PointsListEditor(
            t_slope, "Startowe plamy lodu",
            [("x", "x", 65), ("y", "y", 65), ("rx", "rx", 65), ("ry", "ry", 65), ("intensity", "Intensywność", 95)],
            is_dict=True, default_row=lambda: {"x": 30.0, "y": 150.0, "rx": 4.5, "ry": 14.0, "intensity": 0.8},
        )
        ed_ice.set_items(self.config.slope.ice_patches)
        ed_ice.pack(fill="x", pady=4)

        ed_mog = PointsListEditor(
            t_slope, "Startowe pola muld",
            [("x", "x", 65), ("y", "y", 65), ("rx", "rx", 65), ("ry", "ry", 65), ("intensity", "Chropowatość", 95)],
            is_dict=True, default_row=lambda: {"x": 30.0, "y": 240.0, "rx": 5.0, "ry": 15.0, "intensity": 0.7},
        )
        ed_mog.set_items(self.config.slope.mogul_fields)
        ed_mog.pack(fill="x", pady=4)

        editors = (ed_border, ed_incl, ed_obs, ed_ice, ed_mog)

        t_pop = make_tab("Populacja i bieg")
        add_fields(t_pop, lambda: self.config.population, "Harmonogram fal i udziały grup")
        add_fields(t_pop, lambda: self.config.simulation, "Parametry kroku czasowego i ziarna")

        t_env = make_tab("Mgła i degradacja")
        add_fields(t_env, lambda: self.config.fog, "Model mgły i widoczności")
        add_fields(t_env, lambda: self.config.degradation, "Model ścierania i spychania śniegu")

        t_phys = make_tab("Fizyka i decyzje")
        add_fields(t_phys, lambda: self.config.physics, "Równania ruchu i tarcia")
        add_fields(t_phys, lambda: self.config.behavior, "Rytm łuków i wykładniki sterowności")
        add_fields(t_phys, lambda: self.config.collision, "Strefy unikania i progi kolizji")

        t_prof = make_tab("Umiejętności i style")
        for sk in SKILLS:
            add_fields(t_prof, lambda k=sk: self.config.skills[k], f"Poziom umiejętności: {SKILL_LABELS[sk]}")
        for st in STYLES:
            add_fields(t_prof, lambda k=st: self.config.styles[k], f"Styl jazdy: {STYLE_LABELS[st]}")

        help_frame = tk.Frame(win, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, padx=10, pady=8)
        help_frame.pack(fill="x", padx=10, pady=4)
        tk.Label(help_frame, textvariable=help_var, bg=UI_CARD, fg=UI_TEXT, wraplength=760, justify="left", font=("DejaVu Sans", 8)).pack(fill="x")

        bottom = tk.Frame(win, bg=UI_BG, padx=10, pady=8)
        bottom.pack(fill="x")

        def apply_live() -> None:
            self._pull_adv(bindings, editors)
            self._sync_sliders_from_config()
            self.model.apply_live_config(self.config)
            self._refresh_fog_artists()
            self._update_views(full_redraw=False)

        def apply_and_rebuild() -> None:
            self._pull_adv(bindings, editors)
            self.rebuild_simulation()
            win.destroy()

        ttk.Button(bottom, text="Zastosuj na żywo (bez resetu stoku)", command=apply_live).pack(side="left", padx=4)
        ttk.Button(bottom, text="Zastosuj i przebuduj stok", style="Primary.TButton", command=apply_and_rebuild).pack(side="left", padx=4)
        ttk.Button(bottom, text="Zamknij", command=win.destroy).pack(side="right", padx=4)

    def _pull_adv(self, bindings: List[Callable[[], None]], editors: Tuple[PointsListEditor, ...]) -> None:
        for fn in bindings:
            fn()
        new_bp = editors[0].get_items()
        if new_bp != self.config.slope.border_points:
            self.config.slope.left_border_points = []
            self.config.slope.right_border_points = []
        self.config.slope.border_points = new_bp
        self.config.slope.inclination_points = editors[1].get_items()
        self.config.slope.obstacles = editors[2].get_items()
        self.config.slope.ice_patches = editors[3].get_items()
        self.config.slope.mogul_fields = editors[4].get_items()
        self.config.validate()

    def _save_json_from_adv(self, bindings: List[Callable[[], None]], editors: Tuple[PointsListEditor, ...], parent: tk.Toplevel) -> None:
        self._pull_adv(bindings, editors)
        path = filedialog.asksaveasfilename(
            parent=parent, title="Zapisz konfigurację modelu",
            defaultextension=".json", filetypes=[("Pliki JSON", "*.json")],
            initialfile="konfiguracja_stoku.json",
        )
        if path:
            self.config.save(path)
            messagebox.showinfo("Zapisano", f"Konfiguracja została zapisana do pliku:\n{path}", parent=parent)

    def _load_json_into_adv(self, parent: tk.Toplevel) -> None:
        path = filedialog.askopenfilename(
            parent=parent, title="Wczytaj konfigurację modelu",
            filetypes=[("Pliki JSON", "*.json")],
        )
        if path:
            try:
                self.config = SimConfig.load(path)
                self.rebuild_simulation()
                parent.destroy()
            except Exception as exc:
                messagebox.showerror("Błąd odczytu", f"Nie udało się wczytać konfiguracji:\n{exc}", parent=parent)

    # ==================================================================
    # Okno Raportu Końcowego (ciemny motyw + eksport plików)
    # ==================================================================
    def finish_and_report(self) -> None:
        self.pause()
        self.model.terrain.commit_pending_degradation()
        self._update_views(full_redraw=False)

        stats = compute_statistics(self.model)
        report_txt = format_report_text(stats)

        win = tk.Toplevel(self.root)
        win.title("Raport końcowy z symulacji zjazdów narciarzy")
        win.geometry("1020x760")
        win.configure(bg=UI_BG)
        win.transient(self.root)

        hdr = tk.Frame(win, bg=UI_BG, padx=12, pady=10)
        hdr.pack(side="top", fill="x")
        tk.Label(
            hdr,
            text=f"RAPORT Z SYMULACJI  —  zjechało {stats['finished_skiers']}/{stats['total_skiers']} narciarzy  •  "
                 f"fale: {stats['overview']['waves_started']}  •  czas: {stats['sim_time_s']:.1f} s",
            bg=UI_BG, fg=UI_ACCENT_BRIGHT, font=("DejaVu Sans", 10, "bold"),
        ).pack(side="left")

        txt_wrap = tk.Frame(win, bg=UI_CARD, highlightbackground=UI_BORDER, highlightthickness=1, padx=2, pady=2)
        txt_wrap.pack(fill="both", expand=True, padx=12)
        txt_widget = tk.Text(
            txt_wrap, wrap="none", font=("DejaVu Sans Mono", 9),
            bg=UI_INPUT, fg=UI_TEXT, insertbackground=UI_ACCENT_BRIGHT, relief="flat", padx=10, pady=8,
        )
        ysb = ttk.Scrollbar(txt_wrap, orient="vertical", command=txt_widget.yview)
        xsb = ttk.Scrollbar(txt_wrap, orient="horizontal", command=txt_widget.xview)
        txt_widget.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        txt_widget.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        txt_wrap.rowconfigure(0, weight=1)
        txt_wrap.columnconfigure(0, weight=1)
        txt_widget.insert("1.0", report_txt)
        txt_widget.configure(state="disabled")

        btn_bar = tk.Frame(win, bg=UI_BG, padx=12, pady=10)
        btn_bar.pack(side="bottom", fill="x")

        def export_md_json() -> None:
            p = filedialog.asksaveasfilename(
                parent=win, title="Zapisz raport (.md oraz .json)",
                defaultextension=".md", filetypes=[("Dokument Markdown", "*.md")],
                initialdir="data", initialfile="simulation_report.md",
            )
            if p:
                paths = save_report(self.model, p, stats=stats)
                messagebox.showinfo("Zapisano raport", f"Zapisano pliki:\n• {paths['markdown']}\n• {paths['json']}", parent=win)

        def export_png() -> None:
            p = filedialog.asksaveasfilename(
                parent=win, title="Zapisz wykresy podsumowujące (.png)",
                defaultextension=".png", filetypes=[("Obraz PNG", "*.png")],
                initialdir="data", initialfile="simulation_result.png",
            )
            if p:
                out = SkiVisualizer(self.model).render_dashboard(p)
                messagebox.showinfo("Zapisano wykresy", f"Zapisano obraz:\n{out}", parent=win)

        def export_gif() -> None:
            if self.model.simulation_step == 0:
                messagebox.showinfo("Brak danych", "Przeprowadź najpierw zjazd co najmniej jednej fali.", parent=win)
                return
            p = filedialog.asksaveasfilename(
                parent=win, title="Zapisz animację przebiegu (.gif)",
                defaultextension=".gif", filetypes=[("Animacja GIF", "*.gif")],
                initialdir="data", initialfile="simulation_demo.gif",
            )
            if p:
                win.configure(cursor="watch")
                win.update_idletasks()
                try:
                    out = SkiVisualizer(self.model).render_animation(p, fps=12)
                    messagebox.showinfo("Zapisano animację", f"Animacja została zapisana:\n{out}", parent=win)
                finally:
                    win.configure(cursor="")

        def copy_clip() -> None:
            self.root.clipboard_clear()
            self.root.clipboard_append(report_txt)
            messagebox.showinfo("Skopiowano", "Treść raportu została skopiowana do schowka.", parent=win)

        ttk.Button(btn_bar, text="💾 Zapisz raport (.md + .json)", style="Primary.TButton", command=export_md_json).pack(side="left", padx=4)
        ttk.Button(btn_bar, text="🖼 Zapisz wykresy (.png)", command=export_png).pack(side="left", padx=4)
        ttk.Button(btn_bar, text="🎬 Eksportuj animację (.gif)", command=export_gif).pack(side="left", padx=4)
        ttk.Button(btn_bar, text="📋 Kopiuj raport", command=copy_clip).pack(side="left", padx=4)
        ttk.Button(btn_bar, text="Zamknij", command=win.destroy).pack(side="right", padx=4)

    def _on_close(self) -> None:
        self.pause()
        plt.close(self.fig)
        self.root.destroy()


# ---------------------------------------------------------------------------
# Pomocnicze konwertery formularzy
# ---------------------------------------------------------------------------


def _safe_int(txt: str, fallback: int) -> int:
    try:
        return int(round(float(txt.replace(",", ".").strip())))
    except ValueError:
        return fallback


def _safe_float(txt: str, fallback: float) -> float:
    try:
        return float(txt.replace(",", ".").strip())
    except ValueError:
        return fallback


def _parse_floats(txt: str, fallback: List[float]) -> List[float]:
    parts = [p.strip() for p in txt.split(",") if p.strip()]
    if not parts:
        return []
    try:
        return [float(p) for p in parts]
    except ValueError:
        return fallback


def _parse_weights(txt: str, fallback: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in txt.split(","):
        if ":" not in item:
            continue
        k, val = item.split(":", 1)
        try:
            out[k.strip()] = float(val.strip())
        except ValueError:
            return fallback
    return out if out else fallback


def launch_gui(config: Optional[SimConfig] = None) -> int:
    """Uruchamia aplikację okienkową GUI."""
    root = tk.Tk()
    SkiSimulationApp(root, initial_config=config)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(launch_gui())
