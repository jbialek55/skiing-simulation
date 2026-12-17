"""Model stoku narciarskiego 2.5D (Kamiński 2026).

Zawiera:
- Reprezentację regularnej siatki 1m x 1m z profilami wysokościowymi h(x, y),
- Dynamiczną stygmergię stoku: degradację pokrywy śnieżnej S(x, y),
  samoistne powstawanie kolistych/eliptycznych plam lodu i muld pod krawędziami nart,
- Strefy przeszkód stałych (np. słupy podpory wyciągu z twardym zakazem p_c = 0),
- Maski buforowe wokół krawędzi i przeszkód (p_c = d / r).
"""

from __future__ import annotations

from typing import Tuple, Dict, List, Optional
import numpy as np


class SlopeGrid25D:
    """Dwuiipółwymiarowa regularna siatka reprezentująca stok narciarski.

    Komórki o wymiarach 1m x 1m.
    y = 0: początek (góra stoku)
    y = length - 1: koniec (dół stoku)
    x = 0 .. width - 1: oś poprzeczna
    """

    def __init__(
        self,
        width: int = 40,
        length: int = 350,
        buffer_zone_r: int = 3,
        use_kasprowy_profile: bool = True,
        base_altitude: float = 1987.0,
    ) -> None:
        self.width = width
        self.length = length
        self.r = buffer_zone_r
        self.base_altitude = base_altitude

        # Siatka bazowej wysokości terenu h(x, y)
        self.heights = np.zeros((self.length, self.width), dtype=float)
        # Siatka dostępności krawędzi trasy (bez przeszkód punktowych)
        self.border_p_c = np.zeros((self.length, self.width), dtype=float)
        # Siatka dostępności krawędzi i przeszkód p_c(x, y) [0.0 .. 1.0]
        self.p_c = np.zeros((self.length, self.width), dtype=float)

        # Dynamiczne warstwy nawierzchni (stygmergia)
        # Pokrywa śnieżna S(x, y): startowo 1.0 (ubity świeży sztruks)
        self.snow_cover = np.ones((self.length, self.width), dtype=float)
        # Siatka oblodzenia I(x, y) w zakresie [0.0, 1.0]
        self.ice_map = np.zeros((self.length, self.width), dtype=float)
        # Siatka chropowatości/muld B(x, y) w zakresie [0.0, 1.0]
        self.moguls_map = np.zeros((self.length, self.width), dtype=float)
        # Kopie stanu początkowego (statyczne plamy sprzed przejazdów – dla animacji GIF)
        self.initial_ice_map = np.zeros((self.length, self.width), dtype=float)
        self.initial_moguls_map = np.zeros((self.length, self.width), dtype=float)
        # Siatka gęstości mgły F(x, y) w zakresie [0.0, 1.0]
        self.fog_map = np.zeros((self.length, self.width), dtype=float)
        self.fog_density: float = 0.0
        self.fog_mode: str = "global"

        # Lista przeszkód stałych (np. podpory wyciągu krzesełkowego)
        self.obstacles: List[Dict[str, float]] = []

        # Ręcznie zdefiniowane obszary (opcjonalne cechy statyczne)
        self.ice_patches: List[Dict[str, float]] = []
        self.mogul_fields: List[Dict[str, float]] = []

        self._init_geometry(use_kasprowy_profile)

    def _init_geometry(self, use_kasprowy_profile: bool) -> None:
        """Inicjalizuje profil wysokościowy oraz maskę granic z buforami."""
        for y in range(self.length):
            left, right = self.get_borders_at(y)
            for x in range(self.width):
                # 1. Profil wysokościowy (Kasprowy Wierch)
                if use_kasprowy_profile:
                    prog = y / float(self.length)
                    if prog < 0.5:
                        slope_grad = 0.48 - 0.06 * (prog / 0.5)
                    else:
                        slope_grad = 0.42 - 0.15 * ((prog - 0.5) / 0.5)

                    vertical_drop = y * slope_grad
                    cross_profile = 0.015 * ((x - (left + right) / 2.0) ** 2)
                    self.heights[y, x] = self.base_altitude - vertical_drop + cross_profile
                else:
                    self.heights[y, x] = self.base_altitude - 0.40 * y

                # 2. Maska dostępności i strefa buforowa p_c = d / r (Równanie 4.1)
                if x < left or x > right:
                    self.border_p_c[y, x] = 0.0
                else:
                    dist_to_border = min(x - left, right - x)
                    if dist_to_border < self.r:
                        self.border_p_c[y, x] = float(dist_to_border) / float(self.r)
                    else:
                        self.border_p_c[y, x] = 1.0
                self.p_c[y, x] = self.border_p_c[y, x]

    def get_borders_at(self, y: int) -> Tuple[int, int]:
        """Zwraca (x_left, x_right) dopuszczalnego korytarza zjazdu na wysokości y."""
        center = self.width / 2.0
        prog = y / max(1, self.length)
        half_width = 11.0 + 3.0 * np.cos(2.0 * np.pi * prog) + 1.5 * np.sin(np.pi * prog)
        curvature = 2.5 * np.sin(3.0 * np.pi * prog)

        left = int(np.clip(round(center - half_width + curvature), 0, self.width - 2))
        right = int(np.clip(round(center + half_width + curvature), left + 1, self.width - 1))
        return left, right

    def add_obstacle(self, center_x: int, center_y: int, radius: float = 2.0, label: str = "Wyciąg") -> None:
        """Dodaje stałą przeszkodę (np. słup kolejki/wyciągu) z absolutnym zakazem p_c = 0.0."""
        self.obstacles.append({
            "cx": float(center_x),
            "cy": float(center_y),
            "radius": float(radius),
            "label": label,
        })
        total_r = radius + self.r
        x_min = max(0, int(center_x - total_r - 1))
        x_max = min(self.width, int(center_x + total_r + 2))
        y_min = max(0, int(center_y - total_r - 1))
        y_max = min(self.length, int(center_y + total_r + 2))

        for gy in range(y_min, y_max):
            for gx in range(x_min, x_max):
                dist = np.hypot(gx - center_x, gy - center_y)
                if dist <= radius:
                    self.p_c[gy, gx] = 0.0
                elif dist < total_r:
                    buf_factor = (dist - radius) / float(self.r)
                    self.p_c[gy, gx] = min(self.p_c[gy, gx], float(buf_factor))

    def setup_default_features(
        self,
        include_obstacles: bool = True,
        include_initial_surface: bool = True,
    ) -> None:
        """Konfiguruje przeszkody stałe (słupy wyciągu) oraz opcjonalne startowe strefy lodu i muld."""
        if include_obstacles:
            # Słup wyciągu 1: górny odcinek
            self.add_obstacle(center_x=19, center_y=110, radius=2.0, label="Słup wyciągu 1")
            # Słup wyciągu 2: dolny odcinek
            self.add_obstacle(center_x=22, center_y=230, radius=2.0, label="Słup wyciągu 2")

        if include_initial_surface:
            # Początkowy okrągły płat lodu w przewężeniu stoku (dopasowany do proporcji wyświetlania)
            self.add_ice_patch(center_x=20, center_y=160, radius_x=4.0, radius_y=16.0, max_intensity=0.85)

            # Początkowe okrągłe pole muld
            self.add_mogul_field(center_x=18, center_y=280, radius_x=4.5, radius_y=18.0, max_roughness=0.75)

    def add_ice_patch(
        self,
        center_x: int,
        center_y: int,
        radius_x: float,
        radius_y: float,
        max_intensity: float = 0.90,
    ) -> None:
        """Dodaje eliptyczny/okrągły płat lodu o gładkich krawędziach."""
        self.ice_patches.append({
            "cx": center_x, "cy": center_y, "rx": radius_x, "ry": radius_y, "intensity": max_intensity
        })
        y_min = max(0, int(center_y - radius_y - 2))
        y_max = min(self.length, int(center_y + radius_y + 3))
        x_min = max(0, int(center_x - radius_x - 2))
        x_max = min(self.width, int(center_x + radius_x + 3))

        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                dist_sq = ((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2
                if dist_sq <= 1.0:
                    val = max_intensity * (1.0 - dist_sq)
                    self.ice_map[y, x] = max(self.ice_map[y, x], float(val))
                    self.initial_ice_map[y, x] = max(self.initial_ice_map[y, x], float(val))

    def add_mogul_field(
        self,
        center_x: int,
        center_y: int,
        radius_x: float,
        radius_y: float,
        max_roughness: float = 0.80,
    ) -> None:
        """Dodaje eliptyczne/okrągłe pole muld o radialnym profilu chropowatości."""
        self.mogul_fields.append({
            "cx": center_x, "cy": center_y, "rx": radius_x, "ry": radius_y, "roughness": max_roughness
        })
        y_min = max(0, int(center_y - radius_y - 2))
        y_max = min(self.length, int(center_y + radius_y + 3))
        x_min = max(0, int(center_x - radius_x - 2))
        x_max = min(self.width, int(center_x + radius_x + 3))

        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                dist_sq = ((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2
                if dist_sq <= 1.0:
                    val = max_roughness * (1.0 - dist_sq)
                    self.moguls_map[y, x] = max(self.moguls_map[y, x], float(val))
                    self.initial_moguls_map[y, x] = max(self.initial_moguls_map[y, x], float(val))

    def record_skier_action(
        self,
        old_x: int,
        old_y: int,
        new_x: int,
        new_y: int,
        v: float,
        turn_type: str,
    ) -> None:
        """Dynamiczna stygmergia stoku: degradacja pokrywy śnieżnej i powstawanie kolistych muld/lodu.

        Zamiast kwadratowych bloków, zeskrobywanie i odkładanie muld wykorzystuje radialny profil Gaussa.
        """
        dx = abs(new_x - old_x)
        dy = max(1, abs(new_y - old_y))
        transverse_ratio = float(dx) / float(dy)

        # Intensywność krawędziowania
        scrape_intensity = (v / 14.0) * (0.08 + 0.20 * transverse_ratio)

        # 1. Zeskrobywanie śniegu i wyłanianie lodu pod torem nart (kolisty promień wzdłuż wektora)
        steps_interp = max(1, int(np.hypot(dx, dy)))
        for s in range(steps_interp + 1):
            alpha = s / float(steps_interp)
            ix = int(round(old_x + alpha * (new_x - old_x)))
            iy = int(round(old_y + alpha * (new_y - old_y)))

            # Radialne zeskrobywanie w promieniu 1.8 m wokół buta/narty
            r_scrape = 2
            for qy in range(max(0, iy - r_scrape), min(self.length, iy + r_scrape + 1)):
                for qx in range(max(0, ix - r_scrape), min(self.width, ix + r_scrape + 1)):
                    d_sq = ((qx - ix) ** 2 + (qy - iy) ** 2) / (r_scrape ** 2)
                    if d_sq <= 1.0:
                        decay = (1.0 - d_sq) * 0.08 * scrape_intensity
                        self.snow_cover[qy, qx] = max(0.0, self.snow_cover[qy, qx] - decay)
                        if self.snow_cover[qy, qx] < 0.60:
                            ice_factor = (0.60 - self.snow_cover[qy, qx]) / 0.60
                            self.ice_map[qy, qx] = min(1.0, self.ice_map[qy, qx] + 0.15 * ice_factor * (1.0 - d_sq))

        # 2. Odkładanie śniegu w postaci kolistych garbów (muld) na zewnętrznej krawędzi skrętu
        if turn_type in ("left", "right") and dx > 0:
            # W lewo (dx < 0 na ekranie) -> śnieg leci w prawo (+x)
            # W prawo (dx > 0 na ekranie) -> śnieg leci w lewo (-x)
            dep_offset_x = -2.5 if turn_type == "left" else 2.5
            dep_cx = int(round(new_x + dep_offset_x))
            dep_cy = int(round(new_y + 1))

            r_mogul = 2
            for my in range(max(0, dep_cy - r_mogul), min(self.length, dep_cy + r_mogul + 1)):
                for mx in range(max(0, dep_cx - r_mogul), min(self.width, dep_cx + r_mogul + 1)):
                    left_b, right_b = self.get_borders_at(my)
                    if left_b <= mx <= right_b:
                        m_dist_sq = ((mx - dep_cx) ** 2 + (my - dep_cy) ** 2) / (r_mogul ** 2)
                        if m_dist_sq <= 1.0:
                            bump = (1.0 - m_dist_sq) * 0.30 * scrape_intensity
                            self.moguls_map[my, mx] = min(1.0, self.moguls_map[my, mx] + bump)
                            self.heights[my, mx] += 0.03 * bump

    def get_altitude(self, x: int, y: int) -> float:
        """Zwraca wysokość n.p.m. w punkcie (x, y)."""
        clamped_x = int(np.clip(x, 0, self.width - 1))
        clamped_y = int(np.clip(y, 0, self.length - 1))
        return float(self.heights[clamped_y, clamped_x])

    def get_slope_inclination(self, x: int, y: int) -> float:
        """Oblicza lokalne nachylenie terenu (h[y] - h[y+1]) wzdłuż stoku."""
        if y >= self.length - 1:
            return 0.30
        h_curr = self.get_altitude(x, y)
        h_next = self.get_altitude(x, y + 1)
        return max(0.0, h_curr - h_next)

    def get_ice_intensity(self, x: int, y: int) -> float:
        """Zwraca stopień oblodzenia w komórce (x, y) w zakresie [0.0, 1.0]."""
        clamped_x = int(np.clip(x, 0, self.width - 1))
        clamped_y = int(np.clip(y, 0, self.length - 1))
        return float(self.ice_map[clamped_y, clamped_x])

    def setup_fog(self, density: float = 0.0, mode: str = "global") -> None:
        """Konfiguruje pole mgły F(x, y) w zakresie [0.0, 1.0].

        Tryby:
        - 'global': jednolita mgła na całym stoku,
        - 'top': górna połowa stoku w chmurze (z płynnym przejściem),
        - 'zone': lokalna ławica mgły w środkowej części stoku (y ~ 25%-65%).
        """
        density = float(np.clip(density, 0.0, 1.0))
        self.fog_density = density
        self.fog_mode = mode
        self.fog_map.fill(0.0)

        if density <= 0.0:
            return

        if mode == "global":
            self.fog_map.fill(density)
        elif mode == "top":
            fade_start = int(0.48 * self.length)
            fade_end = int(0.62 * self.length)
            for y in range(self.length):
                if y <= fade_start:
                    self.fog_map[y, :] = density
                elif y < fade_end:
                    t = (y - fade_start) / float(max(1, fade_end - fade_start))
                    self.fog_map[y, :] = density * (1.0 - t)
        elif mode == "zone":
            y_in_start = int(0.22 * self.length)
            y_in_end = int(0.30 * self.length)
            y_out_start = int(0.58 * self.length)
            y_out_end = int(0.68 * self.length)
            for y in range(self.length):
                if y_in_end <= y <= y_out_start:
                    self.fog_map[y, :] = density
                elif y_in_start < y < y_in_end:
                    t = (y - y_in_start) / float(max(1, y_in_end - y_in_start))
                    self.fog_map[y, :] = density * t
                elif y_out_start < y < y_out_end:
                    t = (y - y_out_start) / float(max(1, y_out_end - y_out_start))
                    self.fog_map[y, :] = density * (1.0 - t)
        else:
            raise ValueError(f"Nieznany tryb mgły: {mode}. Dozwolone: 'global', 'top', 'zone'.")

    def get_fog_density(self, x: int, y: int) -> float:
        """Zwraca lokalną gęstość mgły F(x, y) w zakresie [0.0, 1.0]."""
        clamped_x = int(np.clip(x, 0, self.width - 1))
        clamped_y = int(np.clip(y, 0, self.length - 1))
        return float(self.fog_map[clamped_y, clamped_x])

    def get_visibility_range(
        self,
        x: int,
        y: int,
        r_min: float = 4.0,
        r_max: float = 35.0,
    ) -> float:
        """Oblicza zasięg widoczności R_vis [m] w punkcie (x, y) na podstawie mgły."""
        fog = self.get_fog_density(x, y)
        if fog <= 0.0:
            return 100.0
        return float(r_min + (r_max - r_min) * ((1.0 - fog) ** 2))

    def get_mogul_roughness(self, x: int, y: int) -> float:
        """Zwraca chropowatość/zmuldzenie w komórce (x, y) w zakresie [0.0, 1.0]."""
        clamped_x = int(np.clip(x, 0, self.width - 1))
        clamped_y = int(np.clip(y, 0, self.length - 1))
        return float(self.moguls_map[clamped_y, clamped_x])

    def extract_env_mask(
        self,
        agent_x: int,
        agent_y: int,
        v: int,
        ice_aversion: float = 0.5,
        mogul_aversion: float = 0.4,
        visibility_range: Optional[float] = None,
        fog_density: float = 0.0,
    ) -> np.ndarray:
        """Wycina fragment maski terenu p_c dla sąsiedztwa (2v+1) x (v+1) wokół narciarza.

        Punkty poza trasą mają p_c = 0.0.
        We mgle:
        - przeszkody stałe (słupy) poza zasięgiem widoczności R_vis nie są dostrzegane przez agenta,
        - spada kontrast śniegu (słabsze omijanie lodu i muld).
        """
        w = 2 * v + 1
        h = v + 1
        mask = np.zeros((h, w), dtype=float)

        x_start = agent_x - v
        x_end = agent_x + v + 1
        y_start = agent_y
        y_end = agent_y + v + 1

        grid_x_min = max(0, x_start)
        grid_x_max = min(self.width, x_end)
        grid_y_min = max(0, y_start)
        grid_y_max = min(self.length, y_end)

        if grid_x_max > grid_x_min and grid_y_max > grid_y_min:
            mask_x_min = grid_x_min - x_start
            mask_x_max = mask_x_min + (grid_x_max - grid_x_min)
            mask_y_min = grid_y_min - y_start
            mask_y_max = mask_y_min + (grid_y_max - grid_y_min)

            full_pc = self.p_c[grid_y_min:grid_y_max, grid_x_min:grid_x_max]
            ice_sub = self.ice_map[grid_y_min:grid_y_max, grid_x_min:grid_x_max]
            mogul_sub = self.moguls_map[grid_y_min:grid_y_max, grid_x_min:grid_x_max]

            # Utrata kontrastu nawierzchni we mgle (efekt 'białego mleka')
            eff_ice_aversion = ice_aversion * (1.0 - fog_density)
            eff_mogul_aversion = mogul_aversion * (1.0 - fog_density)

            if visibility_range is not None and fog_density > 0.0:
                gy_coords = np.arange(grid_y_min, grid_y_max)[:, np.newaxis]
                gx_coords = np.arange(grid_x_min, grid_x_max)[np.newaxis, :]
                dist_grid = np.hypot(gx_coords - agent_x, gy_coords - agent_y)
                visible = dist_grid <= visibility_range

                # Poza zasięgiem wzroku agent nie dostrzega słupów (widzi tylko granice trasy)
                border_pc = self.border_p_c[grid_y_min:grid_y_max, grid_x_min:grid_x_max]
                base_pc = np.where(visible, full_pc, border_pc)

                surface_penalty = (1.0 - eff_ice_aversion * ice_sub) * (1.0 - eff_mogul_aversion * mogul_sub)
                surface_penalty = np.where(visible, np.clip(surface_penalty, 0.05, 1.0), 1.0)
            else:
                base_pc = full_pc
                surface_penalty = (1.0 - eff_ice_aversion * ice_sub) * (1.0 - eff_mogul_aversion * mogul_sub)
                surface_penalty = np.clip(surface_penalty, 0.05, 1.0)

            # Punkty o base_pc == 0.0 (widoczny słup lub poza trasą) mają BEZWZGLĘDNIE 0.0
            combined = base_pc * surface_penalty
            combined[base_pc == 0.0] = 0.0
            mask[mask_y_min:mask_y_max, mask_x_min:mask_x_max] = combined

        return mask
