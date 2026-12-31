# Wieloagentowy Symulator Zjazdów Narciarzy (Stok 2.5D)

Stochastyczny, w pełni wyjaśnialny model wieloagentowy symulujący ruch narciarzy i snowboardzistów na dyskretnym stoku **2.5D** o siatce terenu $1\text{ m} \times 1\text{ m}$ i ciągłej kinematyce trajektorii $(x, y) \in \mathbb{R}^2$ z krokiem fizyki $\Delta t = 0.25\text{ s}$. Projekt zawiera nowoczesną **aplikację okienkową GUI** (w granatowo-turkusowym motywie), interaktywne narzędzia modelowania kształtu stoku i wąskich gardeł, falowy cykl wypuszczania narciarzy z dynamiczną degradacją nawierzchni (wyślizgiwanie lodu w miejscu przejazdu i spychanie śniegu pod narty), model mgły ograniczającej percepcję oraz moduł pełnego raportowania statystycznego.

---

## Spis treści

1. [Wymagania i instalacja](#1-wymagania-i-instalacja)
2. [Uruchamianie aplikacji (GUI oraz CLI)](#2-uruchamianie-aplikacji-gui-oraz-cli)
3. [Obsługa aplikacji okienkowej GUI i modelowanie stoku](#3-obsługa-aplikacji-okienkowej-gui-i-modelowanie-stoku)
4. [Struktura projektu](#4-struktura-projektu)
5. [Pełny opis matematyczny i fizyczny modelu](#5-pełny-opis-matematyczny-i-fizyczny-modelu)
   - [5.1. Reprezentacja stoku 2.5D, krawędzie, wąskie gardła i przeszkody](#51-reprezentacja-stoku-25d-krawędzie-wąskie-gardła-i-przeszkody)
   - [5.2. Cykl falowy i harmonogram wypuszczania narciarzy](#52-cykl-falowy-i-harmonogram-wypuszczania-narciarzy)
   - [5.3. Kinematyka gładkich krzywych zjazdowych i rozkład bazowy Skew-Normal](#53-kinematyka-gładkich-krzywych-zjazdowych-i-rozkład-bazowy-skew-normal)
   - [5.4. Maska środowiskowa, mgła i efektywny horyzont reakcji](#54-maska-środowiskowa-mgła-i-efektywny-horyzont-reakcji)
   - [5.5. Uważne unikanie kolizji, antycypacja torów i przyhamowanie w ruchu](#55-uważne-unikanie-kolizji-antycypacja-torów-i-przyhamowanie-w-ruchu)
   - [5.6. Fizyczny model prędkości, tarcia, krawędziowania i uślizgu na lodzie](#56-fizyczny-model-prędkości-tarcia-krawędziowania-i-uślizgu-na-lodzie)
   - [5.7. Dynamiczna degradacja stoku (lód w śladzie i spychanie śniegu pod narty)](#57-dynamiczna-degradacja-stoku-lód-w-śladzie-i-spychanie-śniegu-pod-narty)
   - [5.8. Ciągła detekcja kolizji, bliskich minięć oraz upadków](#58-ciągła-detekcja-kolizji-bliskich-minięć-oraz-upadków)
6. [Kompletny katalog parametrów modelu (zakresy, jednostki i opis działania)](#6-kompletny-katalog-parametrów-modelu-zakresy-jednostki-i-opis-działania)
7. [Raport końcowy i generowane statystyki](#7-raport-końcowy-i-generowane-statystyki)
8. [Testy automatyczne](#8-testy-automatyczne)

---

## 1. Wymagania i instalacja

Projekt wykorzystuje menedżer pakietów [`uv`](https://docs.astral.sh/uv/) (lub środowisko wirtualne `.venv`) oraz biblioteki `numpy`, `scipy`, `matplotlib`, `mesa` i standardowy moduł `tkinter`.

```bash
uv sync
```

---

## 2. Uruchamianie aplikacji (GUI oraz CLI)

### A. Aplikacja okienkowa GUI (tryb domyślny)

Uruchomienie bez argumentów (lub z flagą `--gui`) otwiera okno symulatora na czystym, szerokim stoku (350 m długości, 48 m szerokości trasy, fala 6 narciarzy w oknie 20 s, brak mgły, pauza po zjeździe fali):

```bash
uv run python main.py
# lub przez zainstalowany skrypt:
uv run skiing-simulation-gui
```

Możesz także otworzyć GUI ze wstępnie wybranym szablonem stoku lub plikiem JSON:

```bash
uv run python main.py --gui --preset "Wąskie gardło" --fog 0.6 --fog-mode zone
uv run python main.py --gui --config moja_konfiguracja.json
```

### B. Tryb wsadowy w terminalu (CLI – bez okna GUI)

Flaga `--batch` (lub podanie parametrów przebiegu, np. `--skiers`, `--waves`, `--output`, `--gif`) uruchamia symulację w konsoli, wypisuje pełny raport i zapisuje wykresy `.png` oraz raporty `.md` i `.json`:

```bash
# Domyślny szeroki, czysty stok – 4 fale po 6 narciarzy:
uv run python main.py --batch --skiers 6 --waves 4 \
    --output data/simulation_result.png \
    --report data/simulation_report.md

# Scenariusz trudnych warunków: wąskie gardło + mgła strefowa + animacja GIF:
uv run python main.py --batch --preset "Wąskie gardło" --skiers 12 --waves 3 --wave-duration 18 \
    --fog 0.75 --fog-mode zone \
    --gif data/simulation_demo.gif
```

Najważniejsze opcje CLI (`uv run python main.py --help`):

| Flaga | Opis działania |
|---|---|
| `--gui` / `--batch` | Uruchomienie aplikacji okienkowej GUI albo przebiegu konsolowego |
| `--config PLIK.json` | Wczytanie pełnej konfiguracji modelu z pliku JSON |
| `--save-config PLIK.json` | Zapis użytej konfiguracji do pliku JSON |
| `--preset NAZWA` | Gotowy szablon: `"Szeroki czysty stok (domyślny)"`, `"Wąskie gardło"`, `"Alpejski ze słupami wyciągu"`, `"Stromy z wypłaszczeniem"` |
| `--width`, `--length`, `--buffer-r` | Szerokość siatki [m], długość stoku [m] oraz szerokość strefy buforowej [m] |
| `--slope-angle KĄT` | Ustawienie stałego kąta nachylenia stoku w stopniach |
| `--no-features` | Wyłączenie wszystkich przeszkód i startowych stref terenowych |
| `--no-initial-surface` | Czysty sztruks na starcie ($S=1, I=0$) przy zachowaniu ewentualnych przeszkód |
| `--skiers X` | Liczba narciarzy $X$ w pojedynczej fali (domyślnie: `6`) |
| `--waves K` | Liczba fal wypuszczanych kolejno |
| `--wave-duration T` | Czas wypuszczania jednej fali w sekundach (domyślnie: `20`) |
| `--fog 0..1`, `--fog-mode` | Gęstość mgły oraz jej rozkład (`global`, `top`, `zone`, `bottom`) |
| `--degradation-mode` | `continuous` (aktualizacja co krok) lub `after_wave` (aktualizacja po zjeździe całej fali) |
| `--seed N`, `--max-steps S` | Ziarno generatora losowego oraz opcjonalny limit kroków |
| `--output`, `--report`, `--gif` | Ścieżki zapisu wykresu `.png`, raportu `.md`/`.json` oraz animacji `.gif` |

---

## 3. Obsługa aplikacji okienkowej GUI i modelowanie stoku

Interfejs w granatowo-turkusowej stylistyce zaprojektowano tak, aby główny ekran pozostawał maksymalnie przejrzysty, a pełna kalibracja każdego współczynnika była zawsze pod ręką:

1. **Górny pasek sterowania i 5 kart KPI na żywo**:
   - **5 przycisków**: **`▶ Start` / `⏸ Pauza`**, **`🎿 Nowa fala`** (wypuszcza kolejną grupę $X$ narciarzy na zaktualizowany stok), **`⏭ Krok`** (+1 s symulacji), **`🔄 Reset`** (odbudowa czystego stoku) oraz **`📊 Raport`** (podsumowanie wszystkich statystyk i eksport do `.md`, `.json`, `.png`, `.gif`).
   - **5 kart KPI**: bieżący czas i numer fali, liczba osób na stoku i na mecie, średnia prędkość [km/h], licznik kolizji / upadków / bliskich minięć oraz postęp degradacji trasy (% lodu i % muld).

2. **Lewy panel boczny (wygodne suwaki najważniejszych parametrów)**:
   - **Geometria stoku**: wybór szablonu trasy, suwaki długości stoku [m], szerokości trasy [m] oraz średniego nachylenia [°].
   - **Rozwijana sekcja `✏ Edytuj kształt i przeszkody na mapie ▾`**: pozwala jednym kliknięciem lub przeciągnięciem myszką na mapie stoku **niesymetrycznie kształtować wybraną krawędź trasy** (kliknięcie po lewej stronie osi modyfikuje wyłącznie lewą krawędź, kliknięcie po prawej stronie – wyłącznie prawą krawędź; PPM usuwa punkt po klikniętej stronie), wstawić przewężenie przyciskiem **`+ Wstaw wąskie gardło...`**, albo dodawać/usuwać przeszkody stałe, plamy lodu i pola muld.
   - **Fala narciarzy i ruch**: suwaki liczby narciarzy w fali ($X$), czasu wypuszczania [s], tempa animacji oraz przełącznik **`Pauza po zjeździe każdej fali`**.
   - **Pogoda i degradacja śniegu**: suwaki gęstości mgły [0–100%], strefy mgły, tempa degradacji stoku oraz przycisk **`🚜 Ratrakuj śnieg`**.
   - **`⚙ Zaawansowana kalibracja i pliki JSON...`**: otwiera dedykowane okno ze wszystkimi współczynnikami matematycznymi modelu pogrupowanymi w zakładki, tabelami punktów kontrolnych, polem pełnego opisu wybranego parametru oraz zapisem/odczytem plików JSON.

3. **Prawa przestrzeń wizualizacji**:
   - **Mapa stoku**: biały korytarz trasy na kontrastowym ciemnogranatowym tle; narciarze zjeżdżają jako **kolorowe kropki**, ścierając śnieg do błękitnego lodu w śladzie i spychając bursztynowe odsypy śniegu pod narty.
   - **Widok pomocniczy krzywych zjazdu**: umieszczony bezpośrednio obok stoku korytarz prezentujący **gładkie krzywe zjazdowe $x(y)$** poszczególnych fal narciarzy.
   - **Wykresy telemetryczne**: prędkości narciarzy [km/h] oraz narastanie oblodzenia i muld [%] w kolejnych falach.

---

## 4. Struktura projektu

```text
skiing-simulation/
├── main.py                              # Punkt wejścia aplikacji (GUI oraz CLI)
├── pyproject.toml                       # Konfiguracja pakietu i skryptów uruchomieniowych
├── README.md                            # Instrukcja uruchomienia i pełny opis modelu
├── src/skiing_simulation/
│   ├── __init__.py                      # Eksport publicznego API modelu
│   ├── config.py                        # Definicje wszystkich parametrów, zakresów, jednostek i opisów
│   ├── terrain.py                       # Stok 2.5D: granice PCHIP, nachylenie, mgła, degradacja śniegu
│   ├── distributions.py                 # Siatka kandydatów, gładka faza łuku, Skew-Normal, Hadamard
│   ├── agent.py                         # Klasa Skier: percepcja, bezwładność łuku i fizyka prędkości
│   ├── model.py                         # Klasa SkiModel: fale, antycypacja i detekcja kolizji, historia
│   ├── report.py                        # Obliczanie statystyk i formatowanie raportów (.txt/.md/.json)
│   ├── visualizer.py                    # Wykresy diagnostyczne PNG oraz animacje GIF
│   ├── gui.py                           # Aplikacja okienkowa Tkinter + Matplotlib
│   └── cli.py                           # Interfejs wiersza poleceń
├── tests/
│   └── test_simulation.py               # Zestaw testów jednostkowych i integracyjnych
└── data/                                # Wygenerowane raporty, wykresy i animacje
```

---

## 5. Pełny opis matematyczny i fizyczny modelu

### 5.1. Reprezentacja stoku 2.5D, krawędzie, wąskie gardła i przeszkody

- **Siatka nawierzchni i ciągła przestrzeń ruchu**: stan śniegu, lodu, mgły i wysokości przechowywany jest na regularnej siatce komórek $1\text{ m} \times 1\text{ m}$ o wymiarach `width` $\times$ `length` ($y = 0$ na szczycie, $y = L-1$ na mecie), natomiast położenia $(x, y) \in \mathbb{R}^2$ oraz wektory prędkości $(v_x, v_y)$ narciarzy są **ciągłe** i aktualizowane z krokiem $\Delta t = 0.25\text{ s}$, co eliminuje schodkowe załamania dyskretyzacji.
- **Granice trasy (symetryczne i niesymetryczne)**: lewa granica $x_{\text{lewa}}(y)$ oraz prawa granica $x_{\text{prawa}}(y)$ są interpolowane **niezależnie od siebie** metodą monotoniczną **PCHIP** (`border_smooth = True`) lub liniowo – z punktów profilu $(p_i, w_i, \delta_i)$ albo z niezależnych list punktów lewej i prawej krawędzi (`left_border_points`, `right_border_points`). Dzięki temu przesunięcie jednej strony trasy nie deformuje przeciwnej krawędzi. Lokalnie mniejszy odstęp $x_{\text{prawa}}(y) - x_{\text{lewa}}(y)$ tworzy **wąskie gardło**.
- **Profil wysokościowy**: z punktów kąta nachylenia $(p_j, \alpha_j)$ obliczany jest lokalny kąt $\alpha(y) \in [0^\circ, 60^\circ]$ oraz wysokość $h(y) = h_0 - \sum_{k < y}\tan\alpha(k)$.
- **Strefy buforowe**: w pasie o szerokości `buffer_r` od granic trasy oraz od przeszkód stałych o promieniu $r_{\text{obs}}$ bazowa dostępność terenu maleje liniowo zgodnie z $p_c = \text{clip}(d / r_{\text{bufor}}, 0, 1)$, osiągając $p_c = 0$ poza trasą i wewnątrz przeszkód.

### 5.2. Cykl falowy i harmonogram wypuszczania narciarzy

Każda fala wypuszcza $X =$ `skiers_per_wave` narciarzy (domyślnie `6`) w oknie czasowym $T =$ `wave_duration` sekund (domyślnie `20 s`). Startujący narciarz wybiera w strefie startowej punkt maksymalizujący odstęp od już jadących osób (nie mniejszy niż `start_clearance`). Po zjeździe fali użytkownik obserwuje zaktualizowaną degradację stoku i może wypuścić kolejną falę na zmienioną nawierzchnię (lub włączyć automatyczną pętlę fal).

### 5.3. Kinematyka gładkich krzywych zjazdowych i rozkład bazowy Skew-Normal

Aby trajektorie narciarzy tworzyły realistyczne, gładkie krzywe zjazdowe zamiast chaotycznej łamanej:

1. **Korytarz jazdy i sinusoidalna faza łuku**: każdy narciarz utrzymuje własny względny pas zjazdu $u_{\text{lane}} \in [0.12, 0.88]$ w poprzek aktualnej szerokości trasy (adaptowany płynnie podczas wyprzedzania i omijania przeszkód). W trakcie pojedynczego skrętu o czasie trwania $T_{\text{łuk}}$ i fazie $\phi = t_{\text{łuk}} / T_{\text{łuk}} \in [0, 1]$ docelowy kąt prowadzenia nart względem linii spadku wynosi:
   $$\theta_{\text{des}}(\phi) = \pm\,\theta_{\max,\text{styl}}\cdot \kappa_{\text{nachylenie}} \cdot (1 \pm a_{\text{asym}})\,\sin(\pi\phi) - \theta_{\text{korytarz}}\cdot \frac{x - x_{\text{lane}}}{0.3\,w(y)}$$
   Ponieważ $\sin(\pi\phi) = 0$ na początku ($\phi=0$) i na końcu łuku ($\phi=1$), przejście z lewej krawędzi na prawą zachodzi bez skoku pierwszej pochodnej (gładkie krzywe klasy $C^1$ o kształcie litery S). Kierunek kolejnego skrętu zmienia się rytmicznie (`p_turn_opposite = 0.92`), a w pobliżu granicy trasy zawsze kieruje narciarza bezpiecznie do wnętrza stoku.
2. **Ciągła siatka sąsiedztwa prędkościowego i wycentrowany rozkład Skew-Normal**: wokół pozycji $(x, y)$ budowana jest siatka kandydatów przemieszczenia $(\Delta X, \Delta Y)$ skalowana płynnie z zasięgiem kroku $d_{\text{step}} = v\cdot\Delta t$. Rozkład bazowy $B(\Delta Y, \Delta X)$ jest iloczynem zewnętrznym wycentrowanych gęstości skośnie normalnych o wartości oczekiwanej $(d_{\text{step}}\sin\theta_{\text{des}},\, d_{\text{step}}\cos\theta_{\text{des}})$, odchyleniu $\sigma\sqrt{\Delta t}$ oraz skośności $\gamma_x$ odpychającej od bliskiej krawędzi.
3. **Ważony iloczyn Hadamarda i bezwładność kierunkowa**: z rozkładu
   $$P(\Delta Y, \Delta X) \propto B(\Delta Y, \Delta X) \cdot M_{\text{teren}}(\Delta Y, \Delta X)^{\beta_{\text{ter}}} \cdot M_{\text{kol}}(\Delta Y, \Delta X)^{\beta_{\text{kol}}}$$
   losowany jest wektor intencji o kącie $\theta_{\text{raw}}$, który następnie podlega wygładzeniu bezwładnością kierunkową nart $\lambda =$ `heading_inertia`:
   $$\theta_{t} = \lambda_{\text{eff}}\,\theta_{t-1} + (1 - \lambda_{\text{eff}})\,\theta_{\text{raw}}$$
   Na czystym stoku $\lambda_{\text{eff}} \approx 0.65\text{–}0.74$ zapewnia idealnie płynny łuk; podczas manewru omijania przeszkody bezwładność maleje (zwinny unik), natomiast na silnym lodzie rośnie ku $0.93$ (narty ślizgają się wzdłuż dotychczasowego pędu).

### 5.4. Maska środowiskowa, mgła i efektywny horyzont reakcji

Gęstość mgły $F(x, y) \in [0, 1]$ wyznacza fizyczny zasięg widoczności $R_{\text{vis}} = r_{\min} + (r_{\text{clear}} - r_{\min})(1 - F)^k$, natomiast efektywny dystans, na którym narciarz zdąży zareagować na obiekt wyłaniający się z mgły, jest pomniejszony o drogę czasu reakcji:
$$R_{\text{eff}} = \max\!\big(2.2,\; R_{\text{vis}} - 0.5\,v\,t_r\,F^{1.4}\big)$$
Poza promieniem $R_{\text{eff}}$ przeszkody stałe oraz inni narciarze są niewidoczni w maskach decyzyjnych. Dodatkowo mgła obniża kontrast śniegu (słabsze dostrzeganie lodu i muld), zwiększa rozrzut toru $\sigma$, częstotliwość asekuracyjnych przyhamowań $p_{zw}$ oraz ogranicza prędkość docelową do prędkości bezpiecznego zatrzymania $v_{\text{safe}} = b_{\max}(-t_r + \sqrt{t_r^2 + 2 R_{\text{vis}} / b_{\max}})$ pomnożonej przez `fog_risk_factor`.

### 5.5. Uważne unikanie kolizji, antycypacja torów i przyhamowanie w ruchu

Model odzwierciedla zachowanie **uważnych narciarzy** (zgodnie z zasadami FIS odpowiedzialność spoczywa na narciarzu jadącym z góry):
1. **Predykcja jednoczesnej odległości torów**: dla każdego widocznego sąsiada $B$ poruszającego się z prędkością $\vec{v}_B$ maska $M_{\text{kol}}$ oblicza minimalną jednoczesną odległość między kandydackim wektorem prędkości $\vec{V} = (\Delta X/\Delta t, \Delta Y/\Delta t)$ a ruchem sąsiada zarówno w bieżącym kroku $[0, \Delta t]$, jak i w horyzoncie predykcji $[0, T_{\text{lookahead}}]$ ($2.4\text{ s}$). Wszystkie kierunki prowadzące do naruszenia strefy osobistej `body_radius` widocznego narciarza otrzymują $M_{\text{kol}} = 0$, a strefa komfortu i elipsa kierunkowa zawczasu odchylają łuk wyprzedzającego na wolny pas.
2. **Dostosowanie prędkości za wolniejszym narciarzem**: gdy w korytarzu przed narciarzem (w zasięgu `traffic_brake_distance` oraz $R_{\text{eff}}$) jedzie wolniejsza osoba, prędkość docelowa jest płynnie redukowana odpowiednio do dostępnego dystansu hamowania.
3. **Skąd biorą się kolizje w trudnych warunkach?** W przejrzystym powietrzu i na dobrym śniegu kolizje praktycznie nie występują. Pojawiają się w sposób naturalny wtedy, gdy:
   - **gęsta mgła** ukrywa wolniejszego narciarza, leżącą osobę lub przeszkodę aż do momentu, gdy przy brawurowej prędkości (`fog_risk_factor > 1`) brakuje już drogi na wyhamowanie i zmianę pasa;
   - **silne oblodzenie** obniża przyczepność krawędzi $\text{grip}(I) = 1 - \text{loss}\cdot I$, osłabia hamowanie, zmniejsza wykładnik sterowności $\beta_{\text{kol}}$ i zwiększa bezwładność ześlizgu;
   - **ciasne wąskie gardło** przy dużym zagęszczeniu odbiera fizyczną przestrzeń na bezkolizyjny unik.

### 5.6. Fizyczny model prędkości, tarcia, krawędziowania i uślizgu na lodzie

W każdym kroku $\Delta t$ prędkość aktualizowana jest równaniem:
$$v_{t+\Delta t} = v_t + \left(g\sin\alpha\,\frac{\Delta y}{\Delta s} - \big(\mu_s(1-I) + \mu_i I + \mu_m B\big)g\cos\alpha - c_{\text{air}}v_t^2 - k_h\,\text{grip}(I)\,\frac{|\Delta x|}{\max(0.25, \Delta y)}\right)\Delta t$$
uzupełnionym o:
- aktywne wytracanie nadwyżki prędkości powyżej $v_{\text{doc}}$ proporcjonalne do $\text{grip}(I)$ (na lodzie hamowanie staje się mało skuteczne),
- losowy uślizg krawędzi na lodzie ($I > I_{\text{slip}}$) dający niezamierzony przyrost prędkości,
- drobne losowe przyhamowania asekuracyjne $p_{zw}$.

### 5.7. Dynamiczna degradacja stoku (lód w śladzie i spychanie śniegu pod narty)

Przejazd odcinkiem $P_0 \to P_1$ o intensywności krawędziowania $q = (v / v_{\text{ref}})(w_{\text{base}} + w_{\text{edge}}|\Delta x|/\Delta y)$ (z kompensacją kroku $\Delta s / (\Delta s + \frac{4}{3}r_{\text{scrape}})$ zapewniającą niezmienniczość zużycia względem $\Delta t$) działa **kumulatywnie i progowo** – pojedynczy przejazd pozostawia jedynie minimalny ślad na śniegu ($B = 0, I = 0$), a wyraźna degradacja wyłania się dopiero w miejscach wielokrotnie eksploatowanych przez kolejnych narciarzy:
1. **Ściera pokrywę śnieżną $S$** w pasie o promieniu `scrape_radius`; dopiero gdy wskutek wielu przejazdów tym samym korytarzem $S$ spadnie poniżej progu $S^* =$ `ice_threshold` ($0.78$), w miejscu przejazdu zaczyna wyślizgiwać się **lód** ($I \in [0, 1]$).
2. **Spycha ułamek `push_fraction` zdartego śniegu pod nartę** wzdłuż jednostkowej normalnej skierowanej zawsze w dół stoku $\hat{n}_{\text{dół}} = (-\text{sgn}(\Delta x)\frac{\Delta y}{\Delta s},\, \frac{|\Delta x|}{\Delta s})$ oraz przesunięcia grawitacyjnego `push_down`. Dopiero gdy skumulowany odsyp przekroczy próg $S_m =$ `mogul_threshold` ($1.09$), tworzą się wyczuwalne **muldy** ($B = \text{clip}((S - S_m)/(S_{\text{pełna}} - S_m), 0, 1)$).

### 5.8. Ciągła detekcja kolizji, bliskich minięć oraz upadków

W każdym kroku wyznaczana jest dokładna minimalna odległość $d_{\min}$ w czasie ciągłym $\tau \in [0, 1]$ pomiędzy odcinkami ruchu wszystkich par narciarzy:
- $d_{\min} \le$ `contact_distance` ($0.80\text{ m}$) – rejestrowana jest **kolizja fizyczna** (zliczana jednokrotnie na zdarzenie kontaktu); przy przekroczeniu progów prędkości oraz prędkości względnej może ona zakończyć się **upadkiem** z prawdopodobieństwem rosnącym we mgle i na lodzie.
- `contact_distance` $< d_{\min} \le$ `near_miss_distance` ($1.85\text{ m}$) – zdarzenie rejestrowane jest osobno jako **bliskie minięcie** bez zderzenia.
- Przecięcie odcinka ruchu z kołem przeszkody stałej skutkuje uderzeniem w przeszkodę, bezpiecznym odsunięciem poszkodowanego na bok przeszkody i postojem przez czas rekonwalescencji.

---

## 6. Kompletny katalog parametrów modelu (zakresy, jednostki i opis działania)

Wszystkie parametry znajdują się w pliku [`src/skiing_simulation/config.py`](src/skiing_simulation/config.py) i podlegają pełnej walidacji zakresów.

#### Geometria stoku (`slope`)

| Parametr | Nazwa | Domyślnie | Zakres | Jednostka | Opis działania |
|---|---|---|---|---|---|
| `name` | Nazwa stoku | Szeroki czysty stok (domyślny) | tekst | — | Opisowa nazwa konfiguracji stoku wyświetlana w interfejsie oraz w raporcie końcowym. |
| `length` | Długość stoku | 350 | 80 – 2000 | m | Długość trasy wzdłuż linii spadku (liczba wierszy siatki 1 m × 1 m). Linia mety leży na końcu stoku. |
| `width` | Szerokość obszaru siatki | 60 | 16 – 200 | m | Całkowita szerokość siatki symulacji w metrach. Szerokość samej trasy zjazdowej określa profil krawędzi. |
| `buffer_r` | Szerokość strefy buforowej | 3 | 1 – 12 | m | Szerokość pasa ostrzegawczego przy krawędziach trasy i przeszkodach, w którym dostępność $p_c = d/r$ maleje do zera. |
| `base_altitude` | Wysokość startu | 1950 | 0 – 5000 | m n.p.m. | Wysokość bezwzględna górnej krawędzi stoku służąca do wyznaczenia profilu wysokościowego $h(y)$. |
| `start_zone_depth` | Głębokość strefy startowej | 10 | 3 – 60 | m | Zakres początkowych metrów stoku, w którym pojawiają się nowo wypuszczani narciarze. |
| `border_smooth` | Gładka interpolacja krawędzi | True | True / False | — | Gdy włączone, granice trasy między punktami kontrolnymi są gładko interpolowane metodą PCHIP; w przeciwnym razie liniowo. |
| `edge_noise_amp` | Nieregularność krawędzi | 0 | 0 – 6 | m | Amplituda naturalnego pofalowania bocznych granic trasy (0 oznacza idealnie gładką granicę). |
| `edge_noise_wavelength` | Długość fali nieregularności | 35 | 5 – 300 | m | Okres przestrzenny pofalowania krawędzi trasy – mniejsza wartość daje bardziej poszarpany brzeg. |
| `border_points` | Profil szerokości trasy | `[[0, 48, 0], [0.5, 48, 0], [1, 48, 0]]` | lista punktów | m | Punkty kontrolne granic trasy: pozycja wzdłuż stoku (0–1), szerokość korytarza [m] oraz przesunięcie środka [m]. |
| `left_border_points` | Punkty lewej krawędzi | `[]` | lista `[poz, x_lewa]` | m | Opcjonalne niezależne punkty lewej granicy trasy (do niesymetrycznego modelowania krawędzi). |
| `right_border_points` | Punkty prawej krawędzi | `[]` | lista `[poz, x_prawa]` | m | Opcjonalne niezależne punkty prawej granicy trasy (do niesymetrycznego modelowania krawędzi). |
| `inclination_points` | Profil nachylenia stoku | `[[0, 19.5], [0.5, 18], [1, 15]]` | $0^\circ\text{–}60^\circ$ | ° | Punkty kontrolne kąta nachylenia stoku w stopniach. |
| `obstacles` | Przeszkody stałe | `[]` (brak) | lista obiektów | m | Okrągłe przeszkody stałe na stoku: `{x, y, r, label}`. |
| `ice_patches` | Startowe plamy lodu | `[]` (brak) | lista obiektów | m | Eliptyczne strefy oblodzenia przed pierwszym zjazdem: `{x, y, rx, ry, intensity}`. |
| `mogul_fields` | Startowe pola muld | `[]` (brak) | lista obiektów | m | Eliptyczne pola muld istniejące na starcie: `{x, y, rx, ry, intensity}`. |

#### Populacja i fale narciarzy (`population`)

| Parametr | Nazwa | Domyślnie | Zakres | Jednostka | Opis działania |
|---|---|---|---|---|---|
| `skiers_per_wave` | Liczba narciarzy w fali | 6 | 1 – 500 | osób | Liczba narciarzy ($X$) wypuszczanych na stok w ramach jednej fali. |
| `wave_duration` | Czas wypuszczania fali | 20 | 0 – 1800 | s | Okres czasu symulacji, w którym kolejno startuje $X$ narciarzy z danej fali (0 = start jednoczesny). |
| `release_mode` | Tryb wypuszczania narciarzy | uniform | uniform / random / batches | — | `uniform` – równe odstępy w oknie fali; `random` – losowe chwile startu; `batches` – grupy o stałej liczebności. |
| `batch_size` | Liczebność partii | 3 | 1 – 100 | osób | Liczba narciarzy wypuszczanych naraz w trybie `batches`. |
| `batch_interval` | Odstęp między partiami | 8 | 1 – 600 | s | Odstęp czasu między kolejnymi grupami w trybie `batches`. |
| `auto_waves` | Automatyczne kolejne fale | True | True / False | — | Gdy aktywne (i wyłączono pauzę po fali w GUI), po zjeździe jednej fali automatycznie rusza następna. |
| `wave_trigger` | Warunek startu kolejnej fali | after_clear | after_clear / interval | — | `after_clear` – po opustoszeniu stoku; `interval` – w stałym cyklu czasowym. |
| `wave_gap` | Przerwa między falami | 4 | 0 – 600 | s | Czas przerwy od opustoszenia stoku do wypuszczenia następnej fali. |
| `max_waves` | Limit liczby fal | 0 | 0 – 10000 | — | Maksymalna liczba fal w przebiegu (0 = bez limitu w trybie interaktywnym). |
| `start_speed` | Prędkość początkowa | 4.5 | 1 – 15 | m/s | Prędkość nadawana narciarzowi w momencie odepchnięcia w strefie startowej. |
| `start_clearance` | Bezpieczny odstęp na starcie | 4.5 | 1 – 15 | m | Minimalna odległość od innych narciarzy wymagana przy wejściu na stok. |
| `share_beginner` | Udział początkujących | 0.25 | 0 – 1 | — | Względny udział narciarzy początkujących w populacji. |
| `share_intermediate` | Udział średniozaawansowanych | 0.5 | 0 – 1 | — | Względny udział narciarzy średniozaawansowanych w populacji. |
| `share_expert` | Udział ekspertów | 0.25 | 0 – 1 | — | Względny udział ekspertów w populacji. |
| `styles_beginner` | Style jazdy – początkujący | plow=0.7, snowboard=0.3 | wagi $\ge 0$ | — | Rozkład wag stylów jazdy wśród początkujących. |
| `styles_intermediate` | Style jazdy – średniozaawansowani | standard=0.45, short_turns=0.25, carving=0.15, snowboard=0.15 | wagi $\ge 0$ | — | Rozkład wag stylów jazdy wśród średniozaawansowanych. |
| `styles_expert` | Style jazdy – eksperci | carving=0.5, short_turns=0.35, snowboard=0.15 | wagi $\ge 0$ | — | Rozkład wag stylów jazdy wśród ekspertów. |

#### Profile umiejętności (`skills.<poziom>`)

| Parametr | Nazwa | Początkujący | Średniozaawansowany | Ekspert | Zakres | Jednostka | Opis działania |
|---|---|---:|---:|---:|---|---|---|
| `v_max` | Prędkość komfortowa $v_{\max}$ | 7.2 | 11.5 | 16 | 2.5 – 32 | m/s | Docelowa prędkość zjazdu na równym, czystym stoku. |
| `sigma_base` | Rozrzut prowadzenia nart $\sigma$ | 0.3 | 0.2 | 0.14 | 0.05 – 2.5 | m | Odchylenie losowe od idealnego łuku skrętu. |
| `heading_inertia` | Płynność łuku (bezwładność) | 0.65 | 0.7 | 0.74 | 0 – 0.92 | — | Waga zachowania dotychczasowego kierunku między krokami (gładkość krzywej). |
| `ice_aversion` | Unikanie lodu | 0.9 | 0.65 | 0.35 | 0 – 1 | — | Stopień unikania oblodzonych fragmentów trasy. |
| `mogul_aversion` | Unikanie muld | 0.85 | 0.55 | 0.25 | 0 – 1 | — | Stopień unikania zmuldzonych fragmentów trasy. |
| `fog_risk_factor` | Skłonność do ryzyka we mgle | 0.75 | 0.95 | 1.35 | 0.3 – 2 | — | Mnożnik prędkości bezpiecznej we mgle ($<1$ ostrożny, $>1$ brawurowy). |
| `skill_factor` | Współczynnik sterowności | 0.85 | 1.15 | 1.45 | 0.2 – 3 | — | Skaluje skuteczność omijania kolizji i złej nawierzchni. |
| `speed_control` | Skuteczność kontroli prędkości | 0.78 | 0.68 | 0.58 | 0.1 – 1 | — | Część nadwyżki prędkości wytracana w ciągu 1 s na przyczepnym śniegu. |
| `brake_max` | Maksymalne opóźnienie hamowania | 4.5 | 5.8 | 7 | 1 – 12 | m/s² | Maksymalna siła hamowania awaryjnego i hamowania w ruchu. |

#### Profile stylów jazdy (`styles.<styl>`)

| Parametr | Nazwa | Pług | Standard | Śmig | Carving | Snowboard | Opis działania |
|---|---|---:|---:|---:|---:|---:|---|
| `k_h` | Hamowanie skrętem $k_h$ | 1.25 | 0.8 | 0.95 | 0.45 | 0.75 | Wytracanie prędkości [m/s²] proporcjonalne do $|\Delta x|/\Delta y$. |
| `max_turn_angle_deg` | Maks. kąt wychylenia łuku | 17° | 26° | 22° | 34° | 28° | Szczytowy kąt odchylenia nart od linii spadku (szerokość łuku). |
| `turn_period_s` | Średni czas jednego łuku | 3.0 s | 3.1 s | 1.8 s | 4.0 s | 3.5 s | Typowy czas pojedynczego skrętu od zmiany do zmiany krawędzi. |
| `v_max_cap` | Górny limit prędkości stylu | 6.8 | 0 | 0 | 0 | 0 | Ograniczenie prędkości docelowej z góry [m/s] (gdy $> 0$). |
| `v_max_floor` | Dolny limit prędkości stylu | 0 | 0 | 0 | 13.5 | 0 | Dolny pułap prędkości docelowej [m/s] (gdy $> 0$). |
| `sigma_add` | Dodatkowy rozrzut toru | 0 | 0 | 0 | 0 | 0.04 | Dodatkowe odchylenie losowe stylu [m]. |
| `asymmetry` | Asymetria skrętu | 0 | 0 | 0 | 0 | 0.08 | Różnica głębokości łuku frontside / backside snowboardu. |
| `turn_length_probs` | Rozkład długości łuku | [0.3, 0.45, 0.2, 0.05, 0] | (wg prędkości) | [0.25, 0.55, 0.15, 0.05, 0] | [0, 0.1, 0.3, 0.4, 0.2] | [0.05, 0.2, 0.4, 0.25, 0.1] | Wagi 5 mnożników czasu trwania łuku $[0.5, 0.8, 1.0, 1.22, 1.45]$. |

#### Fizyka ruchu (`physics`)

| Parametr | Nazwa | Domyślnie | Zakres | Jednostka | Opis działania |
|---|---|---|---|---|---|
| `g` | Przyspieszenie ziemskie $g$ | 9.81 | 1 – 20 | m/s² | Stała grawitacji napędzająca ruch wzdłuż spadku stoku. |
| `mu_snow` | Tarcie o ubity śnieg $\mu_s$ | 0.06 | 0 – 0.5 | — | Współczynnik tarcia ślizgowego na równym śniegu. |
| `mu_ice` | Tarcie o lód $\mu_i$ | 0.02 | 0 – 0.5 | — | Współczynnik tarcia na lodzie (mniejszy opór ślizgu, utrata krawędzi). |
| `mu_moguls` | Opór muld $\mu_m$ | 0.22 | 0 – 1 | — | Dodatkowy opór proporcjonalny do chropowatości odsypów i muld $B$. |
| `air_drag` | Opór aerodynamiczny $c$ | 0.008 | 0 – 0.05 | 1/m | Współczynnik oporu powietrza $a_{\text{air}} = c\cdot v^2$. |
| `ice_grip_loss` | Utrata przyczepności na lodzie | 0.82 | 0 – 1 | — | $\text{Przyczepność} = 1 - \text{strata}\cdot I$. |
| `ice_slip_threshold` | Próg oblodzenia dla uślizgu | 0.35 | 0 – 1 | — | Oblodzenie $I$, powyżej którego możliwy jest nagły uślizg krawędzi. |
| `ice_slip_prob` | Częstość uślizgów na lodzie | 0.3 | 0 – 1 | — | Prawdopodobieństwo uślizgu na sekundę jazdy po lodzie. |
| `ice_slip_boost` | Przyrost prędkości przy uślizgu | 1.5 | 0 – 8 | m/s | Niezamierzone przyspieszenie ześlizgowe przy utracie krawędzi. |
| `p_zw` / `p_zw_drop` | Przyhamowanie asekuracyjne | 0.1 / 0.5 | — | Częstość [1/s] i wielkość [m/s] drobnego przyhamowania losowego. |
| `v_min` / `v_hard_max` | Zakres prędkości w ruchu | 1.2 / 32 | — | Minimalna i maksymalna prędkość jadącego narciarza [m/s]. |
| `restart_speed` | Prędkość startu po upadku | 2.2 | 0.5 – 10 | m/s | Prędkość początkowa po podniesieniu się ze stoku. |
| `caution_angles_deg` / `factors` | Redukcja prędkości na stromiźnie | `[24, 28, 32]` / `[0.92, 0.84, 0.74]` | — | Progi kąta nachylenia [°] i mnożniki prędkości docelowej. |
| `mogul_cap_threshold`, `base`, `span` | Limit prędkości w muldach | 0.22, 4, 4 | — | Próg $B$ oraz parametry pułapu $v \le \text{base} + \text{span}(1-B)$ [m/s]. |

#### Mgła i widoczność (`fog`)

| Parametr | Nazwa | Domyślnie | Zakres | Jednostka | Opis działania |
|---|---|---|---|---|---|
| `density` | Gęstość mgły $F$ | 0 | 0 – 1 | — | Natężenie mgły od 0 (brak) do 1 (gęsta mgła). |
| `mode` | Rozkład mgły na stoku | global | global / top / zone / bottom | — | Obszar występowania mgły wzdłuż stoku. |
| `zone_start` / `zone_end` | Granice pasa mgły | 0.28 / 0.65 | 0 – 1 | — | Względny początek i koniec strefy mgły. |
| `transition` | Strefa przejściowa | 0.08 | 0 – 0.5 | — | Szerokość łagodnego narastania/zanikania mgły. |
| `r_min` / `r_clear` | Widoczność min. / przejrzysta | 4.5 / 180 | — | Zasięg wzroku [m] przy $F=1$ oraz przy $F\to 0$. |
| `exponent` | Wykładnik spadku widoczności | 2.4 | 0.5 – 5 | — | Wykładnik $k$ we wzorze na zasięg widzenia $R_{\text{vis}}$. |
| `reaction_time` | Czas reakcji we mgle | 0.9 | 0.1 – 3 | s | Czas reakcji narciarza ograniczający efektywny horyzont omijania i prędkość bezpieczną. |
| `sigma_gain` / `p_zw_gain` | Wpływ mgły na rozrzut i zwolnienia | 0.35 / 0.18 | — | Wzrost niepewności toru [m] oraz częstości przyhamowań we mgle. |
| `contrast_loss` | Utrata kontrastu śniegu | 0.9 | 0 – 1 | — | Osłabienie dostrzegania plam lodu i muld we mgle. |
| `long_turn_threshold` / `limit` | Skracanie łuków we mgle | 0.5 / 5 | — | Próg gęstości mgły i limit wariantu długości łuku dla nie-ekspertów. |

#### Degradacja nawierzchni (`degradation`)

| Parametr | Nazwa | Domyślnie | Zakres | Jednostka | Opis działania |
|---|---|---|---|---|---|
| `enabled` | Degradacja włączona | True | True / False | — | Włącza ścieranie i spychanie śniegu przez narciarzy. |
| `update_mode` | Tryb aktualizacji stoku | continuous | continuous / after_wave | — | Aktualizacja na bieżąco w każdym kroku lub po zjeździe całej fali. |
| `scrape_rate` | Intensywność ścierania $k_s$ | 0.145 | 0 – 2.5 | — | Ilość śniegu zdzierana na pojedynczy przejazd (skalibrowana pod wielokrotną eksploatację). |
| `scrape_radius` | Promień pasa ścierania | 1.8 | 0.5 – 5 | m | Szerokość śladu ścierania wokół toru nart. |
| `speed_ref` | Prędkość odniesienia | 12 | 2 – 40 | m/s | Prędkość referencyjna w równaniu nacisku nart na śnieg. |
| `base_wear` / `edge_wear` | Zużycie bazowe / krawędziowaniem | 0.25 / 0.65 | 0 – 2.5 | — | Składnik ślizgowy oraz składnik proporcjonalny do $|\Delta x|/\Delta y$. |
| `push_fraction` | Udział spychanego śniegu | 0.78 | 0 – 1 | — | Część zdartego śniegu spychana pod krawędź narty. |
| `push_offset` / `push_down` | Wektor spychania śniegu | 2.1 / 0.8 | 0 – 8 | m | Przesunięcie prostopadłe w dół pod nartę oraz opad wzdłuż stoku. |
| `push_radius` | Szerokość odsypu (muldy) | 1.9 | 0.5 – 5 | m | Promień strefy odkładania zepchniętego śniegu. |
| `ice_threshold` / `ice_rate` | Próg $S^*$ i tempo narastania lodu | 0.78 / 1.05 | — | Poziom wytarcia śniegu odsłaniający lód oraz szybkość polerowania lodu. |
| `ice_cover_by_snow` | Zasypywanie lodu śniegiem | 1.6 | 0 – 20 | — | Redukcja oblodzenia po przykryciu świeżym odsypem śnieżnym. |
| `mogul_threshold` | Próg formowania muld $S_m$ | 1.09 | 1.01 – 1.8 | — | Poziom nagromadzenia śniegu powyżej $1.0$, od którego zaczynają tworzyć się muldy. |
| `pile_full` / `snow_max` | Pełna mulda / maks. pokrywa | 1.42 / 2.4 | — | Poziom $S$ dający $B=1.0$ oraz maksymalna grubość pokrywy śnieżnej. |

#### Unikanie i detekcja kolizji (`collision`)

| Parametr | Nazwa | Domyślnie | Zakres | Jednostka | Opis działania |
|---|---|---|---|---|---|
| `contact_distance` | Promień fizycznej kolizji | 0.8 | 0.3 – 3 | m | Odległość oznaczająca bezpośrednie zderzenie (kontakt) dwóch narciarzy. |
| `near_miss_distance` | Promień bliskiego minięcia | 1.85 | 0.8 – 5 | m | Odległość rejestrowana jako bliskie minięcie bez kontaktu. |
| `crash_distance` | Dystans groźnego zderzenia | 0.75 | 0.2 – 3 | m | Maksymalny dystans zderzenia mogącego spowodować upadek. |
| `crash_min_speed` / `rel_speed` | Progi prędkości dla upadku | 7 / 3.8 | 0 – 30 | m/s | Minimalna prędkość oraz prędkość względna wymagana do upadku. |
| `p_crash_base` / `fog_gain` | Prawdopodobieństwo upadku | 0.15 / 0.55 | 0 – 1 | — | Bazowa szansa upadku oraz jej wzrost we mgle. |
| `recovery_min` / `recovery_max` | Czas postoju po zderzeniu | 6 / 11 | 1 – 120 | s | Zakres czasu zbierania się ze stoku po upadku. |
| `obstacle_recovery_min` / `max` | Czas po uderzeniu w przeszkodę | 8 / 14 | 1 – 300 | s | Zakres postoju po uderzeniu w przeszkodę stałą. |
| `body_radius` / `prediction_radius` | Strefa osobista / predykcji | 2.1 / 2.4 | 0.5 – 7 | m | Promienie ochrony wokół bieżącej i przewidywanej pozycji sąsiada. |
| `lookahead_time` | Horyzont antycypacji ruchu | 2.4 | 0.5 – 6 | s | Czas wyprzedzenia, w którym narciarz przewiduje przecięcie torów. |
| `traffic_brake_distance` | Zasięg przyhamowania w ruchu | 14 | 2 – 40 | m | Odległość dostosowania prędkości za wolniejszym narciarzem z przodu. |
| `ellipse_long_min` / `gain` | Długość elipsy komfortu | 5 / 1.5 | — | Parametry podłużnej półosi strefy łagodnego omijania. |
| `ellipse_lat_min` / `gain` | Szerokość elipsy komfortu | 3.2 / 0.45 | — | Parametry poprzecznej półosi strefy łagodnego omijania. |
| `fallen_radius` / `fallen_fade` | Omijanie leżącego narciarza | 2.5 / 7 | 0.8 – 20 | m | Promień zakazu oraz zasięg wczesnego omijania osoby po upadku. |

#### Proces decyzyjny (`behavior`) oraz parametry numeryczne (`simulation`)

| Parametr | Nazwa | Domyślnie | Zakres | Jednostka | Opis działania |
|---|---|---|---|---|---|
| `corridor_pull_deg` | Trzymanie korytarza jazdy | 14 | 0 – 35 | ° | Siła łagodnego powrotu do osi własnego pasa zjazdu. |
| `gamma_max` / `gamma_y` | Skośność poprzeczna i podłużna | 3 / 1.5 | 0 – 15 | — | Odpychanie rozkładu od krawędzi trasy oraz preferencja ruchu w dół. |
| `p_turn_opposite`, `same`, `down` | Prawdopodobieństwa zmiany łuku | 0.92, 0.03, 0.05 | 0 – 1 | — | Regularność rytmu slalomowego prawo–lewo. |
| `ice_pull`, `threshold`, `mu_y`, `sigma` | Parametry ześlizgu na lodzie | 0.55, 0.3, 0.35, 0.35 | — | Prostowanie łuku i wzrost niestabilności na oblodzonym podłożu. |
| `mogul_short_threshold` / `max_turn` | Skracanie skrętów w muldach | 0.35 / 3 | — | Próg zmuldzenia $B$ oraz limit wariantu długości łuku. |
| `beta_coll_a`, `b`, `min`, `max` | Wykładnik unikania kolizji $\beta_{\text{kol}}$ | 1.65, 0.45, 0.45, 2.4 | 0.05 – 5 | — | Współczynniki sterowności omijania innych narciarzy. |
| `beta_env_a`, `b`, `min`, `max` | Wykładnik maski terenu $\beta_{\text{ter}}$ | 1.3, 0.45, 0.35, 1.9 | 0.05 – 5 | — | Współczynniki reakcji na granice, lód i muldy. |
| `dt` | Krok czasowy fizyki $\Delta t$ | 0.25 | 0.1 – 1 | s | Krok całkowania ruchu zapewniający gładkość krzywych zjazdu. |
| `seed` | Ziarno generatora losowego | 42 | $-1$ – $2^{31}-1$ | — | Powtarzalność symulacji ($-1$ = ziarno losowe). |
| `max_steps` / `snapshot_stride` | Limit kroków / okres migawek | 0 / 4 | — | Maksymalna liczba kroków oraz okres zapisu klatek nawierzchni do GIF. |

---

## 7. Raport końcowy i generowane statystyki

Po kliknięciu **`📊 Raport`** w aplikacji GUI (lub po zakończeniu przebiegu `--batch`) generowany jest szczegółowy raport zawierający:
- geometrię trasy, spadek wysokości $\Delta H$, czas symulacji, przepustowość [osób/min] oraz liczbę ukończonych fal i zjazdów,
- statystyki prędkości modelowej i prędkości względem podłoża (średnia, mediana, odchylenie standardowe, min, max, percentyle **P10, P25, P75, P90, P95**), czas zjazdu, długość drogi po łukach oraz wskaźnik krętości trasy,
- statystyki bezpieczeństwa: czy wystąpiły kolizje, liczbę kolizji oraz wskaźnik na 1000 narciarzy, liczbę bliskich minięć bez zderzenia, upadki, uderzenia w przeszkody, prędkości względne i najbardziej kolizyjny sektor stoku,
- bilans degradacji stoku: zmianę pokrywy śnieżnej $S$, powierzchnię oblodzoną ($I > 0.25$) i zmuldzoną ($B > 0.15$) w % oraz $\text{m}^2$, masę zdartego i zepchniętego pod narty śniegu, najbardziej obciążone sektory 25-metrowe oraz uślizgi krawędzi,
- porównanie wyników w podziale na **poziomy umiejętności**, **style jazdy** oraz **kolejne fale narciarzy** zjeżdżające po coraz bardziej zdegradowanym stoku.

---

## 8. Testy automatyczne

```bash
uv run python -m unittest discover -s tests -v
```
