// Display values are computed from data/gpu-benchmark.json. See hardware/README.md for reproduction.
window.orbitGpu = {
  en: {
    chart: {"title": "Steady-state median runtime (2036 window)", "rows": [{"label": "Max step 1.5 d", "cpuSeconds": 10.443008199916221, "gpuSeconds": 1.8694051000056788}, {"label": "Max step 0.75 d", "cpuSeconds": 22.833009999943897, "gpuSeconds": 3.5652581499889493}]},
    title: "Paired CPU and GPU propagation of an identical virtual-asteroid ensemble",
    summary: "Direct OpenMP versus CUDA comparison across 1,536 virtual asteroids drawn from a historical 2009 Apophis orbit solution, executed with identical force models, prescribed time grids, impact criteria, and IEEE 754 FP64 arithmetic.",
    groups: [
      {
        title: "Parallel execution model",
        detail: "Explicit 12-stage DOP853 steps advance along a prescribed time mesh using a pretabulated ephemeris table at internal stage epochs. OpenMP distributes trajectories across CPU threads, whereas each CUDA thread integrates one trajectory in 32-step segments. Both implementations use Kahan compensated summation and disable fused multiply–add (FMA) contraction for cross-device reproducibility under a 10-body Newtonian plus solar 1PN force model. Adaptive CPU integrations elsewhere on this site are independent experiments.",
        rows: [
          { label: "Workstation", value: "Intel Core i7-10750H, 6 OpenMP threads · NVIDIA GeForce RTX 2060, CUDA Toolkit 12.8" },
          { label: "Prescribed step grids", value: "Up to 1.5 d or 0.75 d far from encounters; refined to ≤ 0.003 d or ≤ 0.0015 d within ±1 d of encounter centers." }
        ]
      },
      {
        title: "Wall-clock timing",
        detail: "Five full runs were timed per device, step grid, and encounter window. Each GPU timing includes device memory allocation, host–device state transfers in both directions, and synchronization. Steady-state medians are taken over the four runs following the initial warm-up call (which includes CUDA context initialization); planetary table construction and upload are timed separately.",
        rows: [
          { label: "2036 target, 1.5-day grid", value: "CPU 10.44 s · GPU 1.87 s · 5.59× speedup" },
          { label: "2036 target, 0.75-day grid", value: "CPU 22.83 s · GPU 3.57 s · 6.40× speedup" },
          { label: "Initial call and table upload", value: "CPU 10.56 s · GPU 1.76 s · first grid upload 0.239 s · preparation of both windows 0.582 s" }
        ]
      },
      {
        title: "Cross-device numerical agreement",
        detail: "The impact indicator Iᵢ equals 1 if the March 2036 minimum geocentric distance is below R⊕ = 6,378.1363 km and no prior encounter entered that sphere. With importance weights wᵢ = p(zᵢ)/q(zᵢ), the probability estimate is p̂ = (1/N) ∑ wᵢIᵢ with standard error s(wI)/√N. Using a common ensemble enables trajectory-by-trajectory comparison across devices while separating Monte Carlo variance, step-size discretization error, and dynamical model uncertainty.",
        rows: [
          { label: "CPU ↔ GPU, 1.5-day grid", value: "0 / 1,536 classification differences between CPU and GPU; max distance difference 0.00000 km; 0 differences vs. archive; p̂ = (1.162 ± 0.058) × 10⁻⁵." },
          { label: "CPU ↔ GPU, 0.75-day grid", value: "0 / 1,536 classification differences between CPU and GPU; max distance difference 0.00000 km; 0 differences vs. archive; p̂ = (1.162 ± 0.058) × 10⁻⁵." },
          { label: "Step-halving check on GPU", value: "1 / 1,536 boundary trajectories changed class under step halving (raw hit count: 598 → 597)." },
          { label: "Scope", value: "Historical numerical benchmark; speedup ratios apply to this workstation, implementation, and ensemble size." }
        ]
      }
    ]
  },
  ru: {
    chart: {"title": "Медианное время счёта в установившемся режиме (окно 2036 года)", "rows": [{"label": "Шаг до 1,5 суток", "cpuSeconds": 10.443008199916221, "gpuSeconds": 1.8694051000056788}, {"label": "Шаг до 0,75 суток", "cpuSeconds": 22.833009999943897, "gpuSeconds": 3.5652581499889493}]},
    title: "Сопряжённый расчёт одного и того же ансамбля модельных орбит на CPU и GPU",
    summary: "Прямое сопоставление реализаций на OpenMP и CUDA для 1 536 модельных траекторий Апофиса (по историческому орбитальному решению 2009 года) при тождественной модели возмущающих сил, сетке времени, критерии соударения и настройках арифметики двойной точности FP64.",
    groups: [
      {
        title: "Схема распараллеливания",
        detail: "Явный 12-стадийный шаг DOP853 выполняется на заранее построенной сетке времени с общей для всего ансамбля таблицей координат возмущающих планет на внутренних стадиях шага. В версии OpenMP независимые модельные орбиты распределяются по потокам CPU; в версии CUDA каждый поток GPU интегрирует одну орбиту пакетами по 32 шага. В обеих реализациях применено компенсированное суммирование Кэхэна и отключено слияние умножения со сложением (FMA) для побитовой согласованности операций. Модель сил включает десять гравитирующих тел и солнечную постньютоновскую поправку 1PN.",
        rows: [
          { label: "Вычислительная система", value: "Intel Core i7-10750H, 6 потоков OpenMP · NVIDIA GeForce RTX 2060, CUDA Toolkit 12.8" },
          { label: "Заданные сетки шагов", value: "Вдали от сближений — шаг до 1,5 или 0,75 суток; в окрестности ±1 суток вокруг центра сближения — до 0,003 или 0,0015 суток." }
        ]
      },
      {
        title: "Затраты машинного времени",
        detail: "Для каждого устройства, сетки шагов и временного окна выполнено по пять полных расчётов. Время GPU включает выделение видеопамяти, копирование начальных состояний и результатов в обе стороны и барьерную синхронизацию. Медианное время вычислено по четырём расчётам после первого инициализационного запуска (включающего создание контекста CUDA); подготовка общей планетной таблицы учитывается отдельно.",
        rows: [
          { label: "Окно 2036 года, сетка до 1,5 суток", value: "CPU 10,44 с · GPU 1,87 с · ускорение 5,59×" },
          { label: "Окно 2036 года, сетка до 0,75 суток", value: "CPU 22,83 с · GPU 3,57 с · ускорение 6,40×" },
          { label: "Первый вызов и подготовка таблиц", value: "CPU 10,56 с · GPU 1,76 с · первая передача сетки 0,239 с · табулирование планет для обоих окон 0,582 с" }
        ]
      },
      {
        title: "Численное согласие CPU и GPU",
        detail: "Индикатор соударения I равен единице, если минимальное геоцентрическое расстояние в окне 2036 года меньше 6 378,1363 км и на более ранних витках модельная траектория не входила в сферу Земли. По архивным весам метода существенной выборки wᵢ = p(zᵢ)/q(zᵢ) вычисляются оценка вероятности p̂ = (1/N) ∑ wᵢIᵢ и её среднеквадратическая статистическая погрешность s(wI)/√N. Использование единого ансамбля позволяет сверить исходы индивидуально по каждой модельной орбите, отделив аппаратные различия от шаговой погрешности и от влияния модели возмущающих сил.",
        rows: [
          { label: "CPU ↔ GPU, сетка до 1,5 суток", value: "Расхождений классов между CPU и GPU: 0 из 1 536. Макс. разность расстояний: 0,00000 км. Расхождений с архивом: 0. p̂ = (1,162 ± 0,058) × 10⁻⁵." },
          { label: "CPU ↔ GPU, сетка до 0,75 суток", value: "Расхождений классов между CPU и GPU: 0 из 1 536. Макс. разность расстояний: 0,00000 км. Расхождений с архивом: 0. p̂ = (1,162 ± 0,058) × 10⁻⁵." },
          { label: "Дробление шага сетки вдвое на GPU", value: "При уменьшении максимального шага вдвое класс сменился лишь у 1 пограничной траектории из 1 536 (число соударений: 598 → 597)." },
          { label: "Границы применимости", value: "Контрольное воспроизведение архивного численного эксперимента; коэффициенты ускорения относятся к указанной конфигурации и размеру пакета." }
        ]
      }
    ]
  },
  de: {
    chart: {"title": "Mediane nach dem Aufwärmen für das Fenster 2036", "rows": [{"label": "Bis 1,5 Tage", "cpuSeconds": 10.443008199916221, "gpuSeconds": 1.8694051000056788}, {"label": "Bis 0,75 Tage", "cpuSeconds": 22.833009999943897, "gpuSeconds": 3.5652581499889493}]},
    title: "Dieselben Bahnklone auf CPU und GPU",
    summary: "Gemessener OpenMP/CUDA-Vergleich für 1.536 identische Apophis-Klone aus der historischen Bahnlösung von 2009. Kraftmodell, Zeitgitter, Ereignisregel und FP64-Einstellungen waren auf beiden Geräten gleich.",
    groups: [
      {
        title: "Parallele Ausführung",
        detail: "Die DOP853-Schritte folgen einem vorgegebenen Gitter mit gemeinsam vorberechneten Planetenpositionen für jede Stufe. OpenMP verteilt die unabhängigen Klone auf CPU-Threads. Je ein CUDA-Thread propagiert einen Klon in Abschnitten von 32 Schritten. Beide Implementierungen verwenden kompensierte Summation sowie getrennte Multiplikations- und Additionsoperationen. Das Kraftmodell umfasst zehn gravitative Körper und den solaren 1PN-Term. Die adaptiven CPU-Integrationen in anderen Abschnitten gehören zu eigenen Experimenten.",
        rows: [
          { label: "Testsystem", value: "Intel Core i7-10750H, 6 OpenMP-Threads · NVIDIA GeForce RTX 2060, CUDA Toolkit 12.8" },
          { label: "Vorgegebene Zeitgitter", value: "Fern von den Begegnungen betragen die Schritte bis zu 1,5 oder 0,75 Tage. Innerhalb eines Tages um die Begegnungszentren sind es bis zu 0,003 oder 0,0015 Tage." }
        ]
      },
      {
        title: "Gemessene Laufzeit",
        detail: "Fünf Durchläufe pro Gerät, Gitter und Zeitfenster. Jede CUDA-Messung umfasst Speicherallokation, Übertragung der Klone in beide Richtungen und Synchronisierung beim Rücktransfer. Der Median nach dem Aufwärmen beruht auf den vier Aufrufen nach dem ersten. Gitteraufbau und Übertragung sind separat erfasst. Der erste Upload umfasst die Initialisierung des CUDA-Kontexts.",
        rows: [
          { label: "Fenster 2036, Gitter mit 1,5 Tagen", value: "CPU 10,44 s · GPU 1,87 s · 5,59×" },
          { label: "Fenster 2036, Gitter mit 0,75 Tagen", value: "CPU 22,83 s · GPU 3,57 s · 6,40×" },
          { label: "Erster Aufruf und erster Upload", value: "CPU 10,56 s · GPU 1,76 s · erster Gitterupload 0,239 s · Vorbereitung beider Fenster 0,582 s" }
        ]
      },
      {
        title: "Numerische Übereinstimmung",
        detail: "Der Indikator I ist eins, wenn der Minimalabstand im Fenster 2036 unter 6.378,1363 km liegt und der Klon die Kugel in der Simulation vorher nicht betreten hat. Mit archivierten Gewichten wᵢ = p(zᵢ)/q(zᵢ) ergibt sich p̂ = mean(wᵢIᵢ), der Stichproben-Standardfehler ist sd(wᵢIᵢ)/√N. Die gemeinsame Stichprobe ermöglicht den Vergleich jedes einzelnen Klons. Eine Gitterverfeinerung zeigt zusätzlich die Empfindlichkeit gegenüber der Diskretisierung. Stichprobenfehler, Gitterempfindlichkeit und Unsicherheit des Kraftmodells sind getrennte Größen.",
        rows: [
          { label: "CPU ↔ GPU, Gitter mit 1,5 Tagen", value: "0 von 1.536 Klassifikationen zwischen Geräten geändert. Maximale Abstandsdifferenz 0,00000 km. Abweichungen vom Archiv: 0. p̂ = (1,162 ± 0,058) × 10⁻⁵." },
          { label: "CPU ↔ GPU, Gitter mit 0,75 Tagen", value: "0 von 1.536 Klassifikationen zwischen Geräten geändert. Maximale Abstandsdifferenz 0,00000 km. Abweichungen vom Archiv: 0. p̂ = (1,162 ± 0,058) × 10⁻⁵." },
          { label: "Gitterverfeinerung auf der GPU", value: "Bei Halbierung der Schrittweite änderten sich 1 von 1.536 Klassifikationen. Trefferzahlen 598 → 597." },
          { label: "Geltungsbereich", value: "Wiederholung eines historischen Experiments. Die Beschleunigung gilt für dieses Testsystem, diese Implementierung und diese Batchgröße." }
        ]
      }
    ]
  }
};
