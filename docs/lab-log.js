(() => {
  const repository = "https://github.com/DerAndr/orbit-encounter-lab";
  const evidence = {
    clock: "#apophis-clock",
    trace: "data/apophis-clock-trace.json",
    package: repository + "#readme",
    provenance: "data/CPU-PROVENANCE.md",
    gpu: "data/gpu-benchmark.json",
    hardware: repository + "/tree/main/hardware",
    seed: repository + "/blob/main/hardware/reproduce_proposal.py",
    adaptive: "data/everhart27_adaptive_apophis.json",
    windows: "data/everhart27_postflyby.json",
    clocks: "data/everhart27_clock_benchmark.json",
    eros: "data/everhart27_isolation_eros.json",
    apophis: "data/everhart27_isolation_apophis.json",
  };

  const entries = {
    en: {
      nav: "Lab log",
      title: "Lab log",
      order: "Most recent work first.",
      date: "4 December 2026",
      stages: [
        ["Traced the IAS15 clock error", "Added an interactive plot of the archived divergence from January 2021 to March 2036 and a close-up of the 2029 flyby. Two small changes to the step floor reduced the difference between the calculated 2036 minima from 5,571 km to below 1 km. The cause of the separate discrepancy between the JPL mission ephemeris and CAD is still open.", {clock: "Interactive experiment", trace: "Trace and controls"}],
        ["Published the reproduction package and site", "Released the CPU experiments as a Python command-line package and presented the archived results in English, Russian and German. The package checks digests of the published inputs and results and reconstructs the ephemeris subsets used for new integrations.", {package: "Package and commands", provenance: "CPU data provenance"}],
        ["Replayed the historical sample on CPU and GPU", "Ran the same 1,536 Apophis clones through OpenMP and CUDA on a common time grid. Warm GPU batches were about 5.5–6.4 times as fast on the archived workstation. Regenerating the proposal from its recorded seed reproduced all clone coordinates. The benchmark uses a historical orbit solution from 2009.", {gpu: "Timing and paired outcomes", hardware: "Benchmark setup", seed: "Seed replay"}],
        ["Tested adaptive Everhart steps and post-flyby windows", "Compared step schedules after the 2029 flyby and added an adaptive run that checks a full step against two half steps throughout the arc. It accepted 1,148 steps. Its 2036 minimum was about 0.372 km farther from Earth’s centre than the mission SPK minimum.", {adaptive: "Adaptive run", windows: "Post-flyby runs"}],
        ["Added local clocks and compared two event locators", "Tested local time origins in the Everhart reconstruction, then compared root isolation with an eight-subinterval scan on the same accepted steps. The two locators matched five minima for Eros and 17 for Apophis. Isolation used fewer direct Earth ephemeris queries on the Apophis run and took longer than the scan.", {clocks: "Local clocks", eros: "Eros locator run", apophis: "Apophis locator run"}],
        ["2015 · Dissertation groundwork", "The dissertation studied planetary encounters, virtual asteroids with correlated orbital elements and the Yarkovsky effect. Its comparison of fixed and variable Everhart steps provided the starting point for the later reconstruction.", {}],
      ],
    },
    ru: {
      nav: "Журнал",
      title: "Журнал лаборатории",
      order: "Сначала новые записи.",
      date: "4 декабря 2026",
      stages: [
        ["Проследили ошибку часов IAS15", "Добавили интерактивный график архивного расхождения с января 2021 по март 2036 года и увеличенный фрагмент вокруг пролёта 2029 года. Два малых изменения нижней границы шага сократили разность расчётных минимумов 2036 года с 5 571 км до менее чем 1 км. Причина отдельного расхождения миссионной эфемериды JPL с каталогом CAD остаётся открытой.", {clock: "Интерактивный опыт", trace: "Траектории и контрольные прогоны"}],
        ["Опубликовали пакет воспроизведения и сайт", "Выпустили CPU-эксперименты в виде консольного пакета Python и представили архивные результаты на английском, русском и немецком. Пакет сверяет контрольные суммы опубликованных входов и результатов и восстанавливает фрагменты эфемерид для новых интеграций.", {package: "Пакет и команды", provenance: "Происхождение данных CPU-опытов"}],
        ["Повторили историческую выборку на CPU и GPU", "Рассчитали одни и те же 1 536 клонов Апофиса с OpenMP и CUDA на общей сетке времени. После прогрева серии GPU на архивной рабочей станции выполнялись примерно в 5,5–6,4 раза быстрее. Генерация предложения с сохранённым зерном воспроизвела все координаты клонов. В опыте использовано историческое орбитальное решение 2009 года.", {gpu: "Время и парные исходы", hardware: "Постановка измерений", seed: "Повтор генерации выборки"}],
        ["Проверили адаптивный шаг Эверхарта и окна после пролёта", "Сравнили расписания шагов после пролёта 2029 года и добавили адаптивный прогон со сравнением полного шага с двумя половинными на всей дуге. Прогон принял 1 148 шагов. Минимум 2036 года оказался примерно на 0,372 км дальше от центра Земли, чем минимум миссионного SPK.", {adaptive: "Адаптивный прогон", windows: "Прогоны после пролёта"}],
        ["Добавили локальные часы и сравнили два поиска событий", "Проверили локальные начала отсчёта в реконструкции Эверхарта, затем на одних и тех же принятых шагах сравнили изоляцию корней с просмотром восьми подынтервалов. Оба способа нашли пять совпавших минимумов у Эроса и 17 у Апофиса. В опыте с Апофисом изоляция потребовала меньше прямых запросов эфемериды Земли и заняла больше времени, чем просмотр.", {clocks: "Локальные часы", eros: "Поиск минимумов Эроса", apophis: "Поиск минимумов Апофиса"}],
        ["2015 · Основа в диссертации", "В диссертации изучались сближения с планетами, виртуальные астероиды с коррелированными элементами и эффект Ярковского. Сравнение постоянного и переменного шага Эверхарта стало отправной точкой для последующей реконструкции.", {}],
      ],
    },
    de: {
      nav: "Laborjournal",
      title: "Laborjournal",
      order: "Neueste Arbeiten zuerst.",
      date: "4. Dezember 2026",
      stages: [
        ["Den IAS15-Uhrfehler nachverfolgt", "Ein interaktives Diagramm zeigt die archivierte Abweichung von Januar 2021 bis März 2036 sowie eine Detailansicht des Vorbeiflugs 2029. Zwei kleine Änderungen der Mindestschrittweite verringerten die Differenz der berechneten Minima für 2036 von 5.571 km auf unter 1 km. Die Ursache der gesonderten Abweichung zwischen JPL-Missionsephemeride und CAD ist weiterhin offen.", {clock: "Interaktives Experiment", trace: "Zeitreihe und Kontrollläufe"}],
        ["Das Reproduktionspaket und die Website veröffentlicht", "Die CPU-Experimente erschienen als Python-Paket mit Kommandozeile, die archivierten Ergebnisse auf Englisch, Russisch und Deutsch. Das Paket prüft die Prüfsummen der veröffentlichten Eingabe- und Ergebnisdateien und rekonstruiert die Ephemeridenausschnitte für neue Integrationen.", {package: "Paket und Befehle", provenance: "Herkunft der CPU-Daten"}],
        ["Die historische Stichprobe auf CPU und GPU wiederholt", "Dieselben 1.536 Apophis-Klone wurden mit OpenMP und CUDA auf einem gemeinsamen Zeitgitter berechnet. Nach dem Aufwärmen liefen die GPU-Batches auf dem verwendeten Rechner etwa 5,5- bis 6,4-mal so schnell. Der gespeicherte Zufallsstartwert reproduzierte sämtliche Klonkoordinaten. Grundlage war eine historische Bahnlösung aus dem Jahr 2009.", {gpu: "Laufzeiten und paarweise Ergebnisse", hardware: "Versuchsaufbau", seed: "Reproduktion der Stichprobe"}],
        ["Adaptive Everhart-Schritte und Zeitfenster nach dem Vorbeiflug geprüft", "Nach dem Vorbeiflug 2029 wurden verschiedene Schrittfolgen verglichen. Ein adaptiver Lauf verglich über den gesamten Bahnbogen einen vollen Schritt mit zwei halben Schritten und akzeptierte 1.148 Schritte. Sein Minimum für 2036 lag etwa 0,372 km weiter vom Erdmittelpunkt entfernt als das Minimum der SPK-Missionsephemeride.", {adaptive: "Adaptiver Lauf", windows: "Läufe nach dem Vorbeiflug"}],
        ["Lokale Uhren eingeführt und zwei Ereignissuchen verglichen", "Die Everhart-Rekonstruktion erhielt lokale Zeitursprünge. Auf denselben akzeptierten Schritten wurden anschließend Nullstellenisolation und Suche in acht Teilintervallen verglichen. Beide Verfahren fanden fünf übereinstimmende Minima für Eros und 17 für Apophis. Beim Apophis-Lauf benötigte die Isolation weniger direkte Abfragen der Erdephemeride und dauerte länger als die Intervallsuche.", {clocks: "Lokale Uhren", eros: "Ereignissuche für Eros", apophis: "Ereignissuche für Apophis"}],
        ["2015 · Grundlagen der Dissertation", "Die Dissertation untersuchte Planetenbegegnungen, virtuelle Asteroiden mit korrelierten Bahnelementen und den Jarkowski-Effekt. Ihr Vergleich fester und variabler Everhart-Schritte bildete den Ausgangspunkt der späteren Rekonstruktion.", {}],
      ],
    },
  };

  window.renderLabLog = (language) => {
    const target = document.getElementById("lab-log-content");
    if (!target) return;
    const {nav, title, order, date, stages} = entries[language] ?? entries.en;
    const heading = document.getElementById("lab-log-title");
    const navLink = document.getElementById("lab-log-nav");
    if (heading) heading.textContent = title;
    if (navLink) navLink.textContent = nav;

    const intro = document.createElement("p");
    intro.className = "caption";
    intro.textContent = order;
    const list = document.createElement("ol");
    list.className = "lab-log-list";
    for (const [index, [label, report, sources]] of stages.entries()) {
      const row = document.createElement("li");
      const article = document.createElement("article");
      const title = document.createElement("h3");
      title.textContent = label;
      const body = document.createElement("p");
      body.textContent = report;
      if (index < 2) {
        const dateLine = document.createElement("p");
        dateLine.className = "caption";
        const timestamp = document.createElement("time");
        timestamp.dateTime = "2026-12-04";
        timestamp.textContent = date;
        dateLine.append(timestamp);
        article.append(dateLine);
      }
      article.append(title, body);
      const links = Object.entries(sources);
      if (links.length) {
        const line = document.createElement("p");
        line.className = "caption lab-log-sources";
        for (const [index, [key, text]] of links.entries()) {
          if (index) line.append(document.createTextNode(" · "));
          const link = document.createElement("a");
          link.href = evidence[key];
          link.textContent = text;
          line.append(link);
        }
        article.append(line);
      }
      row.append(article);
      list.append(row);
    }
    target.replaceChildren(intro, list);
  };
})();
