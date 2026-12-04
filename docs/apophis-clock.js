(() => {
  const section = document.getElementById("apophis-clock");
  const content = window.apophisClockContent;
  if (!section || !content) return;
  const get = name => document.getElementById("apophis-" + name);
  const plot = get("plot");
  const staticPlot = get("static-plot");
  const failureText = staticPlot ? "failed" : "loadingFailed";
  const controls = get("controls");
  const languageSelect = document.getElementById("lang");
  const slider = get("epoch");
  const all = get("all");
  const zoom = get("zoom");
  const status = get("figure-status");
  const readout = get("readout");
  let archive, modeArchive, language, lex, selected, geometry;
  let failed = false;
  let zoomed = false;
  let points = [];

  function number(value, digits = 0, signed = false, fixed = true) {
    return new Intl.NumberFormat(language, {
      minimumFractionDigits: fixed ? digits : 0,
      maximumFractionDigits: digits,
      signDisplay: signed ? "exceptZero" : "auto",
      useGrouping: true,
    }).format(value).replace("-", "−");
  }

  function measure(value, unit, digits, signed = false, fixed = true) {
    return number(value, digits, signed, fixed) + "\u00a0" + lex.units[unit];
  }

  function interpolate(key, values) {
    section.querySelector('[data-apophis-value="' + key + '"]').textContent =
      lex[key].replace(/\{(\w+)\}/g, (_, name) => values[name]);
  }

  function svg(tag, attributes, label) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    if (label !== undefined) node.textContent = label;
    return node;
  }

  function draw() {
    if (!points.length) return;
    const width = Math.max(220, Math.round(plot.getBoundingClientRect().width));
    const left = 43;
    const right = width - 18;
    const top = 36;
    const bottom = 236;
    const first = points[0].days_from_2029;
    const last = points[points.length - 1].days_from_2029;
    const positive = points.filter(point => point.position_gap_km > 0);
    const logs = positive.map(point => Math.log10(point.position_gap_km));
    const minLog = Math.floor(Math.min(...logs));
    const maxLog = Math.max(minLog + 1, Math.ceil(Math.max(...logs)));
    const x = days => left + (days - first) / (last - first) * (right - left);
    const y = log => bottom - (log - minLog) / (maxLog - minLog) * (bottom - top);
    geometry = {width, left, right, first, last};
    plot.setAttribute("viewBox", "0 0 " + width + " 271");
    plot.replaceChildren(
      svg("text", {x: 4, y: 17}, lex.units.km),
      svg("line", {x1: left, y1: top, x2: left, y2: bottom, class: "axis"}),
      svg("line", {x1: left, y1: bottom, x2: right, y2: bottom, class: "axis"})
    );
    const powers = {"-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"};
    for (let power = minLog; power <= maxLog; power++) {
      plot.append(
        svg("line", {x1: left, y1: y(power), x2: right, y2: y(power), class: "grid"}),
        svg("text", {x: left - 7, y: y(power) + 4, "text-anchor": "end"},
          "10" + String(power).split("").map(digit => powers[digit]).join(""))
      );
    }
    const ticks = zoomed
      ? [-30, -15, 0, 15, 30].map(day => [day, measure(day, "day", 0, true)])
      : (width < 400 ? [2021, 2029, 2036] : [2021, 2025, 2029, 2033, 2036]).map(year =>
          [Date.UTC(year, 0, 1) / 86400000 + 2440587.5 - archive.events[0].jd_tdb, String(year)]);
    for (const [day, label] of ticks) {
      if (day < first - 1e-8 || day > last + 1e-8) continue;
      const position = x(day);
      const anchor = day === first ? "start" : position > width - 35 ? "end" : "middle";
      plot.append(svg("text", {x: position, y: 259, "text-anchor": anchor}, label));
    }
    const flybyX = x(0);
    plot.append(
      svg("line", {x1: flybyX, y1: top, x2: flybyX, y2: bottom, class: "clock-flyby"}),
      svg("text", {x: flybyX, y: 17, "text-anchor": "middle"}, lex.flybyMarker),
      svg("polyline", {class: "clock-path", points: positive.map(point =>
        x(point.days_from_2029) + "," + y(Math.log10(point.position_gap_km))).join(" ")})
    );
    for (const point of positive) {
      plot.append(svg("circle", {
        cx: x(point.days_from_2029), cy: y(Math.log10(point.position_gap_km)), r: 2, class: "dot",
      }));
    }
    if (selected.position_gap_km > 0) {
      plot.append(svg("circle", {
        cx: x(selected.days_from_2029), cy: y(Math.log10(selected.position_gap_km)), r: 6, class: "featured",
      }));
    }
  }

  function updateReadout() {
    selected = points[Number(slider.value)];
    const epoch = new Date(selected.date_tdb + "Z");
    const date = new Intl.DateTimeFormat(language, {
      dateStyle: "medium", timeStyle: "medium", timeZone: "UTC", hourCycle: "h23",
    }).format(epoch);
    const parts = [
      date + " TDB",
      "JD " + selected.jd_tdb.toFixed(9),
      lex.distance + " " + measure(selected.position_gap_km, "km", 9, false, false),
      lex.defect + " " + measure(selected.clock_j2000_s * 1000, "ms", 6, true, false),
      lex.nearDefect + " " + measure(selected.clock_near_s * 1e9, "ns", 3, true, false),
    ];
    slider.setAttribute("aria-valuetext", parts.join(", "));
    readout.textContent = parts.join(" · ");
    draw();
  }

  function setWindow(close) {
    zoomed = close;
    points = archive.samples.filter(point => !close || Math.abs(point.days_from_2029) <= 30 + 1e-8);
    all.setAttribute("aria-pressed", String(!close));
    zoom.setAttribute("aria-pressed", String(close));
    slider.max = points.length - 1;
    const previous = points.indexOf(selected);
    slider.value = previous >= 0 ? previous : close
      ? points.findIndex(point => point.days_from_2029 === 0)
      : points.length - 1;
    updateReadout();
  }

  function renderSummary() {
    const {samples, events, controls, reproduction} = archive;
    const flyby = samples.find(point => point.days_from_2029 === 0);
    const year = samples.find(point => Math.abs(point.days_from_2029 - 365) < 1e-8);
    const revisit = events.find(event => event.year === 2036);
    const lower = controls.find(run => run.id === "lower");
    const upper = controls.find(run => run.id === "upper");
    const controlledDelta = run => run.events.find(event => event.year === 2036).minimum_range_delta_km;
    const minimum = measure(revisit.minimum_range_delta_km, "km", 3, true);
    get("step").textContent = measure(reproduction.j2000.floor_clock_defect_s * 1e9 / reproduction.j2000.floor_count, "ns", 1, true);
    get("drift").textContent = measure(flyby.clock_j2000_s * 1000, "ms", 3, true);
    get("minimum").textContent = get("minima").textContent = minimum;
    get("position").textContent = measure(revisit.same_epoch_position_gap_km, "km", 3);
    get("geocentric").textContent = measure(revisit.same_epoch_range_delta_km, "km", 3, true);
    get("timing").textContent = measure(revisit.minimum_time_delta_s, "s", 3, true);
    interpolate("driftText", {count: number(flyby.floor_j2000)});
    interpolate("growth", {
      encounterGap: measure(flyby.position_gap_km * 1000, "m", 2),
      velocityGap: measure(flyby.velocity_gap_ms * 1000, "mmps", 1),
      yearGap: measure(year.position_gap_km, "km", 2),
    });
    interpolate("controlText", {
      lowerShift: measure(lower.floor_change_ns, "ns", 3, true),
      upperShift: measure(upper.floor_change_ns, "ns", 3, true),
      lowerDelta: measure(controlledDelta(lower), "km", 3, true),
      upperDelta: measure(controlledDelta(upper), "km", 3, true),
    });
  }

  function renderModes() {
    const getRun = (mode, origin) => modeArchive.runs.find(run =>
      run.sample === "dense" && run.effective === mode && run.origin === origin);
    const prsJ2000 = getRun("prs23", archive.origins.j2000);
    const prsNear = getRun("prs23", archive.origins.near);
    const global = getRun("global", archive.origins.j2000);
    if (!prsJ2000?.events.length || !prsNear?.events.length || !global) return;
    interpolate("prsText", {
      prsDelta: measure(prsJ2000.events[prsJ2000.events.length - 1].km -
        prsNear.events[prsNear.events.length - 1].km, "km", 3, true),
      globalSteps: number(global.n_accepted),
      prsSteps: number(prsJ2000.n_accepted),
    });
  }

  function renderLanguage(lang) {
    language = ["en", "ru", "de"].includes(lang) ? lang : "en";
    lex = content[language];
    for (const node of document.querySelectorAll("[data-apophis-text]")) {
      node.textContent = lex[node.dataset.apophisText];
    }
    for (const node of section.querySelectorAll("[data-apophis-label]")) {
      node.setAttribute("aria-label", lex[node.dataset.apophisLabel]);
    }
    if (staticPlot) staticPlot.alt = lex.staticAlt;
    const active = !plot.hasAttribute("hidden");
    status.textContent = failed ? lex[failureText] : active ? lex.ready : lex.loading;
    if (active) setWindow(zoomed);
    if (archive) renderSummary();
    if (archive && modeArchive) renderModes();
  }

  renderLanguage(new URLSearchParams(location.search).get("lang"));
  if (languageSelect) languageSelect.value = language;
  languageSelect?.addEventListener("change", () => renderLanguage(languageSelect.value));
  all.addEventListener("click", () => setWindow(false));
  zoom.addEventListener("click", () => setWindow(true));
  slider.addEventListener("input", updateReadout);
  plot.addEventListener("click", event => {
    if (!geometry) return;
    const {width, left, right, first, last} = geometry;
    const rect = plot.getBoundingClientRect();
    const offset = (event.clientX - rect.left) / rect.width * width;
    const days = first + (offset - left) / (right - left) * (last - first);
    slider.value = points.reduce((best, point, index) =>
      Math.abs(point.days_from_2029 - days) < Math.abs(points[best].days_from_2029 - days) ? index : best, 0);
    updateReadout();
  });
  if (typeof ResizeObserver === "function") {
    new ResizeObserver(() => { if (!plot.hasAttribute("hidden")) draw(); }).observe(plot);
  } else {
    window.addEventListener("resize", () => { if (!plot.hasAttribute("hidden")) draw(); });
  }

  async function fetchArchive(file) {
    const response = await fetch("data/" + file);
    if (!response.ok) throw new Error(response.statusText);
    return response.json();
  }

  async function loadPlot() {
    try {
      const data = await fetchArchive("apophis-clock-trace.json");
      if (!data.events?.length || !data.samples?.some(point => point.days_from_2029 === 0) ||
          !data.samples.some(point => point.position_gap_km > 0)) throw new Error("Missing trace samples");
      archive = data;
      plot.removeAttribute("hidden");
      setWindow(false);
    } catch (error) {
      console.error("Apophis plot:", error);
      plot.setAttribute("hidden", "");
      failed = true;
      status.textContent = lex[failureText];
      return;
    }

    if (controls) controls.hidden = false;
    if (staticPlot) staticPlot.hidden = true;
    all.disabled = zoom.disabled = slider.disabled = false;
    status.textContent = lex.ready;
    renderSummary();
    if (modeArchive) renderModes();
  }

  loadPlot().catch(error => console.error("Apophis summary:", error));
  fetchArchive("ias15_modes_strict_result.json").then(data => {
    modeArchive = data;
    if (archive) renderModes();
  }).catch(() => {});
})();
