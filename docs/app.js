(() => {
  const language = document.getElementById("lang");
  const content = window.orbitContent;
  const data = window.orbitMeasurements;
  const bodyButtons = document.querySelectorAll("[data-body]");
  const svgNS = "http://www.w3.org/2000/svg";
  const params = new URLSearchParams(location.search);
  let selected = params.get("body") === "eros" ? "eros" : "apophis";
  const requested = params.get("lang");
  let lang = Object.hasOwn(content, requested) ? requested : "en";

  function element(tag, value, className) {
    const node = document.createElement(tag);
    if (value !== undefined) node.textContent = value;
    if (className) node.className = className;
    return node;
  }

  function svgNode(tag, attrs, value) {
    const node = document.createElementNS(svgNS, tag);
    for (const [name, attr] of Object.entries(attrs)) node.setAttribute(name, attr);
    if (value !== undefined) node.textContent = value;
    return node;
  }

  function number(value, digits = 0, signed = false) {
    return new Intl.NumberFormat(lang, {
      maximumFractionDigits: digits,
      signDisplay: signed ? "exceptZero" : "auto",
    }).format(value).replace("-", "\u2212");
  }

  function makeTable(headers, rows, label) {
    const table = element("table");
    if (label) table.setAttribute("aria-label", label);
    if (headers) {
      const row = table.createTHead().insertRow();
      for (const header of headers) {
        const cell = element("th", header);
        cell.scope = "col";
        row.append(cell);
      }
    }
    const body = table.createTBody();
    for (const values of rows) {
      const row = body.insertRow();
      const label = element("th", values[0]);
      label.scope = "row";
      row.append(label);
      for (const value of values.slice(1)) row.append(element("td", value));
    }
    return table;
  }

  function drawEncounter(lex) {
    const plot = document.getElementById("minima");
    if (!plot) return;
    const trajectory = data[selected];
    const [kmUnit, mUnit] = lex.units;
    const rows = trajectory.minima;
    const compact = window.matchMedia("(max-width: 40rem)").matches;
    const width = compact ? 400 : 640;
    const left = compact ? 72 : 77;
    const right = width - 18;
    const first = rows[0][1] - 72;
    const last = rows.at(-1)[1] + 56;
    const yMin = selected === "eros" ? 7 : 4;
    const yMax = 8.62;
    const x = jd => left + (jd - first) / (last - first) * (right - left);
    const y = km => 240 - (Math.log10(km) - yMin) / (yMax - yMin) * 195;
    plot.setAttribute("viewBox", "0 0 " + width + " 280");
    plot.setAttribute("aria-label", lex.minimaTitle + " · " + lex[selected]);
    plot.replaceChildren(
      svgNode("text", {x: 4, y: 23}, lex.rangeAxis),
      svgNode("line", {x1: left, y1: 240, x2: right, y2: 240, class: "axis"}),
      svgNode("line", {x1: left, y1: 45, x2: left, y2: 240, class: "axis"})
    );
    for (let power = yMin; power <= Math.floor(yMax); power++) {
      const position = y(10 ** power);
      plot.append(
        svgNode("line", {x1: left, y1: position, x2: right, y2: position, class: "grid"}),
        svgNode("text", {x: left - 12, y: position - 3, "text-anchor": "end"}, "10" + "⁰¹²³⁴⁵⁶⁷⁸⁹"[power])
      );
    }
    const years = selected === "apophis" ? [2021, 2025, 2029, 2033, 2036] : [2005, 2007, 2009, 2011];
    for (const year of years) {
      const position = x(Date.UTC(year, 0, 1) / 86400000 + 2440587.5);
      if (position < left || position > right) continue;
      plot.append(svgNode("text", {x: position, y: 266, "text-anchor": "middle"}, String(year)));
    }
    const dateFormat = new Intl.DateTimeFormat(lang, {dateStyle: "medium", timeZone: "UTC"});
    const plotRows = [];
    for (const [day, jd, km, featured] of rows) {
      const date = dateFormat.format(new Date(day));
      const distance = number(km, 6);
      const point = svgNode("circle", {cx: x(jd), cy: y(km), r: featured ? 6.5 : 4.5, class: featured ? "featured" : "dot"});
      point.append(svgNode("title", {}, date + " · " + distance + " " + kmUnit));
      plot.append(point);
      plotRows.push([date, distance]);
    }
    document.getElementById("minima-table").replaceChildren(makeTable([lex.date, lex.distance], plotRows, lex.minimaTitle));

    const card = document.getElementById("object-note");
    const stats = element("dl", undefined, "metrics");
    for (const [index, [dist, residual]] of trajectory.featured.entries()) {
      const row = element("div");
      const date = lex[selected + "Dates"][index];
      const value = element("dd", number(dist, 2) + " " + kmUnit);
      value.append(element("span", lex.residual + " (" + lex[selected + "Reference"] + ") " + number(residual, 3, true) + " " + mUnit, "caption"));
      row.append(element("dt", date + " · TDB"), value);
      stats.append(row);
    }
    card.replaceChildren(element("h3", lex[selected]), element("p", lex[selected + "Text"]), stats);
    const archive = document.getElementById("minima-source");
    archive.href = "data/everhart27_isolation_" + selected + ".json";
    archive.textContent = selected === "eros" ? lex.sourceEros : lex.sourceApophis;
    for (const button of bodyButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.body === selected));
      button.disabled = false;
    }
  }

  function createBars(rows, label) {
    const largest = Math.max(...rows.map(row => Math.abs(row.magnitude)));
    const chart = element("div", undefined, "bar-chart");
    chart.setAttribute("role", "group");
    chart.setAttribute("aria-label", label);
    for (const {name, magnitude, value, tone} of rows) {
      const line = element("div");
      const labels = element("div", undefined, "bar-label");
      labels.append(element("span", name), element("strong", value));
      const track = element("div", undefined, "bar-track");
      track.setAttribute("aria-hidden", "true");
      const fill = element("div", undefined, "bar-fill");
      if (tone) fill.classList.add(tone);
      fill.style.width = (100 * Math.abs(magnitude) / largest) + "%";
      track.append(fill);
      line.append(labels, track);
      chart.append(line);
    }
    return chart;
  }

  function drawGpu(lex) {
    const report = window.orbitGpu?.[lang];
    const panel = document.getElementById("gpu");
    if (!report || !panel) return;
    const groups = element("div", undefined, "gpu-groups");
    for (const group of report.groups) {
      const item = element("section", undefined, "gpu-group");
      item.append(element("h4", group.title));
      if (group.detail) item.append(element("p", group.detail));
      const table = makeTable(null, group.rows.map(({label, value}) => [label, value]), group.title);
      item.append(table);
      groups.append(item);
    }
    const sources = element("p", undefined, "caption");
    const archive = element("a", lex.sourceGpu);
    archive.href = "data/gpu-benchmark.json";
    const code = element("a", lex.sourceGpuCode);
    code.href = "https://github.com/DerAndr/orbit-encounter-lab/tree/main/hardware";
    sources.append(archive, document.createTextNode(" · "), code);
    panel.replaceChildren(element("h3", report.title), element("p", report.summary));
    if (report.chart) {
      const chart = element("figure", undefined, "gpu-chart");
      const seconds = lex.units.at(-1);
      const chartRows = report.chart.rows.flatMap(row => [
        {name: row.label + " · CPU", magnitude: row.cpuSeconds, value: number(row.cpuSeconds, 3) + " " + seconds},
        {name: row.label + " · GPU", magnitude: row.gpuSeconds, value: number(row.gpuSeconds, 3) + " " + seconds, tone: "gpu-fill"},
      ]);
      chart.append(element("figcaption", report.chart.title, "figure-title"), createBars(chartRows, report.chart.title));
      panel.append(chart);
    }
    panel.append(groups, sources);
    panel.hidden = false;
  }

  function render() {
    const lex = content[lang];
    const [, mUnit, mmUnit, umUnit, nsUnit, secondUnit] = lex.units;
    document.documentElement.lang = lang;
    if (!document.body.dataset.library) document.title = lex.title + " · Orbit Encounter Lab";
    for (const node of document.querySelectorAll("[data-text]")) node.textContent = lex[node.dataset.text];
    for (const node of document.querySelectorAll("[data-label]")) node.setAttribute("aria-label", lex[node.dataset.label]);
    for (const img of document.querySelectorAll("img[data-alt]")) img.alt = lex[img.dataset.alt];
    drawEncounter(lex);
    document.getElementById("step-chart")?.replaceChildren(createBars(data.steps.map(([count, delta], index) => ({
      name: lex.steps[index], magnitude: count, value: number(count) + " · " + number(delta, 3, true) + " " + mmUnit,
    })), lex.stepTitle));
    document.getElementById("clock-chart")?.replaceChildren(createBars(data.clocks.map((delta, index) => ({
      name: lex.clocks[index], magnitude: delta, value: number(delta, 3, true) + " " + mUnit,
    })), lex.clockTitle));
    const locatorRows = ["eros", "apophis"].map(key => {
      const row = data[key].locator;
      return [lex[key], number(row.matched), number(row.unresolved), number(row.distanceUm, 2) + " " + umUnit,
        number(row.timeNs, 2) + " " + nsUnit, number(row.scanSeconds, 3) + " / " + number(row.isolateSeconds, 3) + " " + secondUnit];
    });
    document.getElementById("locator-table")?.replaceChildren(makeTable(lex.locCols, locatorRows, lex.locTitle));
    drawGpu(lex);
  }

  for (const button of bodyButtons) {
    button.addEventListener("click", () => {
      selected = button.dataset.body;
      drawEncounter(content[lang]);
    });
  }
  language.addEventListener("change", () => {
    lang = language.value;
    const url = new URL(location.href);
    url.searchParams.set("lang", lang);
    history.replaceState(null, "", url);
    render();
  });
  window.matchMedia("(max-width: 40rem)").addEventListener("change", () => drawEncounter(content[lang]));
  language.value = lang;
  render();
})();
