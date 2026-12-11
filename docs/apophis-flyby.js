(() => {
  const section = document.querySelector("#orbit-scales");
  const interactive = section.querySelector("[data-flyby-interactive]");
  const canvas = interactive.querySelector("canvas");
  const context = canvas.getContext("2d");
  if (!context) return;

  const time = interactive.querySelector("#flyby-time");
  const zoom = interactive.querySelector("#flyby-zoom");
  const offset = interactive.querySelector("[data-flyby-offset]");
  const earthDistance = interactive.querySelector("[data-flyby-earth]");
  const moonDistance = interactive.querySelector("[data-flyby-moon]");
  const outside = interactive.querySelector("[data-flyby-outside]");
  const insideGeo = interactive.querySelector("[data-flyby-inside-geo]");
  const outsideGeo = interactive.querySelector("[data-flyby-outside-geo]");
  const geoRadius = Number(section.querySelector('[data-orbit-guide="geo"]').dataset.number);
  const staticFigure = section.querySelector("[data-flyby-static]");
  const guides = [...section.querySelectorAll("[data-orbit-guide]")].map(node => ({
    radius: Number(node.dataset.number),
    color: {leo: "#2f747f", gps: "#3d677e", geo: "#6a588d"}[node.dataset.orbitGuide],
    dashed: node.dataset.orbitGuide === "gps",
  }));
  const views = {
    near: {span: 55000, center: 0, bar: 20000},
    orbits: {span: 110000, center: 0, bar: 50000},
    moon: {span: 300000, center: 150000, bar: 100000},
  };
  const earthColor = "#2f5c80";
  const apophisColor = "#a34722";
  const moonColor = "#586579";

  function ring(x, y, radius) {
    context.beginPath();
    context.arc(x, y, radius, 0, Math.PI * 2);
  }

  function marker(x, y, radius, color) {
    ring(x, y, radius);
    context.fillStyle = color;
    context.fill();
    context.lineWidth = 1.5;
    context.strokeStyle = "#fff";
    context.stroke();
  }

  function path(points, x, y, color, width) {
    context.beginPath();
    context.moveTo(x(points[0][0]), y(points[0][1]));
    for (const [px, py] of points.slice(1)) context.lineTo(x(px), y(py));
    context.lineWidth = width;
    context.strokeStyle = color;
    context.stroke();
  }

  function init(data) {
    const {samples, earth_reference_radius_km: earthRadius} = data;
    if (!Array.isArray(samples) || samples.length < 2 || !Number.isFinite(earthRadius) ||
        samples.some(row => row.length !== 7 || !row.every(Number.isFinite))) return;

    const first = samples[0][0];
    const step = samples[1][0] - first;
    time.min = first;
    time.max = samples.at(-1)[0];
    time.step = step;
    const track = samples.map(([, x, y]) => [x, y]);

    function draw() {
      const minute = Number(time.value);
      const index = Math.round((minute - first) / step);
      const [, ax, ay, az, mx, my, mz] = samples[index];
      const lang = document.documentElement.lang;
      const numbers = new Intl.NumberFormat(lang, {maximumFractionDigits: 0});
      const minutes = new Intl.NumberFormat(lang, {signDisplay: "exceptZero"});
      offset.textContent = minutes.format(minute).replace("-", "\u2212") + "\u00a0min";
      time.setAttribute("aria-valuetext", offset.textContent);
      const distance = Math.hypot(ax, ay, az);
      insideGeo.hidden = distance >= geoRadius;
      outsideGeo.hidden = !insideGeo.hidden;
      earthDistance.textContent = numbers.format(distance) + "\u00a0km";
      moonDistance.textContent = numbers.format(Math.hypot(ax - mx, ay - my, az - mz)) + "\u00a0km";

      canvas.dataset.view = zoom.value;
      const {width, height} = canvas.getBoundingClientRect();
      if (!width || !height) return;
      const density = window.devicePixelRatio || 1;
      const backingWidth = Math.round(width * density);
      const backingHeight = Math.round(height * density);
      if (canvas.width !== backingWidth) canvas.width = backingWidth;
      if (canvas.height !== backingHeight) canvas.height = backingHeight;
      context.setTransform(backingWidth / width, 0, 0, backingHeight / height, 0, 0);
      context.clearRect(0, 0, width, height);

      const view = views[zoom.value];
      const scale = width / (2 * view.span);
      const x = km => width / 2 + (km - view.center) * scale;
      const y = km => height * .48 - km * scale;
      const cx = x(0), cy = y(0);

      if (zoom.value === "moon") {
        context.setLineDash([4, 5]);
        path([[0, 0], [mx, my]], x, y, "#9aa9bb", 1);
        context.setLineDash([]);
      }
      ring(cx, cy, earthRadius * scale);
      context.fillStyle = earthColor;
      context.fill();
      for (const guide of guides) {
        ring(cx, cy, guide.radius * scale);
        context.lineWidth = 1.4;
        context.strokeStyle = guide.color;
        if (guide.dashed) context.setLineDash([5, 4]);
        context.stroke();
        context.setLineDash([]);
      }

      path(track, x, y, "#b48675", 1.4);
      path(track.slice(0, index + 1), x, y, apophisColor, 2.2);
      marker(x(mx), y(my), 5, moonColor);
      marker(x(ax), y(ay), 5, apophisColor);
      if (zoom.value === "moon") {
        context.font = "13px system-ui, sans-serif";
        context.fillStyle = moonColor;
        context.textAlign = "right";
        context.fillText(interactive.querySelector(".guide-moon").textContent, x(mx), y(my) - 12);
        context.textAlign = "left";
      }
      outside.hidden = x(ax) >= 0 && x(ax) <= width && y(ay) >= 0 && y(ay) <= height;

      const barX = 14, barY = height - 19, barWidth = view.bar * scale;
      context.fillStyle = "#385067";
      context.fillRect(barX, barY, barWidth, 2);
      context.fillRect(barX, barY - 3, 1, 7);
      context.fillRect(barX + barWidth, barY - 3, 1, 7);
      context.font = "12px system-ui, sans-serif";
      context.fillText(numbers.format(view.bar) + " km", barX, barY - 8);
    }

    time.addEventListener("input", draw);
    zoom.addEventListener("change", draw);
    document.querySelector("#lang").addEventListener("change", draw);
    interactive.querySelector("[data-flyby-reset]").addEventListener("click", () => {
      time.value = 0;
      draw();
    });
    interactive.hidden = false;
    staticFigure.hidden = true;
    draw();
    new ResizeObserver(draw).observe(canvas);
  }

  fetch("data/apophis-orbit-scales/ephemeris.json").then(response => {
    if (!response.ok) throw new Error("Cannot load flyby samples");
    return response.json();
  }).then(init).catch(() => {
    interactive.hidden = true;
    staticFigure.hidden = false;
  });
})();
