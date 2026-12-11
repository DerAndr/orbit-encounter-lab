(() => {
  const section = document.querySelector("#orbit-scales");
  const interactive = section.querySelector("[data-flyby-interactive]");
  const staticFigure = section.querySelector("[data-flyby-static]");
  const canvas = interactive.querySelector("canvas");
  const context = canvas.getContext("2d");
  if (!context) return;

  const time = interactive.querySelector("#flyby-time");
  const zoom = interactive.querySelector("#flyby-zoom");
  const speed = interactive.querySelector("#flyby-speed");
  const mode = interactive.querySelector("#flyby-mode");
  const play = interactive.querySelector("[data-flyby-play]");
  const playLabel = play.querySelector("[data-play-label]");
  const pauseLabel = play.querySelector("[data-pause-label]");
  const offset = interactive.querySelector("[data-flyby-offset]");
  const earthDistance = interactive.querySelector("[data-flyby-earth]");
  const moonDistance = interactive.querySelector("[data-flyby-moon]");
  const equatorOffset = interactive.querySelector("[data-flyby-equator]");
  const outside = interactive.querySelector("[data-flyby-outside]");
  const insideGeo = interactive.querySelector("[data-flyby-inside-geo]");
  const outsideGeo = interactive.querySelector("[data-flyby-outside-geo]");
  const language = document.querySelector("#lang");
  const views = {
    near: {span: 52000, bar: 20000},
    orbits: {span: 115000, bar: 50000},
    moon: {span: 455000, bar: 100000},
  };
  const earthColor = "#2f5c80";
  const apophisColor = "#a34722";
  const moonColor = "#586579";
  const orbitColors = {leo: "#2f747f", gps: "#3d677e", geo: "#6a588d"};

  function circle(x, y, radius) {
    context.beginPath();
    context.arc(x, y, radius, 0, Math.PI * 2);
  }

  function marker([x, y], radius, color) {
    circle(x, y, radius);
    context.fillStyle = color;
    context.fill();
    context.lineWidth = 1.5;
    context.strokeStyle = "#fff";
    context.stroke();
  }

  function path(points, color, width, front) {
    context.beginPath();
    let connected = false;
    for (let i = 1; i < points.length; i++) {
      const [x0, y0, depth0] = points[i - 1];
      const [x1, y1, depth1] = points[i];
      if ((depth0 + depth1 >= 0) === front) {
        if (!connected) context.moveTo(x0, y0);
        context.lineTo(x1, y1);
        connected = true;
      } else {
        connected = false;
      }
    }
    context.lineWidth = width;
    context.strokeStyle = color;
    context.stroke();
  }

  function orbitPoints({radius_km: radius, u, v}) {
    return Array.from({length: 97}, (_, index) => {
      const angle = index * Math.PI / 48;
      const a = radius * Math.cos(angle), b = radius * Math.sin(angle);
      return u.map((component, axis) => component * a + v[axis] * b);
    });
  }

  function init(data) {
    const {samples, reference_orbits: references, lunar_arc: lunarArc,
      earth_reference_radius_km: earthRadius} = data;
    if (!Array.isArray(samples) || samples.length < 2 || !Number.isFinite(earthRadius) ||
        samples.some(row => row.length !== 7 || !row.every(Number.isFinite))) return;

    const geo = references.find(reference => reference.family === "geo");
    const {u, v} = geo;
    const equatorNormal = [
      u[1] * v[2] - u[2] * v[1],
      u[2] * v[0] - u[0] * v[2],
      u[0] * v[1] - u[1] * v[0],
    ];
    const orbitTracks = references.map(reference => ({
      points: orbitPoints(reference), family: reference.family,
    }));
    const first = samples[0][0];
    const last = samples.at(-1)[0];
    const step = samples[1][0] - first;
    time.min = first;
    time.max = last;
    const track = samples.map(row => row.slice(1, 4));
    let minute = Number(time.value);
    let frame = null;
    let previousFrame = null;
    let restart = true;
    const defaultYaw = -.15, defaultPitch = .27;
    let yaw = defaultYaw, pitch = defaultPitch;
    let pointer = null;

    function draw() {
      const fraction = (minute - first) / step;
      const index = Math.floor(fraction);
      const start = samples[index];
      const end = samples[Math.min(index + 1, samples.length - 1)];
      const coordinates = start.slice(1).map((value, axis) => value + (end[axis + 1] - value) * (fraction - index));
      const asteroid = coordinates.slice(0, 3), moon = coordinates.slice(3);
      const lang = document.documentElement.lang;
      const numbers = new Intl.NumberFormat(lang, {maximumFractionDigits: 0});
      const signed = new Intl.NumberFormat(lang, {signDisplay: "exceptZero", maximumFractionDigits: 0});
      const useMinus = value => signed.format(value).replace("-", "\u2212");
      time.value = Math.round(minute);
      offset.textContent = useMinus(Math.round(minute)) + "\u00a0min";
      time.setAttribute("aria-valuetext", offset.textContent);
      const distance = Math.hypot(...asteroid);
      insideGeo.hidden = distance >= geo.radius_km;
      outsideGeo.hidden = !insideGeo.hidden;
      earthDistance.textContent = numbers.format(distance) + "\u00a0km";
      moonDistance.textContent = numbers.format(Math.hypot(...asteroid.map((value, axis) => value - moon[axis]))) + "\u00a0km";
      equatorOffset.textContent = useMinus(asteroid.reduce((sum, value, axis) => sum + value * equatorNormal[axis], 0)) + "\u00a0km";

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
      const scale = Math.min(width, height) / (2 * view.span);
      const cx = width / 2, cy = height / 2;
      const flat = mode.value === "2d";
      const cosYaw = flat ? 1 : Math.cos(yaw), sinYaw = flat ? 0 : Math.sin(yaw);
      const cosPitch = flat ? 1 : Math.cos(pitch), sinPitch = flat ? 0 : Math.sin(pitch);
      const project = ([x, y, z]) => {
        const horizontal = x * cosYaw + z * sinYaw;
        const depth = z * cosYaw - x * sinYaw;
        return [cx + scale * horizontal, cy - scale * (y * cosPitch - depth * sinPitch),
          depth * cosPitch + y * sinPitch];
      };

      const lines = orbitTracks.map(({points, family}) => ({
        points: points.map(project), color: orbitColors[family], width: family === "gps" ? .8 : 1.5,
      }));
      if (zoom.value === "moon") lines.unshift({points: lunarArc.xyz_km.map(project), color: moonColor, width: 1.25});
      lines.push({points: track.map(project), color: "#b48675", width: 1.4});
      lines.push({points: [...track.slice(0, index + 1), asteroid].map(project), color: apophisColor, width: 2.2});
      const asteroidMark = project(asteroid), moonMark = project(moon);
      const marks = [
        {point: moonMark, radius: Math.max(4, 1737.4 * scale), color: moonColor},
        {point: asteroidMark, radius: 5, color: apophisColor},
      ];

      function layer(front) {
        context.globalAlpha = front ? 1 : .45;
        for (const line of lines) path(line.points, line.color, line.width, front);
        context.globalAlpha = 1;
        for (const entry of marks) {
          if ((entry.point[2] >= 0) === front) marker(entry.point, entry.radius, entry.color);
        }
      }

      layer(false);
      const radius = earthRadius * scale;
      circle(cx, cy, radius);
      const shading = context.createRadialGradient(cx - radius * .3, cy - radius * .4, 0, cx, cy, radius);
      shading.addColorStop(0, "#5489ae");
      shading.addColorStop(1, earthColor);
      context.fillStyle = shading;
      context.fill();
      layer(true);

      if (zoom.value === "moon") {
        context.font = "13px system-ui, sans-serif";
        context.fillStyle = moonColor;
        context.textAlign = moonMark[0] > width - 65 ? "right" : "left";
        const labelY = moonMark[1] < 30 ? moonMark[1] + 20 : moonMark[1] - 11;
        context.fillText(interactive.querySelector(".guide-moon").textContent, moonMark[0], labelY);
        context.textAlign = "left";
      }
      const [ax, ay] = asteroidMark;
      outside.hidden = ax >= 0 && ax <= width && ay >= 0 && ay <= height;
      const barX = 14, barY = height - 19, barWidth = view.bar * scale;
      context.fillStyle = "#385067";
      context.fillRect(barX, barY, barWidth, 2);
      context.fillRect(barX, barY - 3, 1, 7);
      context.fillRect(barX + barWidth, barY - 3, 1, 7);
      context.font = "12px system-ui, sans-serif";
      context.fillText(numbers.format(view.bar) + " km", barX, barY - 8);
    }

    function pause() {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      previousFrame = null;
      playLabel.hidden = false;
      pauseLabel.hidden = true;
    }

    function tick(timestamp) {
      if (previousFrame !== null) {
        minute = Math.min(last, minute + (timestamp - previousFrame) / 1000 * 20 * Number(speed.value));
      }
      previousFrame = timestamp;
      draw();
      if (minute === last) pause();
      else frame = requestAnimationFrame(tick);
    }

    function rotate(dx, dy) {
      yaw += dx;
      pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch + dy));
      draw();
    }

    play.addEventListener("click", () => {
      if (frame !== null) {
        pause();
        return;
      }
      if (restart || minute >= last) minute = first;
      restart = false;
      playLabel.hidden = true;
      pauseLabel.hidden = false;
      draw();
      frame = requestAnimationFrame(tick);
    });
    time.addEventListener("input", () => {
      pause();
      restart = false;
      minute = Number(time.value);
      draw();
    });
    zoom.addEventListener("change", draw);
    mode.addEventListener("change", () => {
      canvas.dataset.mode = mode.value;
      interactive.querySelector(".flyby-camera").hidden = mode.value === "2d";
      draw();
    });
    language.addEventListener("change", draw);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) pause();
    });
    interactive.querySelector("[data-flyby-reset]").addEventListener("click", () => {
      pause();
      restart = true;
      minute = 0;
      draw();
    });
    interactive.querySelector("[data-flyby-camera]").addEventListener("click", () => {
      yaw = defaultYaw;
      pitch = defaultPitch;
      draw();
    });
    canvas.addEventListener("pointerdown", event => {
      if (mode.value === "2d" || !event.isPrimary || event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      pointer = [event.clientX, event.clientY];
    });
    canvas.addEventListener("pointermove", event => {
      if (!pointer || !canvas.hasPointerCapture(event.pointerId)) return;
      const [x, y] = pointer;
      pointer = [event.clientX, event.clientY];
      rotate((event.clientX - x) * .012, (event.clientY - y) * .012);
    });
    canvas.addEventListener("lostpointercapture", () => {
      pointer = null;
    });
    canvas.addEventListener("keydown", event => {
      const directions = {ArrowLeft: [-.13, 0], ArrowRight: [.13, 0],
        ArrowUp: [0, -.13], ArrowDown: [0, .13]};
      const angles = directions[event.key];
      if (!angles || mode.value === "2d") return;
      event.preventDefault();
      rotate(...angles);
    });
    interactive.hidden = false;
    staticFigure.hidden = true;
    draw();
    new ResizeObserver(draw).observe(canvas);
  }

  fetch("data/apophis-orbit-scales/ephemeris.json?v=2").then(response => {
    if (!response.ok) throw new Error("Cannot load flyby samples");
    return response.json();
  }).then(init).catch(() => {
    interactive.hidden = true;
    staticFigure.hidden = false;
  });
})();
