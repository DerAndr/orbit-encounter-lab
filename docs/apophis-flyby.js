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
    globe: {span: 9700, bar: 2000},
    near: {span: 52000, bar: 20000},
    orbits: {span: 115000, bar: 50000},
    moon: {span: 455000, bar: 100000},
  };
  const earthColor = "#2f5c80";
  const apophisColor = "#c7430a";
  const moonColor = "#586579";
  const orbitColors = {leo: "#007d63", gps: "#4877a6", geo: "#783fb2"};
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
  ];
  const unit = a => a.map(x => x / Math.hypot(...a));
  const flybyAxes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

  // Rotate about the screen axes. Rebuild an orthonormal frame after each drag.
  function turn([right, up, depth], dx, dy) {
    const angle = Math.hypot(dx, dy);
    if (!angle) return [right, up, depth];
    const a = dx / angle, b = dy / angle;
    const delta = depth.map((d, i) => Math.sin(angle) * d +
      (Math.cos(angle) - 1) * (a * right[i] + b * up[i]));
    const r = unit(right.map((x, i) => x + a * delta[i]));
    const n = unit(cross(r, up.map((x, i) => x + b * delta[i])));
    return [r, cross(n, r), n];
  }

  // GMST in the mean equator of date. UT1 is estimated for this future encounter.
  function greenwichAngle(jdTdb) {
    const days = jdTdb - 2451545;
    const t = days / 36525;
    const turns = .779057273264 + 1.00273781191135448 * (days - 69.184 / 86400);
    const arcsec = .014506 + t * (4612.156534 + t * (1.3915817 +
      t * (-.00000044 + t * (-.000029956 - .0000000368 * t))));
    return 2 * Math.PI * (turns % 1 + arcsec / 1296000);
  }

  // Four consecutive, uniformly spaced samples, including one-sided endpoint stencils.
  function position(samples, fraction) {
    if (Number.isInteger(fraction)) return samples[fraction].slice(1);
    const i = Math.max(0, Math.min(samples.length - 4, Math.floor(fraction) - 1));
    const f = fraction - i;
    const w = [-(f - 1) * (f - 2) * (f - 3) / 6, f * (f - 2) * (f - 3) / 2,
      -f * (f - 1) * (f - 3) / 2, f * (f - 1) * (f - 2) / 6];
    return samples[i].slice(1).map((_, axis) =>
      w.reduce((sum, weight, j) => sum + weight * samples[i + j][axis + 1], 0));
  }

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

  function path(points, color, width, front, guide) {
    context.beginPath();
    let connected = false;
    for (let i = 1; i < points.length; i++) {
      const [x0, y0, depth0] = points[i - 1];
      const [x1, y1, depth1] = points[i];
      const start = (depth0 >= 0) === front, end = (depth1 >= 0) === front;
      if (start && !connected) context.moveTo(x0, y0);
      if (start !== end) {
        const f = depth0 / (depth0 - depth1);
        const x = x0 + (x1 - x0) * f, y = y0 + (y1 - y0) * f;
        if (start) context.lineTo(x, y);
        else context.moveTo(x, y);
      }
      if (end) context.lineTo(x1, y1);
      connected = end;
    }
    context.setLineDash(guide && !front ? [4, 4] : []);
    if (front && width >= 1.5) {
      context.lineWidth = width + 1.6;
      context.strokeStyle = "#fff";
      context.stroke();
    }
    context.lineWidth = width;
    context.strokeStyle = color;
    context.stroke();
    context.setLineDash([]);
  }

  function orbitPoints({radius_km: radius, u, v}) {
    return Array.from({length: 361}, (_, index) => {
      const angle = index * Math.PI / 180;
      const a = radius * Math.cos(angle), b = radius * Math.sin(angle);
      return u.map((component, axis) => component * a + v[axis] * b);
    });
  }

  function init(data) {
    const {samples, reference_orbits: references, lunar_arc: lunarArc,
      earth_reference_radius_km: earthRadius} = data;
    if (!Array.isArray(samples) || samples.length < 4 || !Number.isFinite(earthRadius) ||
        samples.some(row => row.length !== 7 || !row.every(Number.isFinite))) return;

    const geo = references.find(reference => reference.family === "geo");
    const {u, v} = geo;
    const equatorNormal = unit(cross(u, v));
    const equator = [u, v, equatorNormal];
    const texture = window.orbitEarthMap?.("data/apophis-orbit-scales/blue-marble-april.webp", draw);
    const layers = Array.from(interactive.querySelectorAll("[data-orbit]"));
    const enabled = family => layers.find(item => item.dataset.orbit === family).checked;
    const orbitTracks = references.map(reference => ({
      points: orbitPoints(reference), family: reference.family,
    }));
    const first = samples[0][0];
    const last = samples.at(-1)[0];
    const step = samples[1][0] - first;
    time.min = first;
    time.max = last;
    if (step <= 0 || samples.some((row, i) => row[0] !== first + step * i)) return;
    const track = Array.from({length: last - first + 1}, (_, i) => position(samples, i / step).slice(0, 3));
    const lunarTime = i => (lunarArc.first_day_from_closest_tdb + i * lunarArc.step_days) * 1440;
    const moonTrack = [...lunarArc.xyz_km.filter((_, i) => lunarTime(i) < first),
      ...samples.map(row => row.slice(4)), ...lunarArc.xyz_km.filter((_, i) => lunarTime(i) > last)];
    let minute = Number(time.value);
    let frame = null;
    let previousFrame = null;
    let restart = true;
    const initial = turn(flybyAxes, -.15, -.27);
    let camera = initial;
    let followEquator = false;
    const sideButton = interactive.querySelector("[data-flyby-side]");
    const poleButton = interactive.querySelector("[data-flyby-pole]");
    const pointers = new Map();

    function draw() {
      const fraction = (minute - first) / step;
      const coordinates = position(samples, fraction);
      const asteroid = coordinates.slice(0, 3), moon = coordinates.slice(3);
      const lang = document.documentElement.lang;
      const numbers = new Intl.NumberFormat(lang, {maximumFractionDigits: 0});
      const signed = new Intl.NumberFormat(lang, {signDisplay: "exceptZero", maximumFractionDigits: 0});
      const useMinus = value => signed.format(value).replace("-", "\u2212");
      time.value = Math.round(minute);
      offset.textContent = useMinus(Math.round(minute)) + "\u00a0min";
      time.setAttribute("aria-valuetext", offset.textContent);
      const distance = Math.hypot(...asteroid);
      const jd = data.closest_jd_tdb + minute / 1440;
      const timestamp = new Date(Math.round((jd - 2440587.5) * 86400) * 1000).toISOString();
      interactive.querySelector("[data-flyby-epoch]").textContent = timestamp.slice(0, 19).replace("T", " ") + " TDB";
      const heightKm = dot(asteroid, equatorNormal);
      const radialKm = Math.hypot(dot(asteroid, u), dot(asteroid, v));
      const gap = Math.hypot(heightKm, radialKm - geo.radius_km);
      interactive.querySelector("[data-flyby-gap]").textContent = numbers.format(gap) + "\u00a0km";
      insideGeo.hidden = distance >= geo.radius_km;
      outsideGeo.hidden = !insideGeo.hidden;
      earthDistance.textContent = numbers.format(distance) + "\u00a0km";
      moonDistance.textContent = numbers.format(Math.hypot(...asteroid.map((value, axis) => value - moon[axis]))) + "\u00a0km";
      equatorOffset.textContent = useMinus(heightKm) + "\u00a0km";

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
      if (followEquator) {
        const normal = unit(cross(asteroid, equatorNormal));
        camera = [cross(equatorNormal, normal), equatorNormal, normal];
      }
      const axes = flat ? flybyAxes : camera;
      const project = p => {
        const depth = dot(p, axes[2]);
        // Avoid alternating front and back strokes from roundoff in the pole view.
        return [cx + scale * dot(p, axes[0]), cy - scale * dot(p, axes[1]),
          Math.abs(depth) < 1e-6 ? 0 : depth];
      };
      const lines = orbitTracks.filter(({family}) => enabled(family)).map(({points, family}) => ({
        points: points.map(project), color: orbitColors[family], width: family === "gps" ? 1 : 1.8, guide: true,
      }));
      if (zoom.value === "moon") lines.unshift({points: moonTrack.map(project), color: moonColor, width: 1.25});
      const index = Math.floor(minute - first);
      lines.push({points: [asteroid, ...track.slice(index + 1)].map(project), color: "#b48675", width: 1.6});
      lines.push({points: [...track.slice(0, index + 1), asteroid].map(project), color: apophisColor, width: 2.4});
      const asteroidMark = project(asteroid), moonMark = project(moon);
      const radius = earthRadius * scale;
      const hidden = ([x, y, depth]) => depth < 0 && Math.hypot(x - cx, y - cy) < radius;
      const [ax, ay] = asteroidMark;
      outside.hidden = ax >= 0 && ax <= width && ay >= 0 && ay <= height;
      interactive.querySelector("[data-flyby-hidden]").hidden = !hidden(asteroidMark);
      // In the edge-on preset both ends of this perpendicular lie in the image plane.
      const measure = !flat && followEquator && enabled("geo") && outside.hidden && zoom.value !== "moon";
      interactive.querySelector("[data-flyby-measure]").hidden = !measure;
      if (measure) {
        const nearest = asteroid.map((x, i) => (x - heightKm * equatorNormal[i]) * geo.radius_km / radialKm);
        const target = project(nearest);
        lines.push({points: [[ax, ay, 0], [target[0], target[1], 0]], color: "#364357", width: 1.5});
      }
      const marks = [
        {point: moonMark, radius: Math.max(4, 1737.4 * scale), color: moonColor},
        {point: asteroidMark, radius: 5, color: apophisColor},
      ];

      function layer(front) {
        context.globalAlpha = front ? 1 : .45;
        for (const line of lines) path(line.points, line.color, line.width, front, line.guide);
        context.globalAlpha = 1;
        for (const entry of marks) {
          if ((entry.point[2] >= 0) === front) marker(entry.point, entry.radius, entry.color);
        }
      }

      layer(false);
      circle(cx, cy, radius);
      context.fillStyle = earthColor;
      context.fill();
      const disk = texture?.(Math.min(640, Math.ceil(2 * radius * density)),
        axes.map(axis => equator.map(basis => dot(axis, basis))), greenwichAngle(jd));
      interactive.querySelector("[data-flyby-credit]").hidden = !disk;
      if (disk) {
        context.drawImage(disk, cx - radius, cy - radius, 2 * radius, 2 * radius);
        const rim = context.createRadialGradient(cx, cy, radius * .75, cx, cy, radius);
        rim.addColorStop(0, "rgba(45, 122, 200, 0)");
        rim.addColorStop(1, "rgba(151, 206, 253, .48)");
        context.fillStyle = rim;
        context.fill();
      }
      layer(true);

      if (outside.hidden && !hidden(asteroidMark)) {
        const label = interactive.querySelector(".guide-asteroid").textContent;
        context.font = "600 13px system-ui, sans-serif";
        const x = Math.max(5, Math.min(ax + 9, width - context.measureText(label).width - 5));
        const y = ay < 26 ? ay + 21 : ay - 10;
        context.lineWidth = 3;
        context.strokeStyle = "#fff";
        context.strokeText(label, x, y);
        context.fillStyle = "#943207";
        context.fillText(label, x, y);
      }
      if (zoom.value === "moon" && !hidden(moonMark)) {
        context.font = "13px system-ui, sans-serif";
        context.fillStyle = moonColor;
        context.textAlign = moonMark[0] > width - 65 ? "right" : "left";
        const labelY = moonMark[1] < 30 ? moonMark[1] + 20 : moonMark[1] - 11;
        context.fillText(interactive.querySelector(".guide-moon").textContent, moonMark[0], labelY);
        context.textAlign = "left";
      }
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
      setCamera(turn(camera, dx, dy));
    }

    function changeScale(direction) {
      const i = zoom.selectedIndex + direction;
      if (i < 0 || i >= zoom.options.length) return;
      zoom.selectedIndex = i;
      draw();
    }

    play.addEventListener("click", () => {
      if (frame !== null) {
        pause();
        return;
      }
      if (restart || minute >= last) {
        minute = first;
        if (zoom.value === "near") zoom.value = "orbits";
      }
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
      pointers.clear();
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
    for (const layer of layers) layer.addEventListener("change", draw);
    function setCamera(axes, follow = false) {
      followEquator = follow;
      sideButton.setAttribute("aria-pressed", String(follow));
      poleButton.setAttribute("aria-pressed", String(axes === equator && !follow));
      camera = axes;
      draw();
    }
    interactive.querySelector("[data-flyby-camera]").addEventListener("click", () => setCamera(initial));
    poleButton.addEventListener("click", () => setCamera(camera === equator && !followEquator ? initial : equator));
    sideButton.addEventListener("click", () => {
      if (!followEquator) {
        if (zoom.value === "globe" || zoom.value === "moon" || !outside.hidden) zoom.value = "orbits";
        layers.find(item => item.dataset.orbit === "geo").checked = true;
      }
      setCamera(initial, !followEquator);
    });
    let pinch = 0;
    function separation() {
      const [[x, y], [a, b]] = pointers.values();
      return Math.hypot(a - x, b - y);
    }
    canvas.addEventListener("pointerdown", event => {
      if (mode.value === "2d" || event.button !== 0 || pointers.size >= 2) return;
      canvas.setPointerCapture(event.pointerId);
      pointers.set(event.pointerId, [event.clientX, event.clientY]);
      if (pointers.size === 2) pinch = separation();
    });
    canvas.addEventListener("pointermove", event => {
      if (!pointers.has(event.pointerId)) return;
      const [x, y] = pointers.get(event.pointerId);
      pointers.set(event.pointerId, [event.clientX, event.clientY]);
      if (pointers.size === 2) {
        const next = separation();
        if (next > pinch * 1.35 || next < pinch / 1.35) {
          changeScale(next > pinch ? -1 : 1);
          pinch = next;
        }
        return;
      }
      const rate = Math.PI / Math.min(canvas.clientWidth, canvas.clientHeight);
      rotate((event.clientX - x) * rate, (y - event.clientY) * rate);
    });
    for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
      canvas.addEventListener(name, event => pointers.delete(event.pointerId));
    }
    canvas.addEventListener("keydown", event => {
      if (mode.value === "2d") return;
      const step = event.shiftKey ? .03 : .15;
      const directions = {ArrowLeft: [-step, 0], ArrowRight: [step, 0],
        ArrowUp: [0, step], ArrowDown: [0, -step]};
      if (directions[event.key]) rotate(...directions[event.key]);
      else if (event.key === "Home") setCamera(initial);
      else if (event.key === "+" || event.key === "=") changeScale(-1);
      else if (event.key === "-") changeScale(1);
      else return;
      event.preventDefault();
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
