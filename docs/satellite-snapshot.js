(() => {
  const section = document.querySelector("#satellite-snapshot");
  const viewer = section.querySelector("[data-sat-snapshot]");
  const readout = section.querySelector("[data-sat-readouts]");
  const canvas = viewer.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const filter = viewer.querySelector("#sat-snapshot-group");
  const mode = viewer.querySelector("#sat-snapshot-mode");
  const picker = viewer.querySelector("#sat-snapshot-object");
  const camera = viewer.querySelector("[data-sat-camera]");
  const coordinate = readout.querySelector("[data-sat-coordinates]");
  const distance = readout.querySelector("[data-sat-distance]");
  const names = section.querySelectorAll("[data-sat-name]");
  const hiddenNotice = viewer.querySelector("[data-sat-hidden]");
  const dashes = viewer.querySelector("[data-sat-dashes]");
  const inclination = readout.querySelector("[data-sat-inclination]");
  const epoch = readout.querySelector("[data-sat-epoch]");
  const earthRadius = 6378.1363;
  const initialYaw = .34, initialPitch = -1.07;
  let yaw = initialYaw, pitch = initialPitch;
  let pointer = null;

  // GMST 1982, with UTC as a display approximation to UT1.
  function greenwichAngle(timestamp) {
    const days = (Date.parse(timestamp) - Date.UTC(2000, 0, 1, 12)) / 86400000;
    const t = days / 36525;
    const degrees = 280.460618375 + 360.9856473662862 * days +
      (.000387933 - t / 38710000) * t * t;
    return (degrees % 360) * Math.PI / 180;
  }

  function earthMap(timestamp, redraw) {
    const greenwich = greenwichAngle(timestamp);
    const disk = document.createElement("canvas");
    const surface = disk.getContext("2d");
    let map, frame, lastYaw, lastPitch;
    const image = new Image();
    image.onload = () => {
      const source = document.createElement("canvas");
      source.width = image.naturalWidth;
      source.height = image.naturalHeight;
      const pixels = source.getContext("2d");
      pixels.drawImage(image, 0, 0);
      map = pixels.getImageData(0, 0, source.width, source.height);
      redraw();
    };
    image.src = "data/satellite-snapshot/blue-marble-december.webp";

    return (size, cyaw, syaw, cpitch, spitch) => {
      if (!map) return null;
      if (frame && disk.width === size && lastYaw === yaw && lastPitch === pitch) return disk;
      if (!frame || disk.width !== size) {
        disk.width = disk.height = size;
        frame = surface.createImageData(size, size);
      }
      lastYaw = yaw;
      lastPitch = pitch;
      const {width, height, data} = map;
      const out = frame.data;
      for (let j = 0; j < size; j++) {
        const v = 1 - (2 * j + 1) / size;
        for (let i = 0; i < size; i++) {
          const u = (2 * i + 1) / size - 1;
          const depth2 = 1 - u * u - v * v;
          if (depth2 <= 0) continue;
          const depth = Math.sqrt(depth2);
          // Invert the same orthographic camera used for the satellite positions.
          const d = depth * cpitch - v * spitch;
          const x = u * cyaw - d * syaw;
          const y = v * cpitch + depth * spitch;
          const z = u * syaw + d * cyaw;
          const longitude = Math.atan2(y, x) - greenwich;
          const latitude = Math.asin(Math.max(-1, Math.min(1, z)));
          const col = Math.floor(width * (2.5 + longitude / (2 * Math.PI))) % width;
          const row = Math.min(height - 1, Math.floor(height * (.5 - latitude / Math.PI)));
          const src = 4 * (row * width + col);
          const dest = 4 * (j * size + i);
          out[dest] = data[src];
          out[dest + 1] = data[src + 1];
          out[dest + 2] = data[src + 2];
          out[dest + 3] = 255;
        }
      }
      surface.putImageData(frame, 0, 0);
      return disk;
    };
  }

  function init({satellites, epoch_utc: timestamp}) {
    if (!Array.isArray(satellites) || !satellites.length) return;
    if (Date.parse(timestamp) !== Date.parse(section.querySelector("time").dateTime)) return;

    const legend = viewer.querySelector(".sat-legend");
    const colors = Object.fromEntries(Array.from(legend.children, item => [
      item.dataset.group, getComputedStyle(item).getPropertyValue("--guide").trim(),
    ]));
    let group = [];
    const texture = earthMap(timestamp, () => draw());

    function draw(reveal = false) {
      const current = group.find(sat => String(sat.id) === picker.value);
      if (!current) return;
      const number = new Intl.NumberFormat(document.documentElement.lang, {maximumFractionDigits: 1});
      distance.textContent = number.format(Math.hypot(...current.xyz_km));
      coordinate.textContent = current.xyz_km.map((value, i) => ["X", "Y", "Z"][i] + " " + number.format(value).replace("-", "\u2212")).join(" / ");
      inclination.textContent = number.format(current.inclination_deg) + "\u00b0";
      epoch.dateTime = current.element_epoch_utc;
      epoch.textContent = current.element_epoch_utc.slice(0, 19).replace("T", " ");

      const {width, height} = canvas.getBoundingClientRect();
      if (!width || !height) return;
      const density = window.devicePixelRatio || 1;
      const pixelsX = Math.round(width * density), pixelsY = Math.round(height * density);
      if (canvas.width !== pixelsX) canvas.width = pixelsX;
      if (canvas.height !== pixelsY) canvas.height = pixelsY;
      ctx.setTransform(pixelsX / width, 0, 0, pixelsY / height, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const extent = Math.max(earthRadius, ...group.map(sat => Math.hypot(...sat.xyz_km)),
        ...current.orbit_xyz_km.map(point => Math.hypot(...point)));
      const scale = Math.min(width, height) * .43 / extent;
      const cx = width / 2, cy = height / 2;
      const flat = mode.value === "2d";
      dashes.hidden = flat;
      const cyaw = Math.cos(flat ? 0 : yaw), syaw = Math.sin(flat ? 0 : yaw);
      const cpitch = Math.cos(flat ? 0 : pitch), spitch = Math.sin(flat ? 0 : pitch);
      const project = ([x, y, z]) => {
        const depth = z * cyaw - x * syaw;
        return [cx + (x * cyaw + z * syaw) * scale, cy - (y * cpitch - depth * spitch) * scale,
          depth * cpitch + y * spitch];
      };

      const selected = project(current.xyz_km);
      const radius = earthRadius * scale;
      const obscured = !flat && selected[2] < 0 && Math.hypot(selected[0] - cx, selected[1] - cy) < radius;
      if (obscured && reveal) {
        // View from the opposite side on selection. Manual rotation stays unrestricted.
        yaw += Math.PI;
        pitch = -pitch;
        return draw();
      }
      hiddenNotice.hidden = !obscured;

      function dot(x, y, radius, color) {
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, 2 * Math.PI);
        ctx.fillStyle = color;
        ctx.fill();
      }

      const path = current.orbit_xyz_km.map(project);
      const dots = group.filter(sat => sat !== current).map(sat => ({point: project(sat.xyz_km), sat}));
      // Draw the selection last within its depth layer, keeping Earth's occlusion.
      dots.push({point: selected, sat: current});
      function layer(front) {
        ctx.beginPath();
        let connected = false;
        for (let i = 1; i < path.length; i++) {
          const [a, b] = [path[i - 1], path[i]];
          if ((flat || a[2] + b[2] >= 0) !== front) {
            connected = false;
            continue;
          }
          if (!connected) ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
          connected = true;
        }
        ctx.lineJoin = "round";
        ctx.setLineDash(front ? [] : [5, 4]);
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 4;
        ctx.stroke();
        ctx.strokeStyle = colors[current.group];
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.setLineDash([]);
        for (const {point: [x, y, z], sat} of dots) {
          if ((flat || z >= 0) !== front) continue;
          if (sat === current) {
            dot(x, y, 8, "#fff");
            dot(x, y, 6.5, "#101d33");
            dot(x, y, 4.5, "#ffda37");
          } else {
            dot(x, y, 3.9, "#fff");
            dot(x, y, 2.8, colors[sat.group]);
          }
        }
      }

      layer(false);
      dot(cx, cy, radius, flat ? "#c6ddf1" : "#214767");
      const disk = !flat && texture(Math.min(800, Math.ceil(2 * radius * density)), cyaw, syaw, cpitch, spitch);
      if (disk) {
        ctx.drawImage(disk, cx - radius, cy - radius, 2 * radius, 2 * radius);
        const rim = ctx.createRadialGradient(cx, cy, radius * .72, cx, cy, radius);
        rim.addColorStop(0, "rgba(80, 161, 231, 0)");
        rim.addColorStop(.85, "rgba(80, 161, 231, .13)");
        rim.addColorStop(1, "rgba(157, 209, 250, .55)");
        dot(cx, cy, radius, rim);
      }
      viewer.querySelector("[data-sat-credit]").hidden = !disk;
      layer(true);

      const bar = extent < 11000 ? 2000 : 10000;
      ctx.fillStyle = "#385067";
      ctx.fillRect(14, height - 19, bar * scale, 2);
      ctx.font = "12px system-ui, sans-serif";
      ctx.fillText(number.format(bar) + " km", 14, height - 26);
    }

    function chooseSatellite() {
      const current = group[picker.selectedIndex];
      if (!current) return;
      for (const label of names) label.textContent = current.name;
      viewer.style.setProperty("--track-color", colors[current.group]);
      draw(true);
    }

    function chooseGroup() {
      group = satellites.filter(sat => filter.value === "all" || filter.value === sat.group);
      const names = group.map(sat => new Option(sat.name + " (" + sat.id + ")", String(sat.id)));
      picker.replaceChildren(...names);
      for (const item of legend.children) {
        item.hidden = filter.value !== "all" && item.dataset.group !== filter.value;
      }
      chooseSatellite();
    }

    function rotate(dx, dy) {
      yaw += dx;
      pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch + dy));
      draw();
    }

    filter.addEventListener("change", chooseGroup);
    picker.addEventListener("change", chooseSatellite);
    document.querySelector("#lang").addEventListener("change", () => draw());
    mode.addEventListener("change", () => {
      canvas.dataset.mode = mode.value;
      camera.hidden = mode.value === "2d";
      draw(true);
    });
    camera.querySelector("button").addEventListener("click", () => {
      yaw = initialYaw;
      pitch = initialPitch;
      draw(true);
    });
    canvas.addEventListener("pointerdown", event => {
      if (mode.value !== "3d" || !event.isPrimary || event.button !== 0) return;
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
      if (mode.value !== "3d" || !directions[event.key]) return;
      event.preventDefault();
      rotate(...directions[event.key]);
    });

    viewer.hidden = false;
    readout.hidden = false;
    chooseGroup();
    new ResizeObserver(() => draw()).observe(canvas);
  }

  function loadSnapshot() {
    fetch("data/satellite-snapshot/snapshot.json").then(response => {
      if (!response.ok) throw new Error("Cannot load the archived snapshot");
      return response.json();
    }).then(init).catch(() => {
      viewer.hidden = true;
      readout.hidden = true;
    });
  }

  // On reload the browser can restore a scroll position below the collapsed viewer.
  if (location.hash === "#" + section.id) {
    loadSnapshot();
    // The flyby above can replace its static figure after the browser jumps to the anchor.
    const align = () => {
      if (location.hash === "#" + section.id) section.scrollIntoView();
    };
    window.addEventListener("load", () => requestAnimationFrame(align), {once: true});
    const flyby = document.querySelector("[data-flyby-interactive]");
    if (flyby?.hidden) {
      const ready = new MutationObserver(() => {
        ready.disconnect();
        requestAnimationFrame(align);
      });
      ready.observe(flyby, {attributes: true, attributeFilter: ["hidden"]});
    }
  } else {
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      observer.disconnect();
      loadSnapshot();
    }, {rootMargin: "400px"});
    observer.observe(section);
  }
})();
