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
  const inclination = readout.querySelector("[data-sat-inclination]");
  const epoch = readout.querySelector("[data-sat-epoch]");
  const colors = {
    starlink: "#286b7c", "gps-ops": "#684a90", "glo-ops": "#9d3e2e",
    galileo: "#256748", stations: "#975016", geo: "#586579",
  };
  const earthRadius = 6378.1363;
  const initialYaw = -.37, initialPitch = .62;
  let yaw = initialYaw, pitch = initialPitch;
  let pointer = null;

  function init({satellites, epoch_utc: timestamp}) {
    if (!Array.isArray(satellites) || !satellites.length) return;
    if (Date.parse(timestamp) !== Date.parse(section.querySelector("time").dateTime)) return;

    const legend = viewer.querySelector(".sat-legend");
    let group = [];

    function draw() {
      const current = group.find(sat => String(sat.id) === picker.value);
      if (!current) return;
      const number = new Intl.NumberFormat(document.documentElement.lang, {maximumFractionDigits: 1});
      coordinate.textContent = current.xyz_km.map((value, i) => ["X", "Y", "Z"][i] + " " + number.format(value)).join(" / ");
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
      const cyaw = Math.cos(flat ? 0 : yaw), syaw = Math.sin(flat ? 0 : yaw);
      const cpitch = Math.cos(flat ? 0 : pitch), spitch = Math.sin(flat ? 0 : pitch);
      const project = ([x, y, z]) => {
        const depth = z * cyaw - x * syaw;
        return [cx + (x * cyaw + z * syaw) * scale, cy - (y * cpitch - depth * spitch) * scale,
          depth * cpitch + y * spitch];
      };

      function dot(x, y, radius, color) {
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, 2 * Math.PI);
        ctx.fillStyle = color;
        ctx.fill();
      }

      const path = current.orbit_xyz_km.map(project);
      const dots = group.map(sat => ({point: project(sat.xyz_km), sat}));
      function layer(front) {
        ctx.beginPath();
        for (let i = 1; i < path.length; i++) {
          const [a, b] = [path[i - 1], path[i]];
          if ((flat || a[2] + b[2] >= 0) !== front) continue;
          ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
        }
        ctx.strokeStyle = colors[current.group];
        ctx.lineWidth = 1.65;
        ctx.globalAlpha = front ? .9 : .4;
        ctx.stroke();
        ctx.globalAlpha = front ? 1 : .65;
        for (const {point: [x, y, z], sat} of dots) {
          if ((flat || z >= 0) !== front) continue;
          if (sat === current) dot(x, y, 6, "#fff");
          dot(x, y, sat === current ? 4.5 : 2.45, colors[sat.group]);
        }
        ctx.globalAlpha = 1;
      }

      layer(false);
      dot(cx, cy, earthRadius * scale, flat ? "#d4e5f1" : "#345e7e");
      layer(true);

      const bar = extent < 11000 ? 2000 : 10000;
      ctx.fillStyle = "#385067";
      ctx.fillRect(14, height - 19, bar * scale, 2);
      ctx.font = "12px system-ui, sans-serif";
      ctx.fillText(number.format(bar) + " km", 14, height - 26);
    }

    function chooseGroup() {
      group = satellites.filter(sat => filter.value === "all" || filter.value === sat.group);
      const names = group.map(sat => new Option(sat.name + " (" + sat.id + ")", String(sat.id)));
      picker.replaceChildren(...names);
      for (const item of legend.children) {
        item.hidden = filter.value !== "all" && item.dataset.group !== filter.value;
      }
      draw();
    }

    function rotate(dx, dy) {
      yaw += dx;
      pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, pitch + dy));
      draw();
    }

    filter.addEventListener("change", chooseGroup);
    picker.addEventListener("change", draw);
    document.querySelector("#lang").addEventListener("change", draw);
    mode.addEventListener("change", () => {
      canvas.dataset.mode = mode.value;
      camera.hidden = mode.value === "2d";
      draw();
    });
    camera.querySelector("button").addEventListener("click", () => {
      yaw = initialYaw;
      pitch = initialPitch;
      draw();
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
    new ResizeObserver(draw).observe(canvas);
  }

  const observer = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    observer.disconnect();
    fetch("data/satellite-snapshot/snapshot.json").then(response => {
      if (!response.ok) throw new Error("Cannot load the archived snapshot");
      return response.json();
    }).then(init).catch(() => {
      viewer.hidden = true;
      readout.hidden = true;
    });
  }, {rootMargin: "400px"});
  observer.observe(section);
})();
