(() => {
  window.orbitEarthMap = function (url, redraw) {
    const disk = document.createElement("canvas");
    const surface = disk.getContext("2d");
    let map, frame, lastView;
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
    image.src = url;

    return (size, axes, greenwich) => {
      if (!map) return null;
      // Rows of axes are camera right, up and toward the viewer in equatorial coordinates.
      const key = [size, ...axes.flat(), greenwich].join(",");
      if (key === lastView) return disk;
      if (!frame || disk.width !== size) {
        disk.width = disk.height = size;
        frame = surface.createImageData(size, size);
      }
      lastView = key;
      const [[rx, ry, rz], [ux, uy, uz], [dx, dy, dz]] = axes;
      const {width, height, data} = map;
      const out = frame.data;
      for (let j = 0; j < size; j++) {
        const v = 1 - (2 * j + 1) / size;
        for (let i = 0; i < size; i++) {
          const u = (2 * i + 1) / size - 1;
          const depth2 = 1 - u * u - v * v;
          if (depth2 <= 0) continue;
          const depth = Math.sqrt(depth2);
          const x = u * rx + v * ux + depth * dx;
          const y = u * ry + v * uy + depth * dy;
          const z = u * rz + v * uz + depth * dz;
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
  };
})();
