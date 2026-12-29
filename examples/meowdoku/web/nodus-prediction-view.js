(() => {
  const regularShow = show;
  const option = new Option('Prediction loss', 'prediction');
  option.hidden = true;
  selV.add(option);
  const maps = document.getElementById('maps');
  const legend = document.getElementById('legend');
  const ns = 'http://www.w3.org/2000/svg';
  const key = (canvas, index) => `${canvas}:${index}`;
  let offeredGraph;

  function svgElement(name, attrs, text) {
    const element = document.createElementNS(ns, name);
    for (const [attribute, value] of Object.entries(attrs)) element.setAttribute(attribute, value);
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function draw(page) {
    stopEdges();
    const trace = page.prediction;
    const reference = new Map(trace.learned.map(([canvas, index]) => [key(canvas, index), page.canvases[canvas].tables[index]]));
    const errors = new Map(trace.edges.map(([canvas, index, error]) => [key(canvas, index), error]));
    const wireErrors = new Map(trace.wires || []);
    const edges = [];
    for (const canvas of page.canvases) {
      canvas.edges.forEach(([a, b], number) => {
        const from = key(canvas.id, a), to = key(canvas.id, b);
        if (reference.has(from) && reference.has(to)) edges.push([from, to, errors.get(key(canvas.id, number))]);
      });
    }

    for (const [a, begin, b, end, , , , index] of page.wires) {
      const from = key(a, begin), to = key(b, end);
      if (reference.has(from) && reference.has(to)) edges.push([from, to, wireErrors.get(index)]);
    }

    const pending = new Set(reference.keys());
    const levels = [];
    while (pending.size) {
      const ready = [...pending].filter(to => !edges.some(([from, target]) => target === to && pending.has(from)));
      if (!ready.length) { levels.push([...pending]); break; }
      ready.forEach(node => pending.delete(node));
      levels.push(ready);
    }

    const cellWidth = 208, cellHeight = 80, nodeWidth = 138;
    const height = Math.max(180, Math.max(...levels.map(level => level.length)) * cellHeight + 70);
    const width = Math.max(400, levels.length * cellWidth + 36);
    const svg = svgElement('svg', {width: '100%', height, viewBox: `0 0 ${width} ${height}`, role: 'img',
                                   'aria-label': 'Learned graph, colored by the latest measured prediction error'});
    const places = new Map();
    levels.forEach((level, i) => level.forEach((node, j) => places.set(node, [32 + i * cellWidth, 48 + j * cellHeight])));
    let maximum = 0;
    for (const [, , error] of edges) if (error !== undefined) maximum = Math.max(maximum, error);
    for (const [from, to, error] of edges) {
      const [x, y] = places.get(from), [u, v] = places.get(to);
      const color = error === undefined ? '#687780' : css(ramp(error / (maximum || 1), [[0, [80, 217, 224]], [.5, [255, 215, 109]], [1, [255, 82, 126]]]));
      const path = svgElement('path', {d: `M${x + nodeWidth},${y + 22} Q${(x + nodeWidth + u) / 2},${y + 22} ${u},${v + 22}`,
                                      fill: 'none', stroke: color, 'stroke-width': 4});
      svg.append(path, svgElement('text', {x: (x + nodeWidth + u) / 2, y: Math.max(y, v) + 40, 'text-anchor': 'middle',
                                           style: 'fill:#cbd8da'}, error === undefined ? 'Unmeasured' : error.toPrecision(4)));
    }
    for (const [address, table] of reference) {
      const [x, y] = places.get(address);
      svg.append(svgElement('rect', {x, y, width: nodeWidth, height: 44, rx: 6, fill: '#87f45c'}),
                 svgElement('text', {x: x + 9, y: y + 26, style: 'fill:#13251b'}, table.name));
    }
    maps.replaceChildren(svg);
    legend.textContent = `Sample ${trace.sample} · live absolute error · cyan to pink · maximum ${maximum.toPrecision(4)}`;
  }

  show = function () {
    const page = selected(selB.value);
    const hasReading = !!page?.prediction;
    option.hidden = !hasReading;
    if (hasReading && offeredGraph !== page.id) {
      offeredGraph = page.id;
      selV.value = option.value;
    }
    if (hasReading && selV.value === option.value) return draw(page);
    if (!hasReading && selV.value === option.value) selV.value = 'b';
    return regularShow();
  };
  [selA, selB, selV].forEach(select => { select.onchange = show; });
  window.onresize = show;
})();
