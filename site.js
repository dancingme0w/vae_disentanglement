"use strict";

const sweep = window.ccvaeSweep;
const gridTarget = document.getElementById("interactive-grid");
const controls = document.getElementById("grid-controls");
const gridHeading = document.getElementById("results-axis-aligned-grid-heatmaps");

if (sweep && sweep.rows.length) {
  const labels = {
    mig_r: ["MIG-R", 3, 0, 0.7],
    mig: ["MIG", 3, 0, 0.7],
    reconstruction_nll: ["Reconstruction NLL", 2, 0, 260],
    tc: ["Total correlation", 3, -1, 1.21],
    log_aspect_ratio: ["Aspect-ratio R²", 3, 0, 1],
  };
  const tableData = new Map(sweep.rows.map(
    row => [[row.alpha, row.beta, row.gamma, row.seed].join("/"), row],
  ));
  gridTarget.hidden = false;
  for (const control of controls.querySelectorAll("select")) control.disabled = false;

  function element(tag, label) {
    const item = document.createElement(tag);
    if (label !== undefined) item.textContent = label;
    return item;
  }

  function render() {
    const alpha = document.getElementById("alpha").value;
    const seed = document.getElementById("seed").value;
    const metric = document.getElementById("metric").value;
    const [name, places, low, high] = labels[metric];
    const table = element("table");
    table.classList.add("metric-grid");
    table.append(element("caption", `${name} for α = ${alpha}, seed ${seed}`));
    const head = table.createTHead().insertRow();
    const axisHeader = element("th", "β ↓ · γ →");
    axisHeader.scope = "col";
    head.append(axisHeader);
    for (const gamma of sweep.gammas) {
      const col = element("th", gamma);
      col.scope = "col";
      head.append(col);
    }
    const body = table.createTBody();
    for (const beta of sweep.betas) {
      const tr = body.insertRow();
      const row = element("th", beta);
      row.scope = "row";
      tr.append(row);
      for (const gamma of sweep.gammas) {
        const entry = tableData.get([alpha, beta, gamma, seed].join("/"));
        const value = entry?.[metric];
        const box = tr.insertCell();
        if (!Number.isFinite(value)) {
          box.textContent = "—";
          box.setAttribute("aria-label", "Evaluation pending");
          continue;
        }
        box.textContent = value.toFixed(places).replace("-", "−");
        const scaled = metric === "tc" ? Math.log10(Math.max(value, 0.1)) : value;
        const fill = Math.max(0, Math.min(1, (scaled - low) / (high - low)));
        box.style.setProperty("--cell", `hsl(156 34% ${96 - 66 * fill}%)`);
        if (fill > 0.68) box.style.setProperty("--cell-ink", "#ffffff");
      }
    }
    const note = element("p", metric === "tc"
      ? "Darker cells hold higher values on a logarithmic color scale."
      : "Darker cells hold higher values.");
    note.classList.add("grid-legend");
    gridTarget.replaceChildren(table, note);
  }

  controls.addEventListener("change", () => {
    render();
    gridHeading.scrollIntoView({ block: "start" });
  });
  render();
}
