/*
 * The "compare your flight options" tool at the top of the page.
 * Loads docs/model.json, reads the options the visitor enters, and shows each
 * one's risk using docs/predict.js. Runs entirely in the browser.
 */
(function () {
  "use strict";
  const MAX_OPTIONS = 4;
  const root = document.getElementById("tool");
  const rowsEl = document.getElementById("tool-rows");
  const resultsEl = document.getElementById("tool-results");
  const addBtn = document.getElementById("tool-add");
  const stats = JSON.parse(document.getElementById("band-stats").textContent);
  let model = null;
  let airports = [];

  function pct(x, digits) { return (100 * x).toFixed(digits === undefined ? 0 : digits) + "%"; }

  function defaultDate() {
    const d = new Date();
    d.setDate(d.getDate() + 14);
    return d.toISOString().slice(0, 10);
  }

  function airlineOptions(origin, dest, selected) {
    const flying = Object.keys(model.routes)
      .filter((k) => k.endsWith(` ${origin} ${dest}`)).map((k) => k.split(" ")[0]);
    const codes = flying.length ? flying : Object.keys(model.airlines);
    const label = flying.length ? "" : '<option value="">Airline</option>';
    return label + codes.sort((a, b) => model.airlines[a].localeCompare(model.airlines[b]))
      .map((c) => `<option value="${c}"${c === selected ? " selected" : ""}>${model.airlines[c]}</option>`)
      .join("");
  }

  function addRow(values) {
    if (rowsEl.children.length >= MAX_OPTIONS) return;
    const v = Object.assign({ origin: "", dest: "", airline: "", date: defaultDate(), time: "" }, values);
    const row = document.createElement("div");
    row.className = "tool-row";
    row.innerHTML = `
      <span class="tool-label">Option ${rowsEl.children.length + 1}</span>
      <label>From<input name="origin" list="tool-airports" maxlength="3" placeholder="BOS" value="${v.origin}" autocomplete="off"></label>
      <label>To<input name="dest" list="tool-airports" maxlength="3" placeholder="ORD" value="${v.dest}" autocomplete="off"></label>
      <label>Airline<select name="airline"></select></label>
      <label>Date<input name="date" type="date" value="${v.date}"></label>
      <label>Departs<input name="time" type="time" value="${v.time}"></label>
      <button type="button" class="tool-remove" aria-label="Remove this option">×</button>`;
    const sel = row.querySelector("select");
    const refresh = () => {
      const o = row.querySelector('[name="origin"]').value.trim().toUpperCase();
      const d = row.querySelector('[name="dest"]').value.trim().toUpperCase();
      sel.innerHTML = airlineOptions(o, d, sel.value || v.airline);
    };
    row.querySelector('[name="origin"]').addEventListener("change", refresh);
    row.querySelector('[name="dest"]').addEventListener("change", refresh);
    row.querySelector(".tool-remove").addEventListener("click", () => {
      if (rowsEl.children.length > 1) { row.remove(); renumber(); }
    });
    rowsEl.appendChild(row);
    refresh();
    addBtn.disabled = rowsEl.children.length >= MAX_OPTIONS;
  }

  function renumber() {
    [...rowsEl.children].forEach((r, i) => { r.querySelector(".tool-label").textContent = `Option ${i + 1}`; });
    addBtn.disabled = rowsEl.children.length >= MAX_OPTIONS;
  }

  function read(row) {
    const get = (n) => row.querySelector(`[name="${n}"]`).value;
    return { origin: get("origin"), dest: get("dest"), airline: get("airline"), date: get("date"), time: get("time") };
  }

  function render() {
    const results = [...rowsEl.children].map((row, i) => ({ i: i + 1, opt: read(row), r: FlightRisk.predictFlight(model, read(row)) }));
    const ok = results.filter((x) => x.r.ok);
    const best = ok.length > 1 ? Math.min(...ok.map((x) => x.r.notOnTime)) : null;
    resultsEl.innerHTML = results.map(({ i, opt, r }) => {
      if (!r.ok) return `<div class="tool-card tool-error"><b>Option ${i}</b><p>${r.error}</p></div>`;
      const s = stats[r.band];
      const name = model.airlines[opt.airline] || opt.airline;
      return `<div class="tool-card band-${r.band}${r.notOnTime === best ? " tool-best" : ""}">
        <div class="tool-card-head"><b>Option ${i}</b> · ${name}, ${opt.origin.toUpperCase()} to ${opt.dest.toUpperCase()}, ${opt.date} at ${opt.time}
          ${r.notOnTime === best ? '<span class="tool-pill">Lowest risk of these</span>' : ""}</div>
        <div class="tool-band">${r.band[0].toUpperCase() + r.band.slice(1)} risk</div>
        <div class="tool-prob"><b>${pct(r.notOnTime)}</b> chance of arriving 15+ minutes late, cancelled or diverted</div>
        <div class="tool-split">${pct(r.delayed)} late 15+ minutes · ${pct(r.disrupted, 1)} cancelled or diverted</div>
        <div class="tool-context">In 2026, ${pct(s.not_on_time)} of flights the model put in the ${r.band} band were not on time.</div>
      </div>`;
    }).join("") + (ok.length
      ? `<p class="tool-note">The model learned from 2024 and 2025 flights and was checked on January to September 2026. There it underestimated risk in some months, most of all September, and missed cancellations during two major storms. It knows nothing about weather forecasts or events on the day, and later years may behave differently.</p>`
      : "");
  }

  fetch("model.json").then((res) => {
    if (!res.ok) throw new Error(res.status);
    return res.json();
  }).then((m) => {
    model = m;
    airports = [...new Set(Object.keys(m.routes).flatMap((k) => k.split(" ").slice(1)))].sort();
    document.getElementById("tool-airports").innerHTML = airports.map((a) => `<option value="${a}">`).join("");
    const examples = JSON.parse(root.dataset.examples || "[]");
    (examples.length ? examples : [{}]).forEach(addRow);
    root.classList.add("ready");
    render();
  }).catch(() => {
    resultsEl.innerHTML = '<div class="tool-card tool-error"><p>The model could not be loaded. If you opened this page as a local file, serve the docs folder instead (python -m http.server).</p></div>';
  });

  addBtn.addEventListener("click", () => addRow({}));
  document.getElementById("tool-run").addEventListener("click", render);
})();
