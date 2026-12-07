/*
 * Flight risk predictions in the browser.
 *
 * Re-implements the logistic regression trained in src/models.py, using the
 * weights exported by src/export_model.py to docs/model.json. Nothing is sent
 * to a server: the page loads model.json once and computes here.
 *
 * tests/check_predict_js.js confirms these probabilities match Python's on
 * thousands of 2026 test flights.
 */
(function (root) {
  "use strict";

  // ---- Federal holidays (same rules as federal_holidays in src/features.py) ----

  function utcDate(y, m, d) { return Date.UTC(y, m - 1, d); }

  /** nth weekday of a month; weekday 0 = Monday ... 6 = Sunday; n = -1 for the last. */
  function nthWeekday(year, month, weekday, n) {
    const DAY = 86400000;
    if (n > 0) {
      const first = utcDate(year, month, 1);
      const firstWd = (new Date(first).getUTCDay() + 6) % 7;
      return first + (((weekday - firstWd + 7) % 7) + 7 * (n - 1)) * DAY;
    }
    const last = utcDate(year, month + 1, 0);
    const lastWd = (new Date(last).getUTCDay() + 6) % 7;
    return last - ((lastWd - weekday + 7) % 7) * DAY;
  }

  function federalHolidays(year) {
    const fixed = [[1, 1], [6, 19], [7, 4], [11, 11], [12, 25]];
    const days = fixed.map(([m, d]) => utcDate(year, m, d));
    days.push(nthWeekday(year, 1, 0, 3),   // Martin Luther King Jr. Day
              nthWeekday(year, 2, 0, 3),   // Presidents' Day
              nthWeekday(year, 5, 0, -1),  // Memorial Day
              nthWeekday(year, 9, 0, 1),   // Labor Day
              nthWeekday(year, 10, 0, 2),  // Columbus Day
              nthWeekday(year, 11, 3, 4)); // Thanksgiving
    return days;
  }

  /** Days between a UTC-midnight timestamp and the nearest federal holiday, capped at 30. */
  function daysToHoliday(t) {
    const y = new Date(t).getUTCFullYear();
    let best = Infinity;
    for (const year of [y - 1, y, y + 1]) {
      for (const h of federalHolidays(year)) {
        best = Math.min(best, Math.abs(Math.round((t - h) / 86400000)));
      }
    }
    return Math.min(best, 30);
  }

  // ---- The model ----

  /**
   * Probabilities [on time, delayed, cancelled or diverted] for one flight.
   * f: object with Reporting_Airline, Origin, Dest, route, Month, DayOfWeek,
   *    dep_hour, arr_hour, days_to_holiday (category values) and Distance,
   *    CRSElapsedTime (numbers, or null if unknown).
   */
  function predictFeatures(model, f) {
    const active = [];  // [column index, value]
    for (const block of model.onehot) {
      const key = String(f[block.column]);
      const i = block.index[key];
      if (i !== undefined) active.push([block.offset + i, 1]);
      else if (block.infrequent_index !== null) active.push([block.offset + block.infrequent_index, 1]);
      // Otherwise the category is unknown and has no column (all zeros), as in scikit-learn.
    }
    for (const num of model.numeric) {
      let x = f[num.column];
      if (x === null || x === undefined || Number.isNaN(x)) x = num.median;
      active.push([num.offset, (Math.log1p(x) - num.mean) / num.scale]);
    }
    const logits = model.intercept.map((b, k) => {
      let z = b;
      for (const [j, v] of active) z += model.coef[k][j] * v;
      return z;
    });
    const top = Math.max(...logits);
    const e = logits.map((z) => Math.exp(z - top));
    const total = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / total);
  }

  /** Low / medium / high, using the cutoffs set on validation weeks. */
  function band(model, notOnTime) {
    if (notOnTime < model.bands.low_below) return "low";
    if (notOnTime >= model.bands.high_from) return "high";
    return "medium";
  }

  /**
   * Risk for a flight a traveler is considering.
   * opt: {airline: "DL", origin: "BOS", dest: "ATL", date: "2027-03-14", time: "07:30"}
   * Returns {ok: true, ...} with probabilities, or {ok: false, error: "..."}.
   */
  function predictFlight(model, opt) {
    const airline = (opt.airline || "").trim().toUpperCase();
    const origin = (opt.origin || "").trim().toUpperCase();
    const dest = (opt.dest || "").trim().toUpperCase();
    if (!origin || !dest) return { ok: false, error: "Enter both airports as three-letter codes (for example BOS)." };
    const known = new Set(Object.keys(model.routes).flatMap((k) => k.split(" ").slice(1)));
    for (const code of [origin, dest]) {
      if (!known.has(code)) {
        return { ok: false, error: `${code} is not an airport with scheduled flights in the data (US domestic only). Check the three-letter code.` };
      }
    }
    if (!airline || !opt.date || !opt.time) {
      return { ok: false, error: "Choose the airline and fill in the date and departure time." };
    }
    if (origin === dest) return { ok: false, error: "Origin and destination are the same airport." };
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(opt.date);
    const tm = /^(\d{1,2}):(\d{2})$/.exec(opt.time);
    if (!m) return { ok: false, error: "Enter the date as YYYY-MM-DD." };
    if (!tm || +tm[1] > 23 || +tm[2] > 59) return { ok: false, error: "Enter the departure time as HH:MM (24-hour clock)." };

    const facts = model.routes[`${airline} ${origin} ${dest}`];
    if (!facts) {
      const flying = Object.keys(model.routes).filter((k) => k.endsWith(` ${origin} ${dest}`))
        .map((k) => model.airlines[k.split(" ")[0]] || k.split(" ")[0]);
      const name = model.airlines[airline] || airline;
      return { ok: false, error: flying.length
        ? `${name} did not fly ${origin} to ${dest} in the last 12 months of data. Airlines that did: ${flying.join(", ")}.`
        : `No airline in the data flew nonstop from ${origin} to ${dest} in the last 12 months. The tool covers nonstop domestic flights only.` };
    }
    const [flights, distance, duration, clockOffset] = facts;
    const t = utcDate(+m[1], +m[2], +m[3]);
    const depMinutes = +tm[1] * 60 + +tm[2];
    const arrMinutes = (depMinutes + clockOffset) % 1440;
    const features = {
      Reporting_Airline: airline, Origin: origin, Dest: dest,
      route: model.route_codes[`${origin}-${dest}`],
      Month: +m[2],
      DayOfWeek: ((new Date(t).getUTCDay() + 6) % 7) + 1,  // BTS: 1 = Monday ... 7 = Sunday
      dep_hour: Math.floor(depMinutes / 60),
      arr_hour: Math.floor(arrMinutes / 60),
      days_to_holiday: daysToHoliday(t),
      Distance: distance, CRSElapsedTime: duration,
    };
    const p = predictFeatures(model, features);
    return {
      ok: true, onTime: p[0], delayed: p[1], disrupted: p[2], notOnTime: 1 - p[0],
      band: band(model, 1 - p[0]), routeFlights: flights, features,
    };
  }

  const api = { predictFeatures, predictFlight, band, daysToHoliday, federalHolidays };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.FlightRisk = api;
})(typeof window !== "undefined" ? window : this);
