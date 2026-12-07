/*
 * Check that the browser model (docs/predict.js) gives the same probabilities
 * as the Python model on real 2026 test flights.
 *
 * Usage (from the repository root, after src/export_model.py):
 *     node tests/check_predict_js.js
 * Writes results/js_check.json with the largest difference found.
 */
const fs = require("fs");
const path = require("path");
const FlightRisk = require("../docs/predict.js");

const root = path.join(__dirname, "..");
const model = JSON.parse(fs.readFileSync(path.join(root, "docs", "model.json")));
const cases = JSON.parse(fs.readFileSync(path.join(root, "data", "processed", "js_check_cases.json")));

let maxDiff = 0, featureMismatches = 0;
for (const c of cases) {
  const [y, m, d] = c.date.split("-").map(Number);
  const t = Date.UTC(y, m - 1, d);
  const dow = ((new Date(t).getUTCDay() + 6) % 7) + 1;
  const dth = FlightRisk.daysToHoliday(t);
  if (dow !== c.day_of_week || m !== c.month || dth !== c.days_to_holiday) featureMismatches++;
  const p = FlightRisk.predictFeatures(model, {
    Reporting_Airline: c.airline, Origin: c.origin, Dest: c.dest,
    route: model.route_codes[`${c.origin}-${c.dest}`],
    Month: m, DayOfWeek: dow, dep_hour: c.dep_hour, arr_hour: c.arr_hour,
    days_to_holiday: dth, Distance: c.distance, CRSElapsedTime: c.duration,
  });
  for (let k = 0; k < 3; k++) maxDiff = Math.max(maxDiff, Math.abs(p[k] - c.python[k]));
}
const out = { flights_checked: cases.length, max_probability_difference: maxDiff,
              date_feature_mismatches: featureMismatches };
fs.writeFileSync(path.join(root, "results", "js_check.json"), JSON.stringify(out, null, 2));
console.log(out);
process.exit(maxDiff < 1e-4 && featureMismatches === 0 ? 0 : 1);
