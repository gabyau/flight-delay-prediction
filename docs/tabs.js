/*
 * Two tabs: the flight tool and the write-up. The URL hash picks the tab
 * (#check or #report); a link to any section of the write-up opens that tab.
 */
(function () {
  "use strict";
  const tabs = { check: document.getElementById("panel-check"), report: document.getElementById("panel-report") };

  function show() {
    const hash = location.hash.slice(1);
    const target = hash && document.getElementById(hash);
    const name = hash === "report" || (target && tabs.report.contains(target)) ? "report" : "check";
    for (const [key, panel] of Object.entries(tabs)) {
      panel.hidden = key !== name;
      document.getElementById(`tab-${key}`).setAttribute("aria-selected", String(key === name));
    }
    // Charts drawn while hidden have no width; let them resize now that they show.
    window.dispatchEvent(new Event("resize"));
    if (target && hash !== "report" && hash !== "check") target.scrollIntoView();
    else window.scrollTo(0, 0);
  }

  window.addEventListener("hashchange", show);
  show();
})();
