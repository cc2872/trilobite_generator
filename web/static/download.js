/* The STL / coupon download of an isopod-model build (10 Dec 2026).
   The joint-clearance cut is deferred from the build to the first download (8 Dec 2026), and it takes a minute or two:
   longer than the tunnel lets a plain file request wait. So a download first calls /api/stl/<key>/prepare, which runs
   the cut behind a keepalive and answers {ready, print} (print = the checks as they stand once the cut has run), and only
   then fetches the file, which is cached by now. Pages call triloDownload(key, el, kind) from the link's onclick and may
   define window.onPrintChecked(print, error) to refresh their badge. */
(function () {
  window.triloDownload = async function (key, el, kind) {
    var url = "/api/" + (kind === "coupon" ? "coupon" : "stl") + "/" + encodeURIComponent(key);
    if (!el || el.dataset.busy) return false;
    el.dataset.busy = "1"; var txt = el.textContent, t0 = Date.now();
    var tick = setInterval(function () { el.textContent = "preparing the print… " + Math.round((Date.now() - t0) / 1000) + " s"; }, 500);
    var done = function (msg) { clearInterval(tick); el.textContent = msg || txt; delete el.dataset.busy;
      if (msg) setTimeout(function () { el.textContent = txt; }, 8000); };
    try {
      var r = await fetch("/api/stl/" + encodeURIComponent(key) + "/prepare"), j = {};
      try { j = await r.json(); } catch (_) {}
      if (!r.ok || j.error) { done("cannot download - " + (j.error || ("HTTP " + r.status))); if (window.onPrintChecked) window.onPrintChecked(null, j.error || ("HTTP " + r.status)); return false; }
      if (window.onPrintChecked) window.onPrintChecked(j.print || null, null);
      done(); window.location = url;
    } catch (e) { done("cannot download - " + e); if (window.onPrintChecked) window.onPrintChecked(null, String(e)); }
    return false;
  };
})();
