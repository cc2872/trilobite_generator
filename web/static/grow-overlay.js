/* A grow (web/grow.html, follow mode) waiting screen overlaid on an editor while a build runs, torn down when the build
   finishes. The order editors have no 3D/blueprint tab, so grow stays a flat plan and closes shortly after it is done.
   Usage:  const t = triloGrowToken();
           const gf = triloGrow(stageEl, t, preset);                 // show the overlay
           ... POST the build with { live: t } ...
           triloGrowManifest(gf, m);                                  // hand grow the manifest (for the cached-build replay)
           // on a build failure: triloGrowClose(gf)
   The overlay also closes itself ~1.2 s after the grow page signals grow-done, and has a 45 s backstop. 10 Dec 2026. */
(function () {
  function frameIn(stage) {
    var gf = stage.querySelector(':scope > .growoverlay');
    if (!gf) {
      gf = document.createElement('iframe'); gf.className = 'growoverlay'; gf.title = 'building';
      gf.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;border:0;background:var(--bg);z-index:60';
      if (getComputedStyle(stage).position === 'static') stage.style.position = 'relative';
      stage.appendChild(gf);
    }
    return gf;
  }
  window.triloGrowToken = function () { return Math.random().toString(36).slice(2, 12) + Date.now().toString(36); };
  window.triloGrow = function (stageEl, token, preset) {
    var gf = frameIn(stageEl);
    gf.src = '/grow?embed=1&token=' + encodeURIComponent(token) + '&preset=' + encodeURIComponent(preset || 'proetida');
    gf.style.display = 'block';
    clearTimeout(gf._bk); gf._bk = setTimeout(function () { window.triloGrowClose(gf); }, 45000);
    return gf;
  };
  window.triloGrowManifest = function (gf, m) { try { gf && gf.contentWindow.postMessage({ type: 'grow-build', manifest: m }, '*'); } catch (_) {} };
  window.triloGrowClose = function (gf) { if (gf) { clearTimeout(gf._bk); gf.style.display = 'none'; gf.removeAttribute('src'); } };
  addEventListener('message', function (ev) {
    var d = ev.data || {};
    if (d.type === 'grow-done') document.querySelectorAll('.growoverlay').forEach(function (gf) { clearTimeout(gf._bk); setTimeout(function () { window.triloGrowClose(gf); }, 1200); });
  });
})();
