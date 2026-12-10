/* A grow (web/grow.html, follow mode) waiting screen overlaid on an editor while a build runs, torn down when the build
   finishes. Grow is a flat top-down plan throughout and closes shortly after it is done.
   Usage:  const t = triloGrowToken();
           const gf = triloGrow(stageEl, t, preset);                 // show the overlay
           ... POST the build with { live: t } ...
           triloGrowManifest(gf, m);                                  // hand grow the manifest (for the cached-build replay)
           // on a build failure: triloGrowClose(gf)
   The overlay closes itself ~1.2 s after the grow page signals grow-done. It stays up as long as the build runs (no timer:
   a slow build or one queued behind another is still a build); only once the build has answered does a 20 s backstop
   close it, in case grow never reports. 10 Dec 2026. */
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
    clearTimeout(gf._bk); gf._manifest = null;
    return gf;
  };
  function send(gf) { try { gf.contentWindow.postMessage({ type: 'grow-build', manifest: gf._manifest }, '*'); } catch (_) {} }
  window.triloGrowManifest = function (gf, m) {
    if (!gf) return; gf._manifest = m; send(gf);
    clearTimeout(gf._bk); gf._bk = setTimeout(function () { window.triloGrowClose(gf); }, 20000);
  };
  window.triloGrowClose = function (gf) { if (gf) { clearTimeout(gf._bk); gf.style.display = 'none'; gf.removeAttribute('src'); } };
  addEventListener('message', function (ev) {
    var d = ev.data || {};
    document.querySelectorAll('.growoverlay').forEach(function (gf) {
      if (ev.source !== gf.contentWindow) return;
      if (d.type === 'grow-done') { clearTimeout(gf._bk); setTimeout(function () { window.triloGrowClose(gf); }, 1200); }
      if (d.type === 'grow-hello' && gf._manifest) send(gf);        // grow loaded after the build answered (a cached build answers at once)
    });
  });
})();
