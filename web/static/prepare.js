// Run the deferred joint-clearance cut behind the server's keepalive BEFORE downloading the STL, so the browser's
// binary GET /api/stl/<key> finds the cut cached and returns under the tunnel's ~100 s drop (a binary download cannot
// carry keepalive spaces). On any hiccup -- a network error, or an older server without /prepare -- it falls back to the
// plain download, so the worst case is exactly the previous behaviour (the cut runs inline during the GET). 8 Dec 2026.
async function trilobiteDownloadSTL(key, setStatus){
  setStatus = setStatus || function(){};
  const go = function(){ window.location = '/api/stl/' + key; };
  try{
    setStatus('preparing the printable pieces (cutting the joint clearances)…');
    const r = await fetch('/api/stl/' + key + '/prepare');
    let j = null; try{ j = JSON.parse(await r.text()); }catch(e){}
    if(j && j.error){ setStatus('cannot prepare this download: ' + j.error); return; }   // a failed cut: do NOT ship a welded print
    setStatus('');
    go();
  }catch(e){ setStatus(''); go(); }   // endpoint/network hiccup: fall back to the direct download
}
