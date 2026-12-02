// Registers the service worker (offline shell + "Install app") and wires up
// any "Install the app" button on the page.
(function () {
  if ('serviceWorker' in navigator && location.protocol !== 'file:') {
    var hadController = !!navigator.serviceWorker.controller;
    navigator.serviceWorker.register('sw.js').then(function (reg) {
      // Look for a new version when the app opens, every 30 minutes, and when it comes back to the front.
      var check = function () { reg.update().catch(function () {}); };
      setInterval(check, 30 * 60 * 1000);
      document.addEventListener('visibilitychange', function () { if (!document.hidden) check(); });
    }).catch(function () {});
    // A new version took over: reload once, but never in the middle of a scan.
    var reloaded = false;
    navigator.serviceWorker.addEventListener('controllerchange', function () {
      if (!hadController || reloaded) { hadController = true; return; }
      var go = function () {
        if (window.__deepscanBusy) { setTimeout(go, 3000); return; }
        reloaded = true;
        try { sessionStorage.setItem('deepscan.updated', '1'); } catch (e) {}
        location.reload();
      };
      go();
    });
    try {
      if (sessionStorage.getItem('deepscan.updated')) {
        sessionStorage.removeItem('deepscan.updated');
        window.addEventListener('load', function () {
          var t = document.createElement('div');
          t.textContent = 'DeepScan was updated to the latest version.';
          t.style.cssText = 'position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:99;background:#14151A;color:#F2F3F5;padding:12px 18px;border-radius:12px;font:500 14px system-ui,sans-serif;box-shadow:0 10px 30px rgba(0,0,0,.35)';
          document.body.appendChild(t);
          setTimeout(function () { t.remove(); }, 4000);
        });
      }
    } catch (e) {}
  }
  var deferred = null;
  var buttons = document.querySelectorAll('.install');
  window.addEventListener('beforeinstallprompt', function (e) {
    e.preventDefault();
    deferred = e;
    window.__deepscanInstall = function () { deferred && deferred.prompt(); };
    buttons.forEach(function (b) { b.hidden = false; });
  });
  buttons.forEach(function (b) {
    b.addEventListener('click', function () {
      if (!deferred) return;
      deferred.prompt();
      deferred.userChoice.finally(function () { deferred = null; buttons.forEach(function (x) { x.hidden = true; }); });
    });
  });
})();
