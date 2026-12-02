
// "Get the app" section: mark this device, wire the install buttons.
(function () {
  var ua = navigator.userAgent;
  var os = /android/i.test(ua) ? 'android'
    : (/iphone|ipad|ipod|macintosh/i.test(ua)) ? 'apple'
    : /windows/i.test(ua) ? 'windows' : null;
  var standalone = matchMedia('(display-mode: standalone)').matches || navigator.standalone;
  if (os) {
    var card = document.querySelector('.plat[data-os="' + os + '"]');
    if (card) card.classList.add('mine');
    // on a phone, show your own platform first
    if (card && innerWidth <= 980) card.style.order = -2;
  }
  var note = document.getElementById('installNote');
  function say(t) { if (note) { note.textContent = t; note.hidden = false; } }
  if (standalone) say('DeepScan is already installed and open as an app on this device.');
  document.querySelectorAll('.install-win, .install-android').forEach(function (b) {
    b.addEventListener('click', function () {
      if (window.__deepscanInstall) { window.__deepscanInstall(); return; }
      var wantAndroid = b.classList.contains('install-android');
      if (standalone) say('DeepScan is already installed on this device.');
      else if (wantAndroid && os !== 'android') say('Open this page in Chrome on your Android phone, then tap Install.');
      else if (!wantAndroid && os !== 'windows') say('Open this page in Chrome or Edge on your Windows PC, then click Install.');
      else say('Use the install icon at the right end of the address bar, or the browser menu: Install DeepScan.');
    });
  });
  var ap = document.querySelector('.show-apple');
  if (ap) ap.addEventListener('click', function () {
    say(/iphone|ipad|ipod/i.test(ua) || (navigator.maxTouchPoints > 1 && /macintosh/i.test(ua))
      ? 'Tap the Share button at the bottom of Safari, scroll down, then tap Add to Home Screen.'
      : 'In Safari, open the File menu and choose Add to Dock. On an iPhone or iPad, use Share, then Add to Home Screen.');
  });
})();
