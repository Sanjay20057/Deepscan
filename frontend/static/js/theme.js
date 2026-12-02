// Applies the saved theme before the page paints, so there is no flash.
(function () {
  try {
    var s = JSON.parse(localStorage.getItem('deepscan.settings') || '{}');
    var t = s.theme || 'dark';
    if (t === 'system') t = matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
    if (t === 'light') document.documentElement.classList.add('light');
    var z = { small: 0.9, large: 1.15, xl: 1.3 }[s.textSize];
    if (z) document.documentElement.style.setProperty('--ts', z);
  } catch (e) {}
})();
