(() => {
  const key = 'kneeguard-theme';
  const system = window.matchMedia('(prefers-color-scheme: dark)');
  const root = document.documentElement;
  let toggle;
  let preference;

  function applyTheme() {
    root.dataset.theme = preference || (system.matches ? 'dark' : 'light');
    toggle?.setAttribute('aria-pressed', String(root.dataset.theme === 'dark'));
  }

  function loadTheme() {
    try {
      preference = localStorage.getItem(key);
    } catch {
      // Keep the current page preference if storage is blocked.
    }
    applyTheme();
  }

  loadTheme();
  document.addEventListener('DOMContentLoaded', () => {
    toggle = document.getElementById('theme-toggle');
    toggle.addEventListener('click', () => {
      preference = root.dataset.theme === 'dark' ? 'light' : 'dark';
      applyTheme();
      try {
        localStorage.setItem(key, preference);
      } catch {
        // The toggle still works for this page.
      }
    });
    system.addEventListener('change', applyTheme);
    window.addEventListener('pageshow', loadTheme);
    window.addEventListener('storage', event => {
      if (event.key === key || event.key === null) loadTheme();
    });
    applyTheme();
    toggle.hidden = false;
  });
})();
