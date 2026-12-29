// Runs before the first paint so a saved dark theme never flashes light.
try {
  document.documentElement.dataset.theme =
    localStorage.getItem('aisi-theme') === 'dark' ? 'dark' : 'light'
} catch {
  document.documentElement.dataset.theme = 'light'
}
