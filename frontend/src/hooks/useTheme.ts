import { useEffect, useState } from 'react';

export type ThemePreference = 'light' | 'dark' | 'system';
const THEME_KEY = 'socialrag-theme';
const SYSTEM_QUERY = '(prefers-color-scheme: dark)';

function readPreference(): ThemePreference {
  try {
    const preference = localStorage.getItem(THEME_KEY);
    if (preference === 'light' || preference === 'dark') return preference;
  } catch {
    // Theme selection still works when browser storage is unavailable.
  }
  return 'system';
}

function applyTheme(theme: 'light' | 'dark') {
  document.documentElement.dataset.theme = theme;
  document.documentElement.style.colorScheme = theme;
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#101917' : '#f7f8f5');
}

export function initializeTheme() {
  const preference = readPreference();
  applyTheme(preference === 'system' ? (window.matchMedia(SYSTEM_QUERY).matches ? 'dark' : 'light') : preference);
}

export function useTheme() {
  const [preference, setPreference] = useState<ThemePreference>(readPreference);
  const [systemDark, setSystemDark] = useState(() => window.matchMedia(SYSTEM_QUERY).matches);
  const resolved = preference === 'system' ? (systemDark ? 'dark' : 'light') : preference;

  useEffect(() => {
    const query = window.matchMedia(SYSTEM_QUERY);
    const change = (event: MediaQueryListEvent) => setSystemDark(event.matches);
    query.addEventListener('change', change);
    setSystemDark(query.matches);
    return () => query.removeEventListener('change', change);
  }, []);

  useEffect(() => {
    applyTheme(resolved);
    try {
      localStorage.setItem(THEME_KEY, preference);
    } catch {
      // Never persist conversations; only this non-sensitive theme preference.
    }
  }, [preference, resolved]);

  return { preference, resolved, setPreference };
}
