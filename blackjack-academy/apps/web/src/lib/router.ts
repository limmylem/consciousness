/** Minimal hash router (D-010). Routes look like "#/trainer" or "#/lesson/rules". */
import { useEffect, useState } from 'react';

export function currentPath(): string {
  const h = typeof location === 'undefined' ? '' : location.hash.replace(/^#/, '');
  return h || '/';
}

export function useRoute(): { path: string; parts: string[] } {
  const [path, setPath] = useState(currentPath());
  useEffect(() => {
    const on = () => {
      setPath(currentPath());
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return { path, parts: path.split('/').filter(Boolean) };
}

export function navigate(to: string): void {
  location.hash = to.startsWith('#') ? to : `#${to}`;
}
