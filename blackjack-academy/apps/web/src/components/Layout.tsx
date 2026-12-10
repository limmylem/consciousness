import { useEffect, useRef, useState, type ReactNode } from 'react';
import { APP_NAME } from '../config/app';
import { regionById } from '../config/regions';
import { useSettings } from '../store/settings';
import { useProgress } from '../store/progress';

const NAV = [
  { href: '#/', label: 'Home' },
  { href: '#/chart', label: 'Chart' },
  { href: '#/play', label: 'Practice table' },
  { href: '#/progress', label: 'Progress' },
  { href: '#/settings', label: 'Settings' },
];

export function HelplineLine({ compact = false }: { compact?: boolean }) {
  const region = regionById(useSettings((s) => s.region));
  const h = region.helplines[0];
  return (
    <p className={compact ? 'text-xs' : 'text-sm'}>
      Gambling causing harm? {h.name}
      {h.phone ? (
        <>
          {' '}
          <a className="underline" href={`tel:${h.phone.replace(/[^0-9+A-Z]/gi, '')}`}>
            {h.phone}
          </a>
        </>
      ) : null}{' '}
      ·{' '}
      <a className="underline" href={h.url} target="_blank" rel="noreferrer noopener">
        {h.url.replace(/^https?:\/\/(www\.)?/, '')}
      </a>
      {h.hours ? ` (${h.hours})` : ''}
    </p>
  );
}

/** Session timer: after N minutes of activity, suggest a break. */
function BreakReminder() {
  const minutes = useSettings((s) => s.reminderMinutes);
  const addMinutes = useProgress((s) => s.addMinutes);
  const [open, setOpen] = useState(false);
  const [paused, setPaused] = useState(false);
  const active = useRef(0);
  const lastInput = useRef(Date.now());
  const nextAt = useRef(minutes);
  useEffect(() => {
    nextAt.current = minutes;
  }, [minutes]);
  useEffect(() => {
    const bump = () => (lastInput.current = Date.now());
    window.addEventListener('pointerdown', bump);
    window.addEventListener('keydown', bump);
    const t = setInterval(() => {
      // Count a minute only if there was input in the last 2 minutes.
      if (document.hidden || Date.now() - lastInput.current > 120_000) return;
      active.current++;
      addMinutes(1);
      if (active.current >= nextAt.current) setOpen(true);
    }, 60_000);
    return () => {
      clearInterval(t);
      window.removeEventListener('pointerdown', bump);
      window.removeEventListener('keydown', bump);
    };
  }, [addMinutes]);
  if (paused) {
    return (
      <div
        className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/95 p-6 text-center text-slate-100"
        role="dialog"
        aria-modal="true"
        aria-labelledby="break-title"
      >
        <div className="max-w-md space-y-4">
          <h2 id="break-title" className="text-2xl font-semibold">
            Break time
          </h2>
          <p>Stand up, stretch, look at something far away. Your progress is saved.</p>
          <HelplineLine />
          <button className="btn-primary" onClick={() => setPaused(false)}>
            I'm back
          </button>
        </div>
      </div>
    );
  }
  if (!open) return null;
  return (
    <div
      className="fixed inset-x-0 bottom-0 z-40 p-3"
      role="dialog"
      aria-modal="false"
      aria-labelledby="remind-title"
    >
      <div className="card mx-auto max-w-lg space-y-3 border-teal-600">
        <h2 id="remind-title" className="font-semibold">
          You have practised for {active.current} minutes
        </h2>
        <p className="text-sm">
          Short sessions with breaks are more effective for learning. How about a break?
        </p>
        <div className="flex flex-wrap gap-2">
          <button
            className="btn-primary"
            autoFocus
            onClick={() => {
              setOpen(false);
              setPaused(true);
              active.current = 0;
              nextAt.current = minutes;
            }}
          >
            Take a break
          </button>
          <button
            className="btn-ghost"
            onClick={() => {
              setOpen(false);
              nextAt.current = active.current + minutes;
            }}
          >
            Keep going for {minutes} more minutes
          </button>
        </div>
      </div>
    </div>
  );
}

export function Layout({ children, path }: { children: ReactNode; path: string }) {
  const [menu, setMenu] = useState(false);
  return (
    <div className="flex min-h-dvh flex-col">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-white focus:p-2 focus:text-black"
      >
        Skip to content
      </a>
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-slate-50/90 backdrop-blur dark:border-slate-800 dark:bg-slate-950/90">
        <div className="mx-auto flex max-w-5xl items-center justify-between gap-2 px-3 py-2 sm:px-6">
          <a href="#/" className="flex items-center gap-2 font-bold">
            <img src="./icon.svg" alt="" width={28} height={28} />
            <span>{APP_NAME}</span>
            <span className="rounded bg-teal-700 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-white">
              Practice only
            </span>
          </a>
          <button
            className="btn-ghost !min-h-9 sm:hidden"
            aria-expanded={menu}
            aria-controls="main-nav"
            onClick={() => setMenu(!menu)}
          >
            Menu
          </button>
          <nav
            id="main-nav"
            aria-label="Main"
            className={`${menu ? 'absolute inset-x-0 top-full flex flex-col border-b border-slate-200 bg-slate-50 p-2 dark:border-slate-800 dark:bg-slate-950' : 'hidden'} gap-1 sm:static sm:flex sm:flex-row sm:border-0 sm:bg-transparent sm:p-0`}
          >
            {NAV.map((n) => {
              const current = n.href === '#/' ? path === '/' : `#${path}`.startsWith(n.href);
              return (
                <a
                  key={n.href}
                  href={n.href}
                  onClick={() => setMenu(false)}
                  aria-current={current ? 'page' : undefined}
                  className={`rounded-lg px-3 py-2 text-sm ${current ? 'bg-slate-200 font-semibold dark:bg-slate-800' : 'hover:bg-slate-100 dark:hover:bg-slate-900'}`}
                >
                  {n.label}
                </a>
              );
            })}
          </nav>
        </div>
      </header>
      <main id="main" className="flex-1">
        {children}
      </main>
      <footer className="border-t border-slate-200 py-4 text-slate-600 dark:border-slate-800 dark:text-slate-400">
        <div className="mx-auto max-w-5xl space-y-2 px-3 sm:px-6">
          <HelplineLine />
          <p className="text-xs">
            A training tool. Practice chips only: no real-money play, no betting, no casino links.
            Nothing here guarantees results at a real table; casinos can refuse service to card
            counters, and most online games cannot be counted.
          </p>
          <p className="flex flex-wrap gap-3 text-xs">
            <a className="underline" href="#/glossary">
              Glossary
            </a>
            <a className="underline" href="#/terms">
              Terms (draft)
            </a>
            <a className="underline" href="#/privacy">
              Privacy (draft)
            </a>
            <a className="underline" href="#/settings">
              Help and helplines
            </a>
          </p>
        </div>
      </footer>
      <BreakReminder />
    </div>
  );
}
