import type { ReactNode } from 'react';
import { CHIPS_LABEL } from '../config/app';

export function Page({
  title,
  intro,
  children,
  actions,
}: {
  title: string;
  intro?: ReactNode;
  children: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <section className="mx-auto w-full max-w-5xl space-y-4 px-3 py-4 sm:px-6">
      <header className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">{title}</h1>
          {intro && <div className="muted mt-1 max-w-3xl">{intro}</div>}
        </div>
        {actions}
      </header>
      {children}
    </section>
  );
}

export function Stat({
  label,
  value,
  hint,
  tone,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: 'good' | 'bad' | 'warn';
}) {
  const color =
    tone === 'good'
      ? 'text-emerald-600 dark:text-emerald-400'
      : tone === 'bad'
        ? 'text-red-600 dark:text-red-400'
        : tone === 'warn'
          ? 'text-amber-600 dark:text-amber-400'
          : '';
  return (
    <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-800">
      <div className="muted text-xs uppercase tracking-wide">{label}</div>
      <div className={`text-xl font-semibold tabular-nums ${color}`}>{value}</div>
      {hint && <div className="muted text-xs">{hint}</div>}
    </div>
  );
}

export function ProgressBar({ value, label }: { value: number; label: string }) {
  const v = Math.max(0, Math.min(1, value));
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(v * 100)}
      className="h-2 w-full overflow-hidden rounded bg-slate-200 dark:bg-slate-800"
    >
      <div className="h-full bg-teal-600" style={{ width: `${v * 100}%` }} />
    </div>
  );
}

export function Chips({ amount }: { amount: number }) {
  return (
    <span>
      {amount.toLocaleString()} <span className="muted text-xs">{CHIPS_LABEL}</span>
    </span>
  );
}

/** Risk reminder shown wherever a profit estimate appears. */
export function RiskNote({ children }: { children?: ReactNode }) {
  return (
    <p
      role="note"
      className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200"
    >
      <strong>An edge is not a win.</strong>{' '}
      {children ??
        'Results swing widely; losing sessions are normal even with perfect play. These figures come from this app’s simulator and are estimates with uncertainty.'}
    </p>
  );
}

export function Notice({
  children,
  tone = 'info',
}: {
  children: ReactNode;
  tone?: 'info' | 'warn' | 'good';
}) {
  const cls =
    tone === 'warn'
      ? 'border-red-300 bg-red-50 text-red-900 dark:border-red-800 dark:bg-red-950/40 dark:text-red-200'
      : tone === 'good'
        ? 'border-emerald-300 bg-emerald-50 text-emerald-900 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-200'
        : 'border-sky-300 bg-sky-50 text-sky-900 dark:border-sky-800 dark:bg-sky-950/40 dark:text-sky-200';
  return <div className={`rounded-lg border p-3 text-sm ${cls}`}>{children}</div>;
}

export function Loading({ what, done, total }: { what: string; done?: number; total?: number }) {
  return (
    <div className="card space-y-2" role="status" aria-live="polite">
      <p>{what}…</p>
      {total ? <ProgressBar value={(done ?? 0) / total} label={what} /> : null}
    </div>
  );
}

export function Segmented<T extends string | number>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: readonly { value: T; label: string }[];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className="inline-flex flex-wrap gap-1 rounded-xl bg-slate-200 p-1 dark:bg-slate-800"
    >
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          onClick={() => onChange(o.value)}
          className={`min-h-9 rounded-lg px-3 text-sm ${o.value === value ? 'bg-white font-semibold shadow dark:bg-slate-950' : ''}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
