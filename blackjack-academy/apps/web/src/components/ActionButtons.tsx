import { useEffect } from 'react';
import type { Action } from '@bja/engine';
import { ACTION_KEY, ACTION_LABEL } from '../lib/format';

const ORDER: Action[] = ['hit', 'stand', 'double', 'split', 'surrender'];
const CODE: Record<Action, string> = {
  hit: 'H',
  stand: 'S',
  double: 'D',
  split: 'P',
  surrender: 'R',
};

/** Action buttons with keyboard shortcuts H, S, D, P, R. */
export function ActionButtons({
  legal,
  onAction,
  disabled = false,
  show = ORDER,
}: {
  legal: readonly Action[];
  onAction: (a: Action) => void;
  disabled?: boolean;
  show?: readonly Action[];
}) {
  useEffect(() => {
    if (disabled) return;
    const on = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT'))
        return;
      const k = e.key.toUpperCase();
      const a = ORDER.find((x) => ACTION_KEY[x] === k);
      if (a && legal.includes(a)) {
        e.preventDefault();
        onAction(a);
      }
    };
    window.addEventListener('keydown', on);
    return () => window.removeEventListener('keydown', on);
  }, [legal, onAction, disabled]);
  return (
    <div className="grid grid-cols-5 gap-2" role="group" aria-label="Actions">
      {show.map((a) => (
        <button
          key={a}
          type="button"
          disabled={disabled || !legal.includes(a)}
          onClick={() => onAction(a)}
          className={`btn code-${CODE[a]} flex-col !gap-0 !px-1 text-sm font-semibold sm:text-base`}
          aria-keyshortcuts={ACTION_KEY[a]}
        >
          <span>{ACTION_LABEL[a]}</span>
          <span className="text-xs opacity-75">{ACTION_KEY[a]}</span>
        </button>
      ))}
    </div>
  );
}
