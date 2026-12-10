import { useEffect, useRef, useState } from 'react';

/** Signed integer entry that works without a minus key (mobile): −/+ steppers plus typing. */
export function CountInput({
  label,
  onSubmit,
  submitLabel = 'Submit',
  autoFocus = true,
  step = 1,
  decimals = false,
}: {
  label: string;
  onSubmit: (v: number) => void;
  submitLabel?: string;
  autoFocus?: boolean;
  step?: number;
  decimals?: boolean;
}) {
  const [text, setText] = useState('0');
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (autoFocus) ref.current?.focus();
    ref.current?.select();
  }, [autoFocus]);
  const value = Number(text.replace('−', '-'));
  const valid = text.trim() !== '' && Number.isFinite(value);
  const bump = (d: number) => setText(String(Math.round(((valid ? value : 0) + d) * 100) / 100));
  return (
    <form
      className="flex flex-wrap items-end gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        if (valid) onSubmit(value);
      }}
    >
      <label className="flex flex-col gap-1">
        <span className="label">{label}</span>
        <span className="flex items-center gap-1">
          <button
            type="button"
            className="btn-ghost !px-3"
            onClick={() => bump(-step)}
            aria-label="Decrease"
          >
            −
          </button>
          <input
            ref={ref}
            className="input w-24 text-center text-lg tabular-nums"
            inputMode={decimals ? 'decimal' : 'numeric'}
            value={text}
            onChange={(e) => setText(e.target.value.replace(/[^0-9.\-−+]/g, ''))}
            onKeyDown={(e) => {
              if (e.key === 'ArrowUp') {
                e.preventDefault();
                bump(step);
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                bump(-step);
              }
            }}
            aria-label={label}
          />
          <button
            type="button"
            className="btn-ghost !px-3"
            onClick={() => bump(step)}
            aria-label="Increase"
          >
            +
          </button>
        </span>
      </label>
      <button type="submit" className="btn-primary" disabled={!valid}>
        {submitLabel}
      </button>
    </form>
  );
}
