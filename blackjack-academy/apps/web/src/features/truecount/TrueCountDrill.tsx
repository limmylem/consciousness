/**
 * True count drills: estimate decks remaining from a discard tray, convert
 * running count to true count with the chosen rounding, and combined drills
 * that end with the bet from a ramp.
 */
import { useMemo, useRef, useState } from 'react';
import {
  betFor,
  createRng,
  estimateDecksRemaining,
  ROUNDING_LABEL,
  trueCount,
  type RampEntry,
  type TrueCountRounding,
} from '@bja/engine';
import { useSettings } from '../../store/settings';
import { useProgress } from '../../store/progress';
import { CountInput } from '../../components/CountInput';
import { Notice, Page, Segmented, Stat } from '../../components/ui';
import { MASTERY } from '../../config/app';
import { pct } from '../../lib/format';

type Mode = 'tray' | 'convert' | 'combined';

/** Example ramp used in drills (a 1–12 spread). The bet ramp builder makes your own. */
export const DRILL_RAMP: RampEntry[] = [
  { tc: -100, units: 1 },
  { tc: 1, units: 2 },
  { tc: 2, units: 4 },
  { tc: 3, units: 8 },
  { tc: 4, units: 12 },
];

/** Discard tray: a stack of card edges whose height shows how many cards have been played. */
export function DiscardTray({
  played,
  totalDecks,
  markers,
}: {
  played: number;
  totalDecks: number;
  markers: boolean;
}) {
  const perDeck = 22;
  const H = totalDecks * perDeck + 16;
  const h = (played / 52) * perDeck;
  const lines = Math.round(played / 2);
  return (
    <svg
      viewBox={`0 0 120 ${H}`}
      className="h-56 w-auto"
      role="img"
      aria-label={markers ? `Discard tray with ${(played / 52).toFixed(1)} decks` : 'Discard tray'}
    >
      <rect
        x="20"
        y="4"
        width="80"
        height={H - 8}
        rx="4"
        fill="none"
        stroke="currentColor"
        strokeOpacity="0.5"
        strokeWidth="2"
      />
      <rect x="24" y={H - 6 - h} width="72" height={h} fill="#e2e8f0" />
      {Array.from({ length: lines }, (_, i) => (
        <line
          key={i}
          x1="24"
          x2="96"
          y1={H - 6 - (i / Math.max(1, lines)) * h}
          y2={H - 6 - (i / Math.max(1, lines)) * h}
          stroke="#94a3b8"
          strokeWidth="0.4"
        />
      ))}
      {markers &&
        Array.from({ length: totalDecks * 2 + 1 }, (_, i) => (
          <g key={i}>
            <line
              x1="102"
              x2={i % 2 ? 106 : 110}
              y1={H - 6 - i * (perDeck / 2)}
              y2={H - 6 - i * (perDeck / 2)}
              stroke="currentColor"
            />
            {i % 2 === 0 && (
              <text x="112" y={H - 3 - i * (perDeck / 2)} fontSize="7" fill="currentColor">
                {i / 2}
              </text>
            )}
          </g>
        ))}
    </svg>
  );
}

interface Prompt {
  played: number;
  rc: number;
}

export default function TrueCountDrill() {
  const rules = useSettings((s) => s.rules);
  const rounding = useSettings((s) => s.tcRounding);
  const step = useSettings((s) => s.deckStep);
  const set = useSettings((s) => s.set);
  const p = useProgress();
  const [mode, setMode] = useState<Mode>('convert');
  const [markers, setMarkers] = useState(true);
  const rng = useRef(createRng(Date.now() & 0xffffff));
  const total = Math.max(2, rules.decks);
  const make = (): Prompt => {
    const played = Math.round((0.1 + rng.current.next() * 0.7) * total * 52);
    const remainingDecks = (total * 52 - played) / 52;
    const rc = Math.round((rng.current.next() * 2 - 1) * Math.max(4, remainingDecks * 4));
    return { played, rc };
  };
  const [prompt, setPrompt] = useState<Prompt>(make);
  const [stage, setStage] = useState<'decks' | 'tc' | 'bet'>(mode === 'convert' ? 'tc' : 'decks');
  const [fb, setFb] = useState<string | null>(null);
  const [okAll, setOkAll] = useState(true);
  const [recent, setRecent] = useState<boolean[]>([]);
  const remaining = total * 52 - prompt.played;
  const exactDecks = remaining / 52;
  const given = estimateDecksRemaining(remaining, step);
  const accepted = useMemo(() => {
    // Any estimate within half a deck of the truth (at the chosen step) is accepted.
    const out: number[] = [];
    for (let d = step; d <= total; d += step)
      if (Math.abs(d - exactDecks) <= 0.5 + 1e-9) out.push(d);
    return out;
  }, [exactDecks, step, total]);
  const [deckAnswer, setDeckAnswer] = useState<number | null>(null);
  const tcFor = (d: number) => trueCount(prompt.rc, d, rounding);

  const next = (m: Mode = mode) => {
    setPrompt(make());
    setStage(m === 'convert' ? 'tc' : 'decks');
    setFb(null);
    setOkAll(true);
    setDeckAnswer(null);
  };

  const finish = (ok: boolean) => {
    if (mode !== 'tray') {
      const r = [...recent, ok].slice(-MASTERY.trueCountPrompts);
      setRecent(r);
      if (
        r.length >= MASTERY.trueCountPrompts &&
        r.filter(Boolean).length / r.length >= MASTERY.trueCountPass
      )
        p.pass(
          'truecount',
          `Passed true count: ${Math.round((r.filter(Boolean).length / r.length) * 100)}% over ${r.length} prompts`,
        );
    }
    p.answer('truecount', ok, 0);
  };

  const onDecks = (v: number) => {
    const ok = accepted.some((d) => Math.abs(d - v) < 1e-9);
    setDeckAnswer(v);
    setFb(
      ok
        ? `✓ About ${exactDecks.toFixed(2)} decks remain (${remaining} cards).`
        : `✗ About ${exactDecks.toFixed(2)} decks remain (${remaining} cards); ${accepted.join(' or ')} would be accepted.`,
    );
    if (mode === 'tray') finish(ok);
    else {
      setOkAll(ok);
      setStage('tc');
    }
  };

  const onTc = (v: number) => {
    const basis =
      mode === 'convert'
        ? [given]
        : deckAnswer !== null && accepted.includes(deckAnswer)
          ? [deckAnswer]
          : accepted;
    const want = tcFor(basis[0]);
    const ok = basis.some((d) => Math.abs(tcFor(d) - v) < 0.051);
    const msg = `${ok ? '✓' : '✗'} ${prompt.rc} ÷ ${basis[0]} = ${(prompt.rc / basis[0]).toFixed(2)} → ${rounding === 'exact' ? want.toFixed(1) : want} (${ROUNDING_LABEL[rounding].split(' (')[0].toLowerCase()}).`;
    if (mode === 'combined') {
      setOkAll((x) => x && ok);
      setFb(msg);
      setStage('bet');
    } else {
      setFb(msg);
      finish(ok);
    }
  };

  const onBet = (units: number) => {
    const d = deckAnswer !== null && accepted.includes(deckAnswer) ? deckAnswer : given;
    const want = betFor({ kind: 'ramp', ramp: DRILL_RAMP }, tcFor(d), 0, 1);
    const ok = units === want;
    setFb(
      `${ok ? '✓' : '✗'} At true count ${tcFor(d)} the ramp says ${want} unit${want > 1 ? 's' : ''}.`,
    );
    finish(okAll && ok);
    setStage('decks');
  };

  const acc = recent.length ? recent.filter(Boolean).length / recent.length : 0;
  const answered =
    fb !== null &&
    (mode === 'tray' ||
      (mode === 'convert' && stage === 'tc') ||
      (mode === 'combined' && stage === 'decks'));

  return (
    <Page
      title="True count"
      intro={
        <>
          True count = running count ÷ decks remaining. It tells you how rich the remaining cards
          are in tens and aces per deck. Shoe: {total} decks.
        </>
      }
    >
      <div className="flex flex-wrap gap-3">
        <Segmented
          label="Drill"
          value={mode}
          onChange={(m) => {
            setMode(m);
            next(m);
          }}
          options={[
            { value: 'tray', label: 'Decks remaining' },
            { value: 'convert', label: 'RC → TC' },
            { value: 'combined', label: 'Combined + bet' },
          ]}
        />
        <label className="flex items-center gap-2 text-sm">
          <span>Rounding</span>
          <select
            className="input !min-h-9"
            value={rounding}
            onChange={(e) => set({ tcRounding: e.target.value as TrueCountRounding })}
          >
            {(Object.keys(ROUNDING_LABEL) as TrueCountRounding[]).map((r) => (
              <option key={r} value={r}>
                {ROUNDING_LABEL[r]}
              </option>
            ))}
          </select>
        </label>
        <Segmented
          label="Estimate to"
          value={step}
          onChange={(v) => set({ deckStep: v })}
          options={[
            { value: 0.5, label: '½ deck' },
            { value: 0.25, label: '¼ deck' },
            { value: 1, label: '1 deck' },
          ]}
        />
        {mode !== 'convert' && (
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              className="size-4"
              checked={markers}
              onChange={(e) => setMarkers(e.target.checked)}
            />{' '}
            Tray markers
          </label>
        )}
      </div>

      <div className="card flex flex-wrap items-center gap-6">
        {mode !== 'convert' && (
          <div className="text-center">
            <DiscardTray played={prompt.played} totalDecks={total} markers={markers} />
            <p className="muted text-xs">Discard tray ({total}-deck shoe)</p>
          </div>
        )}
        <div className="space-y-3">
          {mode !== 'tray' && (
            <p className="text-2xl">
              Running count:{' '}
              <strong className="tabular-nums">
                {prompt.rc > 0 ? `+${prompt.rc}` : prompt.rc}
              </strong>
            </p>
          )}
          {mode === 'convert' && (
            <p className="text-2xl">
              Decks remaining: <strong>{given}</strong>
            </p>
          )}
          {!answered && stage === 'decks' && (
            <CountInput
              key={`d${prompt.played}`}
              label="Decks remaining"
              step={step}
              decimals
              onSubmit={onDecks}
            />
          )}
          {!answered && stage === 'tc' && (
            <CountInput
              key={`t${prompt.played}`}
              label="True count"
              decimals={rounding === 'exact'}
              step={rounding === 'exact' ? 0.1 : 1}
              onSubmit={onTc}
            />
          )}
          {!answered && stage === 'bet' && (
            <div className="space-y-1">
              <p className="label">
                Bet (units) using the drill ramp: below +1 → 1, +1 → 2, +2 → 4, +3 → 8, +4 or more →
                12
              </p>
              <div className="flex flex-wrap gap-2">
                {[1, 2, 4, 8, 12].map((u) => (
                  <button key={u} className="btn-ghost" onClick={() => onBet(u)}>
                    {u}
                  </button>
                ))}
              </div>
            </div>
          )}
          <p aria-live="polite" className="min-h-6 text-sm">
            {fb}
          </p>
          {answered && (
            <button className="btn-primary" autoFocus onClick={() => next()}>
              Next
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-2">
        <Stat
          label={`Last ${MASTERY.trueCountPrompts} (RC→TC, combined)`}
          value={recent.length ? pct(acc, 0) : '—'}
          hint={`${recent.length} answered`}
        />
        <Stat
          label="Pass mark"
          value={pct(MASTERY.trueCountPass, 0)}
          hint={`over ${MASTERY.trueCountPrompts} prompts`}
        />
        <Stat
          label="Stage"
          value={p.passed.truecount ? 'Passed' : 'In progress'}
          tone={p.passed.truecount ? 'good' : undefined}
        />
      </div>
      {p.passed.truecount && (
        <Notice tone="good">Stage 5 passed. Next: bet ramps and bankroll.</Notice>
      )}
      <details className="card text-sm">
        <summary className="cursor-pointer font-semibold">How to estimate decks remaining</summary>
        <p className="mt-2">
          Look at the discard tray, not the shoe: judge how many decks are in it to the nearest half
          deck, then subtract from the shoe size. Practise with markers on, then turn them off.
        </p>
      </details>
    </Page>
  );
}
