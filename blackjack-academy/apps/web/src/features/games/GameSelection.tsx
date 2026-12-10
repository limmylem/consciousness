/** Game selection: rules in, house edge + warnings + counting suitability out. */
import { useEffect, useState } from 'react';
import {
  countingRating,
  describeRules,
  gameWarnings,
  RULE_PRESETS,
  type Rules,
  type SimResult,
} from '@bja/engine';
import { useSettings } from '../../store/settings';
import { fetchChart } from '../../lib/useEngine';
import { call } from '../../workers/client';
import { Loading, Notice, Page, RiskNote, Stat } from '../../components/ui';
import { pct } from '../../lib/format';
import { DRILL_RAMP } from '../truecount/TrueCountDrill';
import { RulesForm } from '../settings/RulesForm';

export default function GameSelection() {
  const current = useSettings((s) => s.rules);
  const setSettings = useSettings((s) => s.set);
  const [rules, setRules] = useState<Rules>(current);
  const [edge, setEdge] = useState<{ key: string; ev: number } | null>(null);
  const [sim, setSim] = useState<SimResult | null>(null);
  const [busy, setBusy] = useState(false);
  const key = describeRules(rules) + rules.maxSplitHands + rules.penetration;
  useEffect(() => {
    let live = true;
    setSim(null);
    fetchChart(rules).then((r) => live && setEdge({ key, ev: r.playerEV }));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  const warnings = gameWarnings(rules);
  const ev = edge?.key === key ? edge.ev : null;
  const rating = ev !== null ? countingRating(rules, ev) : null;
  const simulate = async () => {
    setBusy(true);
    try {
      setSim(
        await call({
          type: 'sim',
          job: {
            rules,
            rounds: 300_000,
            seed: 31,
            bet: { kind: 'ramp', ramp: DRILL_RAMP },
            useIndices: true,
          },
        }),
      );
    } finally {
      setBusy(false);
    }
  };
  return (
    <Page
      title="Game selection"
      intro="Enter a table's rules. Rules and conditions matter more than anything you do at the table."
    >
      <div className="flex flex-wrap gap-2">
        {RULE_PRESETS.map((p) => (
          <button
            key={p.id}
            className="btn-ghost !min-h-9 text-xs"
            onClick={() => setRules(p.rules)}
            title={p.description}
          >
            {p.name}
          </button>
        ))}
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="card">
          <RulesForm rules={rules} onChange={setRules} showTableConditions />
        </section>
        <section className="space-y-3">
          {ev === null ? (
            <Loading what="Computing the house edge" />
          ) : (
            <div className="card space-y-3">
              <h2 className="font-semibold">{describeRules(rules)}</h2>
              <div className="grid grid-cols-2 gap-2">
                <Stat
                  label="House edge, perfect basic strategy"
                  value={pct(-ev, 2)}
                  hint="Computed by this app's solver"
                  tone={-ev > 0.01 ? 'bad' : -ev > 0.005 ? 'warn' : undefined}
                />
                <Stat
                  label="Counting suitability"
                  value={`${rating!.score}/100`}
                  hint={rating!.label}
                  tone={rating!.score === 0 ? 'bad' : rating!.score >= 55 ? 'good' : 'warn'}
                />
              </div>
              {warnings.length > 0 && (
                <ul className="space-y-1">
                  {warnings.map((w, i) => (
                    <li key={i}>
                      <Notice tone={w.severity === 'info' ? 'info' : 'warn'}>
                        <strong>
                          {w.severity === 'severe'
                            ? 'Avoid: '
                            : w.severity === 'warning'
                              ? 'Warning: '
                              : ''}
                        </strong>
                        {w.text}
                      </Notice>
                    </li>
                  ))}
                </ul>
              )}
              <details className="text-sm">
                <summary className="cursor-pointer">How the rating is worked out</summary>
                <ul className="mt-1 list-disc pl-5">
                  {rating!.reasons.map((r) => (
                    <li key={r}>{r}</li>
                  ))}
                </ul>
                <p className="muted mt-1">
                  The rating is a rule of thumb (documented weights). For a real figure, simulate a
                  counter at this table.
                </p>
              </details>
              <div className="flex flex-wrap gap-2">
                <button
                  className="btn-ghost"
                  onClick={simulate}
                  disabled={busy || rules.shuffle === 'csm'}
                >
                  Simulate a counter here (1–12 ramp)
                </button>
                <button
                  className="btn-ghost"
                  onClick={() => setSettings({ rules, presetId: null })}
                >
                  Train with these rules
                </button>
              </div>
              {busy && <Loading what="Simulating 300,000 rounds" />}
              {sim && (
                <>
                  <Stat
                    label="Counter's edge (Hi-Lo, 1–12 ramp, indices)"
                    value={pct(sim.edgePerInitialBet, 2)}
                    hint={`95% CI ${pct(sim.ci95Edge[0], 2)} to ${pct(sim.ci95Edge[1], 2)}, ${sim.rounds.toLocaleString()} rounds`}
                  />
                  <RiskNote />
                </>
              )}
            </div>
          )}
          <div className="card space-y-2 text-sm">
            <h2 className="font-semibold">Why online blackjack cannot be counted</h2>
            <p>
              Counting works because the cards already dealt change what is left in the shoe. Online
              games (software and most live-dealer streams) shuffle after every hand or use a fresh
              virtual shoe, so there is nothing left to track: every hand starts from a full shoe
              and the count is always zero. Continuous shuffling machines in casinos do the same
              thing by returning cards to the machine after each round.
            </p>
            <p>
              Shallow penetration has a similar but milder effect: the high counts that make
              counting worthwhile appear mostly deep in the shoe, and the cut card stops the deal
              before they arrive.
            </p>
          </div>
        </section>
      </div>
      {current !== rules && (
        <p className="muted text-sm">Training rules are still {describeRules(current)}.</p>
      )}
    </Page>
  );
}
