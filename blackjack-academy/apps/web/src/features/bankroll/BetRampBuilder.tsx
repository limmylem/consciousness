/**
 * Bet ramp builder: recommends a fractional-Kelly ramp from a counting
 * simulation, then simulates it and reports win rate, SD, n0, risk of ruin,
 * losing-session probability and a fan chart. Every number comes from the
 * engine; a profit estimate is never shown without the risk next to it.
 */
import { useState } from 'react';
import {
  betFor,
  describeRules,
  fanChart,
  hourly,
  nZero,
  probLosing,
  riskOfRuin,
  type RampEntry,
  type SimResult,
} from '@bja/engine';
import { useSettings } from '../../store/settings';
import { useProgress } from '../../store/progress';
import { call, cancelLane } from '../../workers/client';
import type { RampResult } from '../../workers/protocol';
import { FanChart } from '../../components/Charts';
import { Loading, Notice, Page, RiskNote, Segmented, Stat } from '../../components/ui';
import { HANDS_PER_HOUR, SIM_DEFAULTS } from '../../config/app';
import { money, num, pct } from '../../lib/format';

interface Inputs {
  bankroll: number;
  tableMin: number;
  tableMax: number;
  betStep: number;
  kelly: number;
  rounds: number;
  sessionHours: number;
  horizon: number;
}

function NumberField({
  label,
  value,
  onChange,
  min = 0,
  step = 1,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min?: number;
  step?: number;
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="label">{label}</span>
      <input
        className="input"
        type="number"
        inputMode="numeric"
        min={min}
        step={step}
        value={value}
        onChange={(e) => onChange(Math.max(min, Number(e.target.value) || 0))}
      />
    </label>
  );
}

export default function BetRampBuilder() {
  const rules = useSettings((s) => s.rules);
  const log = useProgress((p) => p.log);
  const [inp, setInp] = useState<Inputs>({
    bankroll: 10000,
    tableMin: 10,
    tableMax: 200,
    betStep: 5,
    kelly: 0.5,
    rounds: SIM_DEFAULTS.rounds,
    sessionHours: SIM_DEFAULTS.sessionHours,
    horizon: SIM_DEFAULTS.fanHours,
  });
  const [busy, setBusy] = useState<{ done: number; total: number; stage?: string } | null>(null);
  const [rec, setRec] = useState<RampResult | null>(null);
  const [ramp, setRamp] = useState<RampEntry[] | null>(null);
  const [custom, setCustom] = useState<SimResult | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const upd = (patch: Partial<Inputs>) => setInp((x) => ({ ...x, ...patch }));

  const recommend = async () => {
    setErr(null);
    setCustom(null);
    setBusy({ done: 0, total: 1 });
    try {
      const r = await call(
        {
          type: 'ramp',
          job: {
            rules,
            bankroll: inp.bankroll,
            tableMin: inp.tableMin,
            tableMax: inp.tableMax,
            betStep: inp.betStep,
            kellyMultiplier: inp.kelly,
            rounds: inp.rounds,
            seed: 4242,
          },
        },
        (done, total, stage) => setBusy({ done, total, stage }),
      );
      setRec(r);
      setRamp(r.ramp);
      log('bankroll', `Built a bet ramp (${describeRules(rules)}, bankroll ${inp.bankroll})`);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const simulateCustom = async () => {
    if (!ramp) return;
    setBusy({ done: 0, total: 1 });
    try {
      const r = await call(
        {
          type: 'sim',
          job: {
            rules,
            rounds: inp.rounds,
            seed: 777,
            bet: { kind: 'ramp', ramp },
            useIndices: true,
          },
        },
        (done, total) => setBusy({ done, total, stage: 'Simulating your ramp' }),
      );
      setCustom(r);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const result = custom ?? rec?.result ?? null;
  const unit = inp.tableMin;
  const bankUnits = inp.bankroll / unit;

  return (
    <Page
      title="Bet ramp, bankroll and risk"
      intro={
        <>
          Rules: {describeRules(rules)} (
          <a className="underline" href="#/settings">
            change
          </a>
          ). A ramp raises your bet when the true count is high. All figures below are from this
          app's simulator, in {''}practice-chip terms, with uncertainty.
        </>
      }
    >
      {rules.shuffle === 'csm' && (
        <Notice tone="warn">
          These rules use a continuous shuffler. There is no count to bet on: any ramp just changes
          how much you lose.
        </Notice>
      )}
      <section className="card grid grid-cols-2 gap-3 sm:grid-cols-4">
        <NumberField
          label="Bankroll"
          value={inp.bankroll}
          onChange={(v) => upd({ bankroll: v })}
          min={1}
          step={100}
        />
        <NumberField
          label="Table minimum"
          value={inp.tableMin}
          onChange={(v) => upd({ tableMin: v })}
          min={1}
        />
        <NumberField
          label="Table maximum"
          value={inp.tableMax}
          onChange={(v) => upd({ tableMax: v })}
          min={1}
          step={10}
        />
        <NumberField
          label="Bet step"
          value={inp.betStep}
          onChange={(v) => upd({ betStep: v })}
          min={1}
        />
        <div className="col-span-2 space-y-1">
          <span className="label block">Fraction of Kelly</span>
          <Segmented
            label="Fraction of Kelly"
            value={inp.kelly}
            onChange={(v) => upd({ kelly: v })}
            options={[
              { value: 0.25, label: '¼' },
              { value: 0.5, label: '½' },
              { value: 1, label: 'Full' },
            ]}
          />
        </div>
        <div className="col-span-2 space-y-1">
          <span className="label block">Rounds to simulate</span>
          <Segmented
            label="Rounds to simulate"
            value={inp.rounds}
            onChange={(v) => upd({ rounds: v })}
            options={[
              { value: SIM_DEFAULTS.quickRounds, label: '150k (quick)' },
              { value: SIM_DEFAULTS.rounds, label: '400k' },
              { value: 1_000_000, label: '1M' },
            ]}
          />
        </div>
        <NumberField
          label="Session length (hours)"
          value={inp.sessionHours}
          onChange={(v) => upd({ sessionHours: v })}
          min={1}
        />
        <NumberField
          label="Fan chart horizon (hours)"
          value={inp.horizon}
          onChange={(v) => upd({ horizon: v })}
          min={1}
          step={10}
        />
        <div className="col-span-2 flex items-end gap-2">
          <button
            className="btn-primary"
            onClick={recommend}
            disabled={!!busy || inp.tableMax < inp.tableMin}
          >
            Recommend a ramp
          </button>
          {busy && (
            <button
              className="btn-ghost"
              onClick={() => {
                cancelLane('sim');
                setBusy(null);
              }}
            >
              Cancel
            </button>
          )}
        </div>
      </section>
      {err && err !== 'cancelled' && <Notice tone="warn">{err}</Notice>}
      {busy && <Loading what={busy.stage ?? 'Simulating'} done={busy.done} total={busy.total} />}

      {rec && ramp && (
        <section className="grid gap-4 lg:grid-cols-2">
          <div className="card space-y-2">
            <h2 className="font-semibold">Your ramp</h2>
            <p className="muted text-sm">
              Recommended at {inp.kelly === 1 ? 'full' : inp.kelly === 0.5 ? 'half' : 'quarter'}{' '}
              Kelly: bet ≈ fraction × (edge ÷ variance) × bankroll, rounded down to the bet step and
              kept within table limits. Edit and re-simulate if you like.
            </p>
            <table className="w-full text-sm">
              <thead>
                <tr>
                  <th className="text-left">True count</th>
                  <th className="text-right">Bet (chips)</th>
                </tr>
              </thead>
              <tbody>
                {ramp.map((e, i) => (
                  <tr key={i}>
                    <td>{i === 0 ? `below +${ramp[1]?.tc ?? '∞'}` : `+${e.tc} and above`}</td>
                    <td className="text-right">
                      <input
                        aria-label={`Bet at true count ${e.tc}`}
                        className="input !min-h-8 w-24 text-right"
                        type="number"
                        min={inp.tableMin}
                        max={inp.tableMax}
                        step={inp.betStep}
                        value={e.units * unit}
                        onChange={(ev) =>
                          setRamp(
                            ramp.map((x, j) =>
                              j === i
                                ? { ...x, units: Math.max(1, Number(ev.target.value) / unit) }
                                : x,
                            ),
                          )
                        }
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-sm">Spread: 1 to {num(Math.max(...ramp.map((e) => e.units)), 1)}.</p>
            <button className="btn-ghost" onClick={simulateCustom} disabled={!!busy}>
              Simulate this ramp
            </button>
          </div>
          <div className="card space-y-2">
            <h2 className="font-semibold">Edge by true count (flat-bet simulation)</h2>
            <table className="w-full text-sm tabular-nums">
              <thead>
                <tr>
                  <th className="text-left">TC</th>
                  <th className="text-right">Edge</th>
                  <th className="text-right">Rounds</th>
                  <th className="text-right">Bet</th>
                </tr>
              </thead>
              <tbody>
                {Object.keys(rec.edgeByTc)
                  .map(Number)
                  .sort((a, b) => a - b)
                  .map((tc) => (
                    <tr
                      key={tc}
                      className={
                        rec.edgeByTc[tc] > 0 ? 'text-emerald-700 dark:text-emerald-400' : ''
                      }
                    >
                      <td>{tc > 0 ? `+${tc}` : tc}</td>
                      <td className="text-right">{pct(rec.edgeByTc[tc], 2)}</td>
                      <td className="text-right">{num(rec.roundsByTc[tc])}</td>
                      <td className="text-right">
                        {betFor({ kind: 'ramp', ramp }, tc, 0, 1) * unit}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
            <p className="muted text-xs">
              Variance per round per unit bet: {rec.variance.toFixed(2)}. Edges at extreme counts
              rest on fewer rounds and are less certain.
            </p>
          </div>
        </section>
      )}

      {result && (
        <RiskPanel
          sim={result}
          unit={unit}
          bankUnits={bankUnits}
          inp={inp}
          label={custom ? 'Your edited ramp' : 'Recommended ramp'}
        />
      )}

      <section className="card space-y-2 text-sm">
        <h2 className="font-semibold">Kelly, n0 and why bankrolls must be large</h2>
        <p>
          <strong>Kelly betting</strong> sizes each bet as a fraction of bankroll equal to edge ÷
          variance. It grows a bankroll fastest in the long run, but full Kelly has huge swings;
          most players use half Kelly or less.
        </p>
        <p>
          <strong>n0</strong> is the number of rounds after which the expected result equals one
          standard deviation of luck. Before n0 rounds, luck dominates; it is usually tens of
          thousands of rounds — hundreds of hours.
        </p>
        <p>
          <strong>Risk of ruin</strong> is the chance of losing the whole bankroll before the edge
          shows. Small edges and large swings mean you need hundreds of maximum bets in reserve to
          keep it low.
        </p>
        <p>
          See also:{' '}
          <a className="underline" href="#/martingale">
            why progression systems like the Martingale fail
          </a>
          .
        </p>
      </section>
    </Page>
  );
}

function RiskPanel({
  sim,
  unit,
  bankUnits,
  inp,
  label,
}: {
  sim: SimResult;
  unit: number;
  bankUnits: number;
  inp: Inputs;
  label: string;
}) {
  const h = hourly(sim, HANDS_PER_HOUR);
  const ror = riskOfRuin(sim.meanPerRound, sim.sdPerRound, bankUnits);
  const n0 = nZero(sim.meanPerRound, sim.sdPerRound);
  const lose = probLosing(sim.meanPerRound, sim.sdPerRound, HANDS_PER_HOUR * inp.sessionHours);
  const lose100 = probLosing(sim.meanPerRound, sim.sdPerRound, HANDS_PER_HOUR * 100);
  const fan = fanChart(sim.meanPerRound * unit, sim.sdPerRound * unit, HANDS_PER_HOUR, inp.horizon);
  return (
    <section className="card space-y-3" aria-labelledby="risk-h">
      <h2 id="risk-h" className="font-semibold">
        {label}: what to expect
      </h2>
      <RiskNote />
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat
          label="Expected per hour"
          value={`${money(h.meanPerHour * unit)}`}
          hint={`95% CI ${money(h.meanPerHourCi[0] * unit)} to ${money(h.meanPerHourCi[1] * unit)}`}
          tone={h.meanPerHour > 0 ? undefined : 'bad'}
        />
        <Stat label="SD per hour" value={money(h.sdPerHour * unit)} hint="Typical hourly swing" />
        <Stat
          label="Risk of ruin"
          value={pct(ror, 1)}
          hint={`Bankroll ${money(inp.bankroll)}`}
          tone={ror > 0.1 ? 'bad' : ror > 0.02 ? 'warn' : 'good'}
        />
        <Stat
          label={`Losing a ${inp.sessionHours}-hour session`}
          value={pct(lose, 0)}
          tone="warn"
        />
        <Stat label="Behind after 100 hours" value={pct(lose100, 0)} tone="warn" />
        <Stat
          label="n0"
          value={Number.isFinite(n0) ? `${num(n0)} rounds` : 'never'}
          hint={Number.isFinite(n0) ? `≈ ${num(n0 / HANDS_PER_HOUR)} hours` : 'No edge'}
        />
        <Stat
          label="Edge per initial bet"
          value={pct(sim.edgePerInitialBet, 2)}
          hint={`CI ${pct(sim.ci95Edge[0], 2)} to ${pct(sim.ci95Edge[1], 2)}`}
        />
        <Stat
          label="Average bet"
          value={money(sim.avgInitialBet * unit)}
          hint={`${num(sim.rounds)} rounds simulated`}
        />
      </div>
      <FanChart points={fan} />
      <p className="muted text-xs">
        Hands per hour: {HANDS_PER_HOUR} (config). Risk of ruin uses the continuous approximation
        exp(−2·mean·bankroll/variance) and assumes you never change bet sizes as the bankroll moves.
      </p>
    </section>
  );
}
