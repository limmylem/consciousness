/** Honest explainer: progression systems change the shape of results, not the edge. */
import { useState } from 'react';
import { DEFAULT_RULES, type SimResult } from '@bja/engine';
import { call } from '../../workers/client';
import { Histogram } from '../../components/Charts';
import { Loading, Page, RiskNote, Stat } from '../../components/ui';
import { money, pct } from '../../lib/format';

const SESSION = 100;
const ROUNDS = 300_000;

export default function Martingale() {
  const [res, setRes] = useState<{ flat: SimResult; mart: SimResult } | null>(null);
  const [busy, setBusy] = useState(false);
  const run = async () => {
    setBusy(true);
    const rules = { ...DEFAULT_RULES };
    const [flat, mart] = await Promise.all([
      call({
        type: 'sim',
        job: {
          rules,
          rounds: ROUNDS,
          seed: 99,
          bet: { kind: 'flat', units: 1 },
          sessionRounds: SESSION,
        },
      }),
      call({
        type: 'sim',
        job: {
          rules,
          rounds: ROUNDS,
          seed: 99,
          bet: { kind: 'martingale', base: 1, max: 100 },
          sessionRounds: SESSION,
        },
      }),
    ]);
    setRes({ flat, mart });
    setBusy(false);
  };
  const stats = (s: SimResult) => ({
    won: s.sessions.filter((x) => x > 0).length / s.sessions.length,
    avg: s.sessions.reduce((a, b) => a + b, 0) / s.sessions.length,
    worst: Math.min(...s.sessions),
    perWagered: s.net / s.totalWagered,
  });
  return (
    <Page
      title="Why betting systems fail"
      intro="The Martingale doubles the bet after every loss so that one win recovers everything. It feels safe because it wins most sessions. Here is what the simulator shows."
    >
      <div className="card space-y-2 text-sm">
        <p>
          Setup: basic strategy at 6 decks S17 DAS LS. Flat bettor bets 1 unit every hand.
          Martingale bettor starts at 1 unit, doubles after each loss, and is capped by a table
          maximum of 100 units. {ROUNDS.toLocaleString()} rounds in sessions of {SESSION} hands,
          same cards for both.
        </p>
        <button className="btn-primary" onClick={run} disabled={busy}>
          Run the simulation
        </button>
      </div>
      {busy && <Loading what="Simulating" />}
      {res && (
        <>
          <div className="grid gap-4 md:grid-cols-2">
            {(['flat', 'mart'] as const).map((k) => {
              const s = stats(res[k]);
              return (
                <section key={k} className="card space-y-2">
                  <h2 className="font-semibold">{k === 'flat' ? 'Flat betting' : 'Martingale'}</h2>
                  <div className="grid grid-cols-2 gap-2">
                    <Stat label="Sessions won" value={pct(s.won, 0)} />
                    <Stat label="Average session" value={`${money(s.avg)} units`} tone="bad" />
                    <Stat label="Worst session" value={`${money(s.worst)} units`} tone="bad" />
                    <Stat
                      label="Result per unit wagered"
                      value={pct(s.perWagered, 2)}
                      hint={`CI on edge ${pct(res[k].ci95Edge[0], 2)} to ${pct(res[k].ci95Edge[1], 2)} per initial bet`}
                    />
                  </div>
                  <Histogram
                    values={res[k].sessions}
                    label={`${k === 'flat' ? 'Flat' : 'Martingale'} session results`}
                  />
                </section>
              );
            })}
          </div>
          <RiskNote>
            The Martingale wins more sessions, but each loss is huge, and the average session is
            worse because more money is wagered. Per unit wagered, both lose at about the house
            edge: no betting pattern can change the expected value of the hands themselves. Only
            information (counting) changes the edge.
          </RiskNote>
        </>
      )}
    </Page>
  );
}
