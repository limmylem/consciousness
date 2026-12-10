/// <reference lib="webworker" />
/** All heavy engine work runs here: charts, house edge, simulations, ramps. */
import {
  edgeByTc,
  finiteHouseEdge,
  finiteTwoCardEVs,
  generateFiniteChart,
  generateIndices,
  getChart,
  primeChartCache,
  recommendRamp,
  simulate,
  strategyKey,
  varianceFromSim,
  type Rules,
} from '@bja/engine';
import type { Request, RampResult, WorkerMessage } from './protocol';

const ctx = self as unknown as DedicatedWorkerGlobalScope;
const edges = new Map<string, number>();

function post(m: WorkerMessage) {
  ctx.postMessage(m);
}

function chartAndEdge(rules: Rules) {
  const key = strategyKey(rules);
  if (!edges.has(key)) {
    const hands = finiteTwoCardEVs(rules);
    const chart = generateFiniteChart(rules, hands);
    primeChartCache(chart);
    edges.set(key, finiteHouseEdge(rules, hands, chart).playerEV);
  }
  return { chart: getChart(rules), playerEV: edges.get(key) as number };
}

ctx.onmessage = (ev: MessageEvent<{ id: number; req: Request }>) => {
  const { id, req } = ev.data;
  const progress = (done: number, total: number, stage?: string) =>
    post({ id, kind: 'progress', done, total, stage });
  try {
    let value: unknown;
    switch (req.type) {
      case 'chart':
        value = chartAndEdge(req.rules).chart;
        break;
      case 'edge':
        value = chartAndEdge(req.rules);
        break;
      case 'indices':
        value = generateIndices(req.rules);
        break;
      case 'sim': {
        const j = req.job;
        const { chart } = chartAndEdge(j.rules);
        value = simulate({
          rules: j.rules,
          chart,
          rounds: j.rounds,
          seed: j.seed,
          bet: j.bet,
          count: j.count,
          indices: j.useIndices ? generateIndices(j.rules) : undefined,
          sessionRounds: j.sessionRounds,
          rounding: j.rounding,
          deckStep: j.deckStep,
          onProgress: (d, t) => progress(d, t),
          progressEvery: 20_000,
        });
        break;
      }
      case 'ramp': {
        const j = req.job;
        const { chart } = chartAndEdge(j.rules);
        const indices = generateIndices(j.rules);
        const flat = simulate({
          rules: j.rules,
          chart,
          rounds: j.rounds,
          seed: j.seed,
          bet: { kind: 'flat', units: 1 },
          count: true,
          indices,
          onProgress: (d, t) => progress(d, 2 * t, 'Measuring the edge at each true count'),
          progressEvery: 20_000,
        });
        const { edge, rounds } = edgeByTc(flat, Math.max(500, Math.round(j.rounds / 400)));
        const variance = varianceFromSim(flat);
        const ramp = recommendRamp({
          edgeByTc: edge,
          variance,
          bankroll: j.bankroll,
          tableMin: j.tableMin,
          tableMax: j.tableMax,
          kellyMultiplier: j.kellyMultiplier,
          betStep: j.betStep,
        });
        const result = simulate({
          rules: j.rules,
          chart,
          rounds: j.rounds,
          seed: j.seed + 1,
          bet: { kind: 'ramp', ramp },
          indices,
          onProgress: (d, t) => progress(t + d, 2 * t, 'Simulating the recommended ramp'),
          progressEvery: 20_000,
        });
        const out: RampResult = {
          ramp,
          edgeByTc: edge,
          roundsByTc: rounds,
          variance,
          flat,
          result,
        };
        value = out;
        break;
      }
    }
    post({ id, kind: 'result', value });
  } catch (e) {
    post({ id, kind: 'error', message: e instanceof Error ? e.message : String(e) });
  }
};
