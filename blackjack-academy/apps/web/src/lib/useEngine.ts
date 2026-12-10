/** Hooks that fetch charts and house edges from the worker, cached in memory and IndexedDB. */
import { useEffect, useState } from 'react';
import { strategyKey, type Chart, type GeneratedIndex, type Rules } from '@bja/engine';
import { call } from '../workers/client';
import { load, save } from '../store/db';

const charts = new Map<string, Chart>();
const edges = new Map<string, number>();
const indices = new Map<string, GeneratedIndex[]>();

export async function fetchChart(rules: Rules): Promise<{ chart: Chart; playerEV: number }> {
  const key = strategyKey(rules);
  const c = charts.get(key);
  const e = edges.get(key);
  if (c && e !== undefined) return { chart: c, playerEV: e };
  const cached = await load<{ chart: Chart; playerEV: number }>(`cache:edge:${key}`);
  if (cached?.chart && cached.chart.model === 'finite') {
    charts.set(key, cached.chart);
    edges.set(key, cached.playerEV);
    return cached;
  }
  const r = await call({ type: 'edge', rules });
  charts.set(key, r.chart);
  edges.set(key, r.playerEV);
  void save(`cache:edge:${key}`, r);
  return r;
}

export function useChart(rules: Rules): {
  chart: Chart | null;
  playerEV: number | null;
  error: string | null;
} {
  const key = strategyKey(rules);
  const [state, setState] = useState<{
    key: string;
    chart: Chart | null;
    playerEV: number | null;
    error: string | null;
  }>(() => ({
    key,
    chart: charts.get(key) ?? null,
    playerEV: edges.get(key) ?? null,
    error: null,
  }));
  useEffect(() => {
    let live = true;
    fetchChart(rules).then(
      (r) => live && setState({ key, chart: r.chart, playerEV: r.playerEV, error: null }),
      (e: Error) => live && setState({ key, chart: null, playerEV: null, error: e.message }),
    );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  if (state.key !== key)
    return { chart: charts.get(key) ?? null, playerEV: edges.get(key) ?? null, error: null };
  return state;
}

export function useIndices(rules: Rules): GeneratedIndex[] | null {
  const key = strategyKey(rules);
  const [v, setV] = useState<GeneratedIndex[] | null>(indices.get(key) ?? null);
  useEffect(() => {
    let live = true;
    if (indices.has(key)) {
      setV(indices.get(key) ?? null);
      return;
    }
    call({ type: 'indices', rules }).then((r) => {
      indices.set(key, r);
      if (live) setV(r);
    });
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return v;
}
