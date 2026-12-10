import type {
  BetSpec,
  Chart,
  GeneratedIndex,
  RampEntry,
  Rules,
  SimResult,
  TrueCountRounding,
} from '@bja/engine';

export interface SimJob {
  rules: Rules;
  rounds: number;
  seed: number;
  bet: BetSpec;
  count?: boolean;
  useIndices?: boolean;
  sessionRounds?: number;
  rounding?: TrueCountRounding;
  deckStep?: number;
}

export interface RampJob {
  rules: Rules;
  bankroll: number;
  tableMin: number;
  tableMax: number;
  betStep: number;
  kellyMultiplier: number;
  rounds: number;
  seed: number;
}

export interface RampResult {
  ramp: RampEntry[];
  edgeByTc: Record<number, number>;
  roundsByTc: Record<number, number>;
  variance: number;
  flat: SimResult;
  result: SimResult;
}

export interface EdgeResultMsg {
  playerEV: number;
  chart: Chart;
}

export type Request =
  | { type: 'chart'; rules: Rules }
  | { type: 'edge'; rules: Rules }
  | { type: 'indices'; rules: Rules }
  | { type: 'sim'; job: SimJob }
  | { type: 'ramp'; job: RampJob };

export type ResponseFor<R extends Request['type']> = R extends 'chart'
  ? Chart
  : R extends 'edge'
    ? EdgeResultMsg
    : R extends 'indices'
      ? GeneratedIndex[]
      : R extends 'sim'
        ? SimResult
        : R extends 'ramp'
          ? RampResult
          : never;

export type WorkerMessage =
  | { id: number; kind: 'progress'; done: number; total: number; stage?: string }
  | { id: number; kind: 'result'; value: unknown }
  | { id: number; kind: 'error'; message: string };
