/**
 * Risk and bankroll maths from simulated per-round statistics.
 * All inputs (mean, SD per round) should come from `simulate`.
 */
import type { RampEntry, SimResult } from './sim';

/** Standard normal CDF (Abramowitz–Stegun 7.1.26 via erf). */
export function normalCdf(z: number): number {
  const t = 1 / (1 + (0.3275911 * Math.abs(z)) / Math.SQRT2);
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-(z * z) / 2);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

/** Inverse normal CDF (Acklam's approximation). */
export function normalQuantile(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [
    -39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716,
    2.506628277459239,
  ];
  const b = [
    -54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972,
    -13.28068155288572,
  ];
  const c = [
    -0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734,
    4.374664141464968, 2.938163982698783,
  ];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  if (p < pl) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }
  if (p > 1 - pl) return -normalQuantile(1 - p);
  const q = p - 0.5;
  const r = q * q;
  return (
    ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
  );
}

/**
 * Risk of ruin for a bankroll of `bankroll` units with a per-round mean and
 * SD (continuous diffusion approximation). 1 when the mean is ≤ 0.
 */
export function riskOfRuin(meanPerRound: number, sdPerRound: number, bankroll: number): number {
  if (meanPerRound <= 0) return 1;
  if (sdPerRound <= 0) return 0;
  return Math.min(1, Math.exp((-2 * meanPerRound * bankroll) / (sdPerRound * sdPerRound)));
}

/** Bankroll (units) needed for a target risk of ruin. Infinity when the mean is ≤ 0. */
export function bankrollForRor(meanPerRound: number, sdPerRound: number, ror: number): number {
  if (meanPerRound <= 0) return Infinity;
  return (-Math.log(ror) * sdPerRound * sdPerRound) / (2 * meanPerRound);
}

/** n0: rounds needed for the expected result to equal one standard deviation. */
export function nZero(meanPerRound: number, sdPerRound: number): number {
  if (meanPerRound <= 0) return Infinity;
  return (sdPerRound / meanPerRound) ** 2;
}

/** Probability of finishing `rounds` rounds behind (normal approximation). */
export function probLosing(meanPerRound: number, sdPerRound: number, rounds: number): number {
  if (sdPerRound <= 0) return meanPerRound < 0 ? 1 : 0;
  return normalCdf((-meanPerRound * rounds) / (sdPerRound * Math.sqrt(rounds)));
}

export interface HourlyStats {
  handsPerHour: number;
  meanPerHour: number;
  sdPerHour: number;
  /** 95% CI for the expected hourly result (from the simulation's CI). */
  meanPerHourCi: [number, number];
}

export function hourly(
  sim: Pick<SimResult, 'meanPerRound' | 'sdPerRound' | 'ci95'>,
  handsPerHour: number,
): HourlyStats {
  return {
    handsPerHour,
    meanPerHour: sim.meanPerRound * handsPerHour,
    sdPerHour: sim.sdPerRound * Math.sqrt(handsPerHour),
    meanPerHourCi: [sim.ci95[0] * handsPerHour, sim.ci95[1] * handsPerHour],
  };
}

export interface FanPoint {
  hour: number;
  /** Result at each percentile in `FAN_PERCENTILES`. */
  values: number[];
}

export const FAN_PERCENTILES = [5, 25, 50, 75, 95] as const;

/** Percentile bands of the cumulative result after each hour (normal approximation). */
export function fanChart(
  meanPerRound: number,
  sdPerRound: number,
  handsPerHour: number,
  hours: number,
): FanPoint[] {
  const z = FAN_PERCENTILES.map((p) => normalQuantile(p / 100));
  const out: FanPoint[] = [];
  for (let h = 0; h <= hours; h++) {
    const n = h * handsPerHour;
    const m = meanPerRound * n;
    const s = sdPerRound * Math.sqrt(n);
    out.push({ hour: h, values: z.map((zz) => m + zz * s) });
  }
  return out;
}

/**
 * Kelly betting: for a small edge `e` and per-round variance `v` (both per unit
 * bet), the growth-optimal fraction of bankroll to bet is about e / v.
 */
export function kellyFraction(edge: number, variance: number): number {
  if (edge <= 0 || variance <= 0) return 0;
  return edge / variance;
}

export interface RampInputs {
  /** Edge per unit bet at each integer true count (from a flat-bet counting sim). */
  edgeByTc: Record<number, number>;
  /** Variance per unit bet (per round). */
  variance: number;
  bankroll: number;
  tableMin: number;
  tableMax: number;
  /** Fraction of full Kelly (e.g. 0.5 for half Kelly). */
  kellyMultiplier: number;
  /** Bets are rounded down to a multiple of this amount. */
  betStep: number;
}

/**
 * Recommend a bet ramp: at each true count with a positive edge, bet the
 * fractional-Kelly amount, rounded down to the bet step and clamped to the
 * table limits; otherwise bet the table minimum. Ramps never decrease as the
 * count rises. Amounts are in currency; ramp entries are in table-min units.
 */
export function recommendRamp(inp: RampInputs): RampEntry[] {
  const tcs = Object.keys(inp.edgeByTc)
    .map(Number)
    .sort((a, b) => a - b);
  const out: RampEntry[] = [];
  let prev = inp.tableMin;
  for (const tc of tcs) {
    const e = inp.edgeByTc[tc];
    let bet = inp.tableMin;
    if (e > 0) {
      const raw = kellyFraction(e, inp.variance) * inp.kellyMultiplier * inp.bankroll;
      bet = Math.floor(raw / inp.betStep) * inp.betStep;
    }
    bet = Math.max(prev, Math.min(inp.tableMax, Math.max(inp.tableMin, bet)));
    prev = bet;
    const units = bet / inp.tableMin;
    if (out.length === 0 || out[out.length - 1].units !== units) out.push({ tc, units });
  }
  if (out.length === 0) out.push({ tc: -100, units: 1 });
  out[0] = { tc: -100, units: out[0].units };
  return out;
}

/** Edge per unit by integer true count from a flat-bet counting simulation. */
export function edgeByTc(
  sim: SimResult,
  minRounds = 2000,
): { edge: Record<number, number>; rounds: Record<number, number> } {
  const edge: Record<number, number> = {};
  const rounds: Record<number, number> = {};
  for (const [k, b] of Object.entries(sim.byTc)) {
    if (b.rounds < minRounds) continue;
    edge[Number(k)] = b.perUnit / b.rounds;
    rounds[Number(k)] = b.rounds;
  }
  return { edge, rounds };
}

/** Variance per round per unit bet from a flat-bet simulation. */
export function varianceFromSim(sim: SimResult): number {
  const unit = sim.avgInitialBet || 1;
  return (sim.sdPerRound / unit) ** 2;
}

export interface RiskSummary {
  meanPerRound: number;
  sdPerRound: number;
  hourly: HourlyStats;
  n0: number;
  riskOfRuin: number;
  /** Chance of being behind after `sessionHours` hours. */
  probLosingSession: number;
  sessionHours: number;
}

export function summarizeRisk(
  sim: SimResult,
  bankrollUnits: number,
  handsPerHour: number,
  sessionHours: number,
): RiskSummary {
  return {
    meanPerRound: sim.meanPerRound,
    sdPerRound: sim.sdPerRound,
    hourly: hourly(sim, handsPerHour),
    n0: nZero(sim.meanPerRound, sim.sdPerRound),
    riskOfRuin: riskOfRuin(sim.meanPerRound, sim.sdPerRound, bankrollUnits),
    probLosingSession: probLosing(sim.meanPerRound, sim.sdPerRound, handsPerHour * sessionHours),
    sessionHours,
  };
}
