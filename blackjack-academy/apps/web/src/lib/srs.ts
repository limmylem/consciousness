/**
 * Spaced repetition with Leitner boxes (D-009). A correct answer moves an
 * item up one box; a miss sends it back to box 0. Each box has a review
 * interval; weaker (lower box, more misses) items are sampled more often.
 */
import { SRS_INTERVALS_MS } from '../config/app';
import type { Rng } from '@bja/engine';

export interface SrsItem {
  box: number;
  due: number;
  seen: number;
  correct: number;
  /** Exponential moving average of response time (ms). */
  avgMs: number;
  lastAt: number;
}

export function newItem(now: number): SrsItem {
  return { box: 0, due: now, seen: 0, correct: 0, avgMs: 0, lastAt: 0 };
}

export function review(item: SrsItem | undefined, ok: boolean, ms: number, now: number): SrsItem {
  const it = item ? { ...item } : newItem(now);
  it.seen++;
  if (ok) it.correct++;
  it.box = ok ? Math.min(it.box + 1, SRS_INTERVALS_MS.length - 1) : 0;
  it.due = now + SRS_INTERVALS_MS[it.box];
  it.avgMs = it.avgMs === 0 ? ms : 0.7 * it.avgMs + 0.3 * ms;
  it.lastAt = now;
  return it;
}

/** Accuracy with a prior of one miss, so unseen items look weak. */
export function accuracy(item: SrsItem | undefined): number {
  if (!item) return 0;
  return item.correct / (item.seen + 1);
}

/**
 * Weight for adaptive sampling: due and weak items dominate; mastered items
 * that are not due still appear occasionally.
 */
export function weight(item: SrsItem | undefined, now: number): number {
  if (!item) return 4;
  const due = item.due <= now ? 3 : 0.3;
  const weak = 1 + 3 * (1 - accuracy(item));
  const box = 1 / (1 + item.box);
  return due * weak * (0.5 + box);
}

export function weightedPick<T>(items: readonly T[], w: (x: T) => number, rng: Rng): T {
  let total = 0;
  const ws = items.map((x) => {
    const v = Math.max(0, w(x));
    total += v;
    return v;
  });
  let r = rng.next() * total;
  for (let i = 0; i < items.length; i++) {
    r -= ws[i];
    if (r <= 0) return items[i];
  }
  return items[items.length - 1];
}
