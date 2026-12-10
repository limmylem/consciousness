/** Promise-based client for the engine worker. One worker per job type keeps sims from blocking charts. */
import type { Request, ResponseFor, WorkerMessage } from './protocol';

type Progress = (done: number, total: number, stage?: string) => void;

const pools = new Map<string, Worker>();
let nextId = 1;
const pending = new Map<
  number,
  { resolve: (v: unknown) => void; reject: (e: Error) => void; onProgress?: Progress }
>();

function worker(lane: string): Worker {
  let w = pools.get(lane);
  if (!w) {
    w = new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (ev: MessageEvent<WorkerMessage>) => {
      const m = ev.data;
      const p = pending.get(m.id);
      if (!p) return;
      if (m.kind === 'progress') p.onProgress?.(m.done, m.total, m.stage);
      else {
        pending.delete(m.id);
        if (m.kind === 'result') p.resolve(m.value);
        else p.reject(new Error(m.message));
      }
    };
    pools.set(lane, w);
  }
  return w;
}

export function call<R extends Request>(
  req: R,
  onProgress?: Progress,
): Promise<ResponseFor<R['type']>> {
  const id = nextId++;
  const lane = req.type === 'sim' || req.type === 'ramp' ? 'sim' : 'chart';
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve: resolve as (v: unknown) => void, reject, onProgress });
    worker(lane).postMessage({ id, req });
  });
}

/** Stop a lane's worker (cancels its running job). */
export function cancelLane(lane: 'sim' | 'chart'): void {
  const w = pools.get(lane);
  if (w) {
    w.terminate();
    pools.delete(lane);
    for (const [id, p] of pending) {
      p.reject(new Error('cancelled'));
      pending.delete(id);
    }
  }
}
