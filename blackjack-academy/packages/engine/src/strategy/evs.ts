import type { Action } from '../round';

/** Expected value of each action, per unit of the original bet. */
export type ActionEVs = Partial<Record<Action, number>>;

/** Actions sorted by EV, best first. */
export function rankActions(evs: ActionEVs): Action[] {
  return (Object.keys(evs) as Action[])
    .filter((a) => evs[a] !== undefined && Number.isFinite(evs[a]))
    .sort((a, b) => (evs[b] as number) - (evs[a] as number));
}

export function bestAction(evs: ActionEVs, legal?: readonly Action[]): Action {
  const order = rankActions(evs).filter((a) => !legal || legal.includes(a));
  if (order.length === 0) throw new Error('no legal action with an EV');
  return order[0];
}
