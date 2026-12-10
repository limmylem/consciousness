/** Hydrate stores from IndexedDB at startup and save changes (debounced). */
import { load, save } from './db';
import { DEFAULT_SETTINGS, settingsSnapshot, useSettings, type Settings } from './settings';
import { EMPTY_PROGRESS, progressSnapshot, useProgress, type Progress } from './progress';

let started = false;

export async function startPersistence(): Promise<void> {
  if (started) return;
  started = true;
  const [s, p] = await Promise.all([load<Settings>('settings'), load<Progress>('progress')]);
  useSettings.getState().replace({ ...DEFAULT_SETTINGS, ...(s ?? {}) });
  useProgress.getState().replace({ ...EMPTY_PROGRESS, ...(p ?? {}) });
  let t1: ReturnType<typeof setTimeout> | undefined;
  let t2: ReturnType<typeof setTimeout> | undefined;
  useSettings.subscribe(() => {
    clearTimeout(t1);
    t1 = setTimeout(() => void save('settings', settingsSnapshot()), 300);
  });
  useProgress.subscribe(() => {
    clearTimeout(t2);
    t2 = setTimeout(() => void save('progress', progressSnapshot()), 500);
  });
}
