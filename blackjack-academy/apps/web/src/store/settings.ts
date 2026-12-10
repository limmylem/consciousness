import { create } from 'zustand';
import { DEFAULT_RULES, type Rules, type TrueCountRounding } from '@bja/engine';
import { DEFAULT_REGION } from '../config/regions';
import { PLAN, SESSION } from '../config/app';

export type Theme = 'dark' | 'light' | 'system';

export interface Settings {
  version: 1;
  rules: Rules;
  presetId: string | null;
  region: string;
  ageConfirmedAt: number | null;
  onboardedAt: number | null;
  theme: Theme;
  sound: boolean;
  reducedMotion: boolean;
  reminderMinutes: number;
  dailyMinutes: number;
  tcRounding: TrueCountRounding;
  /** Decks-remaining estimation step for true count drills. */
  deckStep: number;
}

export const DEFAULT_SETTINGS: Settings = {
  version: 1,
  rules: DEFAULT_RULES,
  presetId: '6d-s17-das-ls',
  region: DEFAULT_REGION,
  ageConfirmedAt: null,
  onboardedAt: null,
  theme: 'dark',
  sound: false,
  reducedMotion: false,
  reminderMinutes: SESSION.reminderMinutes,
  dailyMinutes: PLAN.defaultMinutes,
  tcRounding: 'floor',
  deckStep: 0.5,
};

interface SettingsStore extends Settings {
  hydrated: boolean;
  set: (patch: Partial<Settings>) => void;
  replace: (s: Settings) => void;
}

export const useSettings = create<SettingsStore>((setState) => ({
  ...DEFAULT_SETTINGS,
  hydrated: false,
  set: (patch) => setState(patch),
  replace: (s) => setState({ ...DEFAULT_SETTINGS, ...s, hydrated: true }),
}));

export function settingsSnapshot(): Settings {
  const s = useSettings.getState();
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(DEFAULT_SETTINGS)) out[k] = s[k as keyof Settings];
  return out as unknown as Settings;
}
