import { useRef, useState } from 'react';
import { describeRules, RULE_PRESETS, validateRules } from '@bja/engine';
import { useSettings, settingsSnapshot, DEFAULT_SETTINGS } from '../../store/settings';
import { progressSnapshot, useProgress, EMPTY_PROGRESS } from '../../store/progress';
import { deleteAll, exportAll, importAll } from '../../store/db';
import { REGIONS, regionById } from '../../config/regions';
import { SESSION } from '../../config/app';
import { Notice, Page, Segmented } from '../../components/ui';
import { RulesForm } from './RulesForm';

export default function Settings() {
  const s = useSettings();
  const region = regionById(s.region);
  const [msg, setMsg] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);
  const errors = validateRules(s.rules);

  const exportData = async () => ({
    ...(await exportAll()),
    settings: settingsSnapshot(),
    progress: progressSnapshot(),
    exportedAt: new Date().toISOString(),
    app: 'blackjack-academy',
  });
  const doCopy = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(await exportData()));
      setMsg('Copied your data. Paste it into a .json file to keep it, then use Import.');
    } catch {
      setMsg('Copying was refused by the browser.');
    }
  };
  const doExport = async () => {
    const data = await exportData();
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `blackjack-academy-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
    setMsg('Exported your data to a file.');
  };
  const doImport = async (f: File) => {
    try {
      const data = JSON.parse(await f.text());
      if (data.app !== 'blackjack-academy')
        throw new Error('This file was not exported from this app.');
      await importAll({ settings: data.settings, progress: data.progress });
      useSettings.getState().replace({ ...DEFAULT_SETTINGS, ...data.settings });
      useProgress.getState().replace({ ...EMPTY_PROGRESS, ...data.progress });
      setMsg('Imported.');
    } catch (e) {
      setMsg(`Import failed: ${(e as Error).message}`);
    }
  };
  const doDelete = async () => {
    if (!confirm('Delete all your progress and settings from this device? This cannot be undone.'))
      return;
    await deleteAll();
    useProgress.getState().replace(EMPTY_PROGRESS);
    useSettings.getState().replace(DEFAULT_SETTINGS);
    setMsg('All data deleted.');
  };

  return (
    <Page title="Settings">
      {msg && <Notice>{msg}</Notice>}
      <section className="card space-y-3" aria-labelledby="rules-h">
        <h2 id="rules-h" className="font-semibold">
          Table rules for training
        </h2>
        <p className="muted text-sm">
          Charts, indices and simulations are generated for these rules: {describeRules(s.rules)}.
        </p>
        <div className="flex flex-wrap gap-2">
          {RULE_PRESETS.map((p) => (
            <button
              key={p.id}
              className={`btn-ghost !min-h-9 text-xs ${s.presetId === p.id ? '!border-teal-500' : ''}`}
              onClick={() => s.set({ rules: p.rules, presetId: p.id })}
              title={p.description}
            >
              {p.name}
            </button>
          ))}
        </div>
        <RulesForm rules={s.rules} onChange={(r) => s.set({ rules: r, presetId: null })} />
        {errors.length > 0 && <Notice tone="warn">{errors.join('; ')}</Notice>}
      </section>

      <section className="card space-y-3" aria-labelledby="ru-h">
        <h2 id="ru-h" className="font-semibold">
          Responsible use
        </h2>
        <label className="flex items-center justify-between gap-3">
          <span>Region</span>
          <select
            className="input"
            value={s.region}
            onChange={(e) => s.set({ region: e.target.value })}
          >
            {REGIONS.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name}
              </option>
            ))}
          </select>
        </label>
        <div>
          <p className="font-medium">Support in {region.name}</p>
          <ul className="list-disc pl-5 text-sm">
            {region.helplines.map((h) => (
              <li key={h.name}>
                {h.name}
                {h.phone ? ` — ${h.phone}` : ''} —{' '}
                <a className="underline" href={h.url} target="_blank" rel="noreferrer noopener">
                  {h.url.replace(/^https?:\/\//, '')}
                </a>
                {h.hours ? ` (${h.hours})` : ''}
              </li>
            ))}
          </ul>
          <p className="muted text-xs">
            Minimum age here: {region.minAge}.{' '}
            {region.verified ? '' : 'Helpline details are pending verification before launch.'}
          </p>
        </div>
        <div className="space-y-1">
          <span className="block">Remind me to take a break after (minutes)</span>
          <Segmented
            label="Break reminder"
            value={s.reminderMinutes}
            onChange={(v) => s.set({ reminderMinutes: v })}
            options={SESSION.reminderChoices.map((m) => ({ value: m, label: String(m) }))}
          />
        </div>
        <p className="text-sm">
          If you are worried about your gambling, talk to someone: the services above are free and
          confidential. Many banks also let you block gambling transactions.
        </p>
      </section>

      <section className="card space-y-3" aria-labelledby="disp-h">
        <h2 id="disp-h" className="font-semibold">
          Display and sound
        </h2>
        <div className="space-y-1">
          <span className="block">Theme</span>
          <Segmented
            label="Theme"
            value={s.theme}
            onChange={(v) => s.set({ theme: v })}
            options={[
              { value: 'dark', label: 'Dark' },
              { value: 'light', label: 'Light' },
              { value: 'system', label: 'System' },
            ]}
          />
        </div>
        <label className="flex items-center gap-3">
          <input
            type="checkbox"
            className="size-5"
            checked={s.reducedMotion}
            onChange={(e) => s.set({ reducedMotion: e.target.checked })}
          />{' '}
          Reduce motion
        </label>
        <label className="flex items-center gap-3">
          <input
            type="checkbox"
            className="size-5"
            checked={s.sound}
            onChange={(e) => s.set({ sound: e.target.checked })}
          />{' '}
          Sound (ambient noise in distraction drills)
        </label>
      </section>

      <section className="card space-y-3" aria-labelledby="data-h">
        <h2 id="data-h" className="font-semibold">
          Your data
        </h2>
        <p className="text-sm">
          Everything is stored only on this device (IndexedDB). Nothing is sent anywhere.
        </p>
        <div className="flex flex-wrap gap-2">
          {!__ARTIFACT__ && (
            <button className="btn-ghost" onClick={doExport}>
              Export
            </button>
          )}
          <button className="btn-ghost" onClick={doCopy}>
            Copy data
          </button>
          <button className="btn-ghost" onClick={() => file.current?.click()}>
            Import
          </button>
          <input
            ref={file}
            type="file"
            accept="application/json"
            className="hidden"
            onChange={(e) => e.target.files?.[0] && doImport(e.target.files[0])}
          />
          <button
            className="btn-ghost !border-red-500 text-red-600 dark:text-red-400"
            onClick={doDelete}
          >
            Delete all my data
          </button>
        </div>
      </section>
    </Page>
  );
}
