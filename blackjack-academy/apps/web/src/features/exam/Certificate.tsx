import { useState } from 'react';
import { describeRules } from '@bja/engine';
import { useProgress } from '../../store/progress';
import { useSettings } from '../../store/settings';
import { Notice, Page } from '../../components/ui';
import { APP_NAME } from '../../config/app';
import { SECTIONS } from './Exam';

export const CERTIFICATE_DISCLAIMER =
  'This certificate records results on practice drills in this app with practice chips. It is not a qualification and does not predict results at a real table, where the edge is small, losing sessions are common and casinos may limit or refuse play.';

export default function Certificate() {
  const exam = useProgress((p) => p.exam);
  const rules = useSettings((s) => s.rules);
  const [name, setName] = useState('');
  const [copied, setCopied] = useState(false);
  const passed = SECTIONS.every((s) => exam[s.id]?.passed);
  if (!passed) {
    return (
      <Page title="Certificate">
        <Notice>
          The certificate appears once every section of the{' '}
          <a className="underline" href="#/exam">
            exam
          </a>{' '}
          is passed.
        </Notice>
      </Page>
    );
  }
  const last = Math.max(...SECTIONS.map((s) => exam[s.id]!.at));
  const date = new Date(last).toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
  });
  const text = [
    `${APP_NAME} — practice certificate`,
    name ? `Awarded to ${name}` : '',
    `Completed ${date}`,
    `Rules practised: ${describeRules(rules)}`,
    ...SECTIONS.map((s) => `${s.title}: ${exam[s.id]!.detail}`),
    CERTIFICATE_DISCLAIMER,
  ]
    .filter(Boolean)
    .join('\n');

  return (
    <Page
      title="Certificate"
      intro="Shareable record of your exam. Nothing is uploaded; print it or copy the text."
    >
      <label className="label block max-w-sm print:hidden">
        Name to show (optional, not stored)
        <input
          className="input mt-1 w-full"
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
      </label>
      <article
        className="card mx-auto max-w-2xl space-y-3 border-2 p-8 text-center"
        aria-label="Certificate"
      >
        <p className="muted text-sm uppercase tracking-widest">{APP_NAME}</p>
        <h2 className="text-2xl font-bold">Practice certificate</h2>
        {name && <p className="text-xl">{name}</p>}
        <p>completed every section of the certification exam on {date}.</p>
        <ul className="mx-auto max-w-md space-y-1 text-left text-sm">
          {SECTIONS.map((s) => (
            <li key={s.id}>
              <strong>{s.title}:</strong> {exam[s.id]!.detail}
            </li>
          ))}
        </ul>
        <p className="muted text-xs">Rules practised: {describeRules(rules)}</p>
        <p className="muted text-xs">{CERTIFICATE_DISCLAIMER}</p>
      </article>
      <div className="flex flex-wrap gap-2 print:hidden">
        {!__ARTIFACT__ && (
          <button className="btn-primary" onClick={() => window.print()}>
            Print or save as PDF
          </button>
        )}
        <button
          className="btn-ghost"
          onClick={() => {
            void navigator.clipboard?.writeText(text).then(() => setCopied(true));
          }}
        >
          {copied ? 'Copied' : 'Copy as text'}
        </button>
      </div>
    </Page>
  );
}
