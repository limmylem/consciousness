import { useMemo, useState } from 'react';
import { GLOSSARY } from '../../content/glossary';
import { Page } from '../../components/ui';

export default function Glossary() {
  const [q, setQ] = useState('');
  const list = useMemo(() => {
    const s = q.trim().toLowerCase();
    const sorted = [...GLOSSARY].sort((a, b) => a.term.localeCompare(b.term));
    return s ? sorted.filter((t) => `${t.term} ${t.def}`.toLowerCase().includes(s)) : sorted;
  }, [q]);
  return (
    <Page title="Glossary" intro="Terms used in the lessons and trainers.">
      <label className="label block max-w-sm">
        Search
        <input
          className="input mt-1 w-full"
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
      </label>
      <dl className="card divide-y divide-slate-200 dark:divide-slate-800">
        {list.map((t) => (
          <div key={t.term} className="py-2">
            <dt className="font-semibold">{t.term}</dt>
            <dd className="muted">{t.def}</dd>
          </div>
        ))}
        {list.length === 0 && <p className="muted">No matching terms.</p>}
      </dl>
    </Page>
  );
}
