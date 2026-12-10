import { describeRules } from '@bja/engine';
import { STAGES } from '../../config/stages';
import { isUnlocked, useProgress } from '../../store/progress';
import { useSettings } from '../../store/settings';
import { dayKey, streak } from '../../lib/format';
import { Page, ProgressBar, Stat } from '../../components/ui';
import { generatePlan } from '../../lib/plan';

export default function Home() {
  const p = useProgress();
  const rules = useSettings((s) => s.rules);
  const minutes = useSettings((s) => s.dailyMinutes);
  const st = streak(p.practiceDays);
  const today = p.minutesByDay[dayKey()] ?? 0;
  const plan = p.plan;
  const dayIndex = plan
    ? Math.min(plan.days - 1, Math.floor((Date.now() - plan.createdAt) / 86_400_000))
    : 0;
  const todayPlan = plan?.schedule[dayIndex];
  const passedCount = STAGES.filter((s) => p.passed[s.id]).length;
  return (
    <Page
      title="Your training"
      intro={
        <>
          Rules: {describeRules(rules)} ·{' '}
          <a className="underline" href="#/settings">
            change
          </a>
        </>
      }
    >
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat
          label="Practice streak"
          value={`${st} day${st === 1 ? '' : 's'}`}
          hint="Days with any practice"
        />
        <Stat label="Today" value={`${today} / ${minutes} min`} />
        <Stat label="Stages passed" value={`${passedCount} / ${STAGES.length}`} />
        <Stat
          label="Strategy best run"
          value={p.skills.strategy.bestRun}
          hint="Correct decisions in a row"
        />
      </div>

      {todayPlan && (
        <section className="card space-y-2" aria-labelledby="today">
          <div className="flex items-center justify-between">
            <h2 id="today" className="font-semibold">
              Today's plan · day {todayPlan.day} of {plan!.days}
            </h2>
            <button
              className="btn-ghost !min-h-8 text-xs"
              onClick={() =>
                p.setPlan({
                  days: plan!.days,
                  minutes,
                  createdAt: Date.now(),
                  schedule: generatePlan(
                    plan!.days,
                    minutes,
                    Math.max(
                      p.placement,
                      ...STAGES.filter((s) => p.passed[s.id]).map((s) => s.n + 1),
                    ),
                  ),
                })
              }
            >
              Rebuild plan from today
            </button>
          </div>
          <ul className="space-y-1">
            {todayPlan.tasks.map((t, i) => (
              <li key={i}>
                <a
                  className="flex items-center justify-between rounded-lg p-2 hover:bg-slate-100 dark:hover:bg-slate-800"
                  href={t.route}
                >
                  <span>{t.title}</span>
                  <span className="muted text-sm">{t.minutes} min</span>
                </a>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section aria-labelledby="path" className="space-y-2">
        <h2 id="path" className="text-lg font-semibold">
          Learning path
        </h2>
        <ol className="grid gap-2 sm:grid-cols-2">
          {STAGES.map((s) => {
            const unlocked = isUnlocked(p, s.id);
            const passed = p.passed[s.id] !== undefined;
            return (
              <li key={s.id} className={`card space-y-2 ${unlocked ? '' : 'opacity-60'}`}>
                <div className="flex items-start justify-between gap-2">
                  <h3 className="font-semibold">
                    {s.n}. {s.title}
                  </h3>
                  <span
                    className={`rounded px-2 py-0.5 text-xs ${passed ? 'bg-emerald-700 text-white' : unlocked ? 'bg-teal-100 text-teal-900 dark:bg-teal-900 dark:text-teal-100' : 'bg-slate-200 dark:bg-slate-800'}`}
                  >
                    {passed ? 'Passed' : unlocked ? 'Open' : 'Locked'}
                  </span>
                </div>
                <p className="muted text-sm">{s.summary}</p>
                <p className="text-xs">Test: {s.test}</p>
                {unlocked ? (
                  <a className="btn-primary !min-h-9 text-sm" href={s.route}>
                    {passed ? 'Review' : 'Start'}
                  </a>
                ) : (
                  <span className="muted text-xs">Unlocks after stage {s.n - 1}</span>
                )}
              </li>
            );
          })}
        </ol>
      </section>

      <section className="card space-y-2" aria-labelledby="tools">
        <h2 id="tools" className="font-semibold">
          Tools (always open)
        </h2>
        <div className="flex flex-wrap gap-2">
          <a className="btn-ghost" href="#/chart">
            Strategy chart
          </a>
          <a className="btn-ghost" href="#/play">
            Practice table
          </a>
          <a className="btn-ghost" href="#/games">
            Game selection tool
          </a>
          <a className="btn-ghost" href="#/martingale">
            Why betting systems fail
          </a>
          <a className="btn-ghost" href="#/glossary">
            Glossary
          </a>
        </div>
      </section>
      <ProgressBar value={passedCount / STAGES.length} label="Learning path progress" />
    </Page>
  );
}
