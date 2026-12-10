/** First run: age gate, region, honest framing, variance basics, placement quiz, daily plan. */
import { useMemo, useState } from 'react';
import { DEFAULT_RULES, generateInfiniteChart, simulate } from '@bja/engine';
import { APP_NAME, CHIPS_LABEL, PLAN } from '../../config/app';
import { REGIONS, regionById } from '../../config/regions';
import { useSettings } from '../../store/settings';
import { useProgress } from '../../store/progress';
import { generatePlan, placementStage } from '../../lib/plan';
import { HelplineLine } from '../../components/Layout';
import { Notice, Segmented } from '../../components/ui';
import { Quiz, type QuizQuestion } from '../../components/Quiz';
import { navigate } from '../../lib/router';
import { money } from '../../lib/format';

const PLACEMENT: QuizQuestion[] = [
  {
    id: 'p1',
    q: 'A blackjack (ace + ten-value card as your first two cards) at a 3:2 table pays…',
    options: ['1 to 1', '3 to 2', '6 to 5', '2 to 1'],
    answer: 1,
    topic: 'rules',
  },
  {
    id: 'p2',
    q: 'What does “double down” do?',
    options: [
      'Doubles your bet and you take exactly one more card',
      'Splits your hand into two',
      'Gives up half your bet',
      'Takes insurance',
    ],
    answer: 0,
    topic: 'rules',
  },
  {
    id: 'p3',
    q: 'If the dealer must “stand on soft 17”, what does the dealer do with ace + 6?',
    options: ['Hits', 'Stands', 'Doubles', 'It depends on your hand'],
    answer: 1,
    topic: 'rules',
  },
  {
    id: 'p4',
    q: 'Basic strategy for hard 16 against a dealer 6 is…',
    options: ['Hit', 'Stand', 'Double', 'Surrender'],
    answer: 1,
    topic: 'strategy',
  },
  {
    id: 'p5',
    q: 'Basic strategy for a pair of 8s against a dealer 10 (surrender not offered) is…',
    options: ['Hit', 'Stand', 'Split', 'Double'],
    answer: 2,
    topic: 'strategy',
  },
  {
    id: 'p6',
    q: 'Basic strategy for hard 11 against a dealer 6 is…',
    options: ['Hit', 'Stand', 'Double', 'Split'],
    answer: 2,
    topic: 'strategy',
  },
  {
    id: 'p7',
    q: 'In Hi-Lo, what are 2, 3, 4, 5 and 6 worth?',
    options: ['−1', '0', '+1', '+2'],
    answer: 2,
    topic: 'counting',
  },
  {
    id: 'p8',
    q: 'Running count +6 with 3 decks left is a true count of…',
    options: ['+2', '+3', '+6', '+18'],
    answer: 0,
    topic: 'counting',
  },
];

export function Onboarding() {
  const s = useSettings();
  const setPlacement = useProgress((p) => p.setPlacement);
  const setPlan = useProgress((p) => p.setPlan);
  const [step, setStep] = useState(0);
  const [ageOk, setAgeOk] = useState(false);
  const [refused, setRefused] = useState(false);
  const [days, setDays] = useState<number>(PLAN.lengths[0]);
  const [placed, setPlaced] = useState<number | null>(null);
  const region = regionById(s.region);

  // Twenty simulated 1-hour sessions of perfect basic strategy (engine, seeded).
  const demo = useMemo(() => {
    if (step !== 2) return null;
    const chart = generateInfiniteChart(DEFAULT_RULES);
    const sim = simulate({
      rules: DEFAULT_RULES,
      chart,
      rounds: 20 * 100,
      seed: 2024,
      bet: { kind: 'flat', units: 10 },
      sessionRounds: 100,
    });
    return sim;
  }, [step]);

  if (refused) {
    return (
      <div className="mx-auto max-w-xl space-y-4 p-6">
        <h1 className="text-2xl font-bold">This app is for adults only</h1>
        <p>
          You need to be {region.minAge} or older in {region.name} to use {APP_NAME}.
        </p>
        <HelplineLine />
        <button className="btn-ghost" onClick={() => setRefused(false)}>
          Go back
        </button>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-2xl space-y-5 p-4 sm:p-6">
      <p className="muted text-sm">Step {step + 1} of 5</p>
      {step === 0 && (
        <section className="space-y-4" aria-labelledby="ob-age">
          <h1 id="ob-age" className="text-2xl font-bold">
            Welcome to {APP_NAME}
          </h1>
          <p>
            A training tool for blackjack basic strategy and card counting. You play with{' '}
            {CHIPS_LABEL} only; there is no real-money play here.
          </p>
          <label className="block space-y-1">
            <span className="label">Where are you?</span>
            <select
              className="input block w-full"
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
          <label className="flex items-start gap-3">
            <input
              type="checkbox"
              className="mt-1 size-5"
              checked={ageOk}
              onChange={(e) => setAgeOk(e.target.checked)}
            />
            <span>I am {region.minAge} or older.</span>
          </label>
          <div className="flex gap-2">
            <button
              className="btn-primary"
              disabled={!ageOk}
              onClick={() => {
                s.set({ ageConfirmedAt: Date.now() });
                setStep(1);
              }}
            >
              Continue
            </button>
            <button className="btn-ghost" onClick={() => setRefused(true)}>
              I am under {region.minAge}
            </button>
          </div>
          <HelplineLine />
        </section>
      )}
      {step === 1 && (
        <section className="space-y-3" aria-labelledby="ob-honest">
          <h1 id="ob-honest" className="text-2xl font-bold">
            What this app can and cannot do
          </h1>
          <ul className="list-disc space-y-2 pl-5">
            <li>
              It teaches the best decision for every hand and how to count cards. It does{' '}
              <strong>not</strong> promise profit. Nobody wins every session.
            </li>
            <li>
              Perfect basic strategy still leaves the casino a small edge. Counting with a big bet
              spread can give a small player edge, with large swings and real risk of losing your
              bankroll.
            </li>
            <li>
              Counting in your head is legal in most places, but casinos are private businesses and
              can refuse service or ban counters.
            </li>
            <li>
              Most online blackjack reshuffles every hand, and continuous shuffling machines do the
              same. Counting does not work there.
            </li>
            <li>
              This is not a way to make a living. Treat it as a skill to practise, not an income
              plan.
            </li>
          </ul>
          <button className="btn-primary" onClick={() => setStep(2)}>
            I understand
          </button>
        </section>
      )}
      {step === 2 && demo && (
        <section className="space-y-3" aria-labelledby="ob-var">
          <h1 id="ob-var" className="text-2xl font-bold">
            Good decisions still lose sessions
          </h1>
          <p>
            We just simulated 20 one-hour sessions (100 hands each, 10 chips a hand) of{' '}
            <em>perfect</em> basic strategy. Each bar is one session:
          </p>
          <SessionBars sessions={demo.sessions} />
          <p>
            {demo.sessions.filter((x) => x < 0).length} of 20 sessions lost, and the total was{' '}
            {money(demo.net)} {CHIPS_LABEL}. With basic strategy alone the casino keeps a small
            edge; short-run results are mostly luck either way. You will see this in every module.
          </p>
          <button className="btn-primary" onClick={() => setStep(3)}>
            Continue
          </button>
        </section>
      )}
      {step === 3 && (
        <section className="space-y-3" aria-labelledby="ob-place">
          <h1 id="ob-place" className="text-2xl font-bold">
            Quick placement
          </h1>
          <p className="muted">
            Eight questions to find where to start. Unsure? Pick your best guess; you can always
            revisit earlier stages.
          </p>
          {placed === null ? (
            <Quiz
              questions={PLACEMENT}
              submitLabel="See my starting point"
              onDone={(answers) => {
                const score = (topic: string) => {
                  const qs = PLACEMENT.filter((q) => q.topic === topic);
                  return qs.filter((q) => answers[q.id] === q.answer).length / qs.length;
                };
                const n = placementStage({
                  rules: score('rules'),
                  strategy: score('strategy'),
                  counting: score('counting'),
                });
                setPlaced(n);
              }}
            />
          ) : (
            <div className="space-y-3">
              <Notice tone="good">
                You start at stage {placed}. Earlier stages stay available for review.
              </Notice>
              <button
                className="btn-primary"
                onClick={() => {
                  setPlacement(placed);
                  setStep(4);
                }}
              >
                Continue
              </button>
            </div>
          )}
        </section>
      )}
      {step === 4 && (
        <section className="space-y-4" aria-labelledby="ob-plan">
          <h1 id="ob-plan" className="text-2xl font-bold">
            Your daily plan
          </h1>
          <div className="space-y-1">
            <span className="label block">Minutes a day</span>
            <Segmented
              label="Minutes a day"
              value={s.dailyMinutes}
              options={PLAN.minuteChoices.map((m) => ({ value: m, label: `${m}` }))}
              onChange={(v) => s.set({ dailyMinutes: v })}
            />
          </div>
          <div className="space-y-1">
            <span className="label block">Plan length</span>
            <Segmented
              label="Plan length"
              value={days}
              options={PLAN.lengths.map((d) => ({ value: d, label: `${d} days` }))}
              onChange={setDays}
            />
          </div>
          <p className="muted text-sm">
            15 to 20 minutes a day works well. You will get a reminder to take a break every{' '}
            {s.reminderMinutes} minutes (change this in settings).
          </p>
          <button
            className="btn-primary"
            onClick={() => {
              setPlan({
                days,
                minutes: s.dailyMinutes,
                createdAt: Date.now(),
                schedule: generatePlan(days, s.dailyMinutes, useProgress.getState().placement),
              });
              s.set({ onboardedAt: Date.now() });
              navigate('/');
            }}
          >
            Start training
          </button>
        </section>
      )}
    </div>
  );
}

export function SessionBars({ sessions }: { sessions: number[] }) {
  const max = Math.max(1, ...sessions.map(Math.abs));
  return (
    <svg
      viewBox={`0 0 ${sessions.length * 14} 120`}
      className="h-32 w-full"
      role="img"
      aria-label={`Session results: ${sessions.map((x) => money(x)).join(', ')}`}
    >
      <line
        x1="0"
        x2={sessions.length * 14}
        y1="60"
        y2="60"
        stroke="currentColor"
        strokeOpacity="0.4"
      />
      {sessions.map((v, i) => {
        const h = (Math.abs(v) / max) * 55;
        return (
          <rect
            key={i}
            x={i * 14 + 2}
            width="10"
            y={v >= 0 ? 60 - h : 60}
            height={Math.max(1, h)}
            fill={v >= 0 ? '#009e73' : '#d55e00'}
          />
        );
      })}
    </svg>
  );
}
