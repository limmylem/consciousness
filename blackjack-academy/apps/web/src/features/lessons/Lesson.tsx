import { useState } from 'react';
import { LESSONS, lessonById } from '../../content/lessons';
import { Quiz } from '../../components/Quiz';
import { Notice, Page } from '../../components/ui';
import { MASTERY } from '../../config/app';
import { stageById } from '../../config/stages';
import { isUnlocked, useProgress } from '../../store/progress';
import { LockGate } from '../home/LockGate';

export default function LessonPage({ id }: { id: string }) {
  const lesson = lessonById(id);
  const passed = useProgress((p) => p.passed);
  const placement = useProgress((p) => p.placement);
  const best = useProgress((p) => p.quizBest[`lesson:${id}`]);
  const [result, setResult] = useState<number | null>(null);
  const [attempt, setAttempt] = useState(0);
  if (!lesson) {
    return (
      <Page title="Lesson not found">
        <ul className="list-disc pl-6">
          {LESSONS.map((l) => (
            <li key={l.id}>
              <a className="underline" href={`#/lesson/${l.id}`}>
                {l.title}
              </a>
            </li>
          ))}
        </ul>
      </Page>
    );
  }
  const stage = stageById(lesson.stage);
  const Body = lesson.body;
  const done = passed[lesson.stage] !== undefined;
  const page = (
    <Page title={lesson.title} intro={`Stage ${stage.n} · ${stage.summary}`}>
      <article className="card prose-lesson space-y-3">
        <Body />
      </article>
      {lesson.quiz.length > 0 && (
        <section className="space-y-3" aria-labelledby="quiz-h">
          <h2 id="quiz-h" className="text-xl font-semibold">
            Check your understanding
          </h2>
          <p className="muted text-sm">
            Pass mark {Math.round(MASTERY.quizPass * 100)}%.
            {best !== undefined && ` Your best so far: ${Math.round(best * 100)}%.`}
            {done && ' Stage passed.'}
          </p>
          <Quiz
            key={attempt}
            questions={lesson.quiz}
            onDone={(_a, score) => {
              setResult(score);
              const st = useProgress.getState();
              st.quiz(`lesson:${lesson.id}`, score);
              if (score >= MASTERY.quizPass) st.pass(lesson.stage);
            }}
          />
          {result !== null && (
            <Notice tone={result >= MASTERY.quizPass ? 'good' : 'warn'}>
              You scored {Math.round(result * 100)}%.{' '}
              {result >= MASTERY.quizPass
                ? 'Stage passed.'
                : 'Read the explanations above and try again.'}{' '}
              <button
                className="btn-ghost"
                onClick={() => {
                  setResult(null);
                  setAttempt((a) => a + 1);
                }}
              >
                Retake
              </button>
            </Notice>
          )}
        </section>
      )}
      {(done || lesson.quiz.length === 0) && (
        <a className="btn-primary" href={lesson.next.href}>
          {lesson.next.label}
        </a>
      )}
    </Page>
  );
  if (!isUnlocked({ passed, placement }, lesson.stage)) {
    return <LockGate stage={lesson.stage}>{page}</LockGate>;
  }
  return page;
}
