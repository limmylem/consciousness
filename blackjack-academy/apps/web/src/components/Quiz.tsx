import { useState } from 'react';

export interface QuizQuestion {
  id: string;
  q: string;
  options: string[];
  answer: number;
  /** Shown after answering. */
  why?: string;
  topic?: string;
}

/** Multiple-choice quiz. Shows explanations after submission. */
export function Quiz({
  questions,
  onDone,
  submitLabel = 'Check answers',
}: {
  questions: QuizQuestion[];
  onDone: (answers: Record<string, number>, score: number) => void;
  submitLabel?: string;
}) {
  const [answers, setAnswers] = useState<Record<string, number>>({});
  const [submitted, setSubmitted] = useState(false);
  const all = questions.every((q) => answers[q.id] !== undefined);
  const score = questions.filter((q) => answers[q.id] === q.answer).length / questions.length;
  return (
    <form
      className="space-y-4"
      onSubmit={(e) => {
        e.preventDefault();
        if (!all) return;
        setSubmitted(true);
        onDone(answers, score);
      }}
    >
      {questions.map((q, i) => (
        <fieldset key={q.id} className="card space-y-2">
          <legend className="font-medium">
            {i + 1}. {q.q}
          </legend>
          {q.options.map((o, j) => {
            const chosen = answers[q.id] === j;
            const right = submitted && j === q.answer;
            const wrong = submitted && chosen && j !== q.answer;
            return (
              <label
                key={j}
                className={`flex items-center gap-3 rounded-lg p-2 ${right ? 'bg-emerald-100 dark:bg-emerald-900/40' : wrong ? 'bg-red-100 dark:bg-red-900/40' : ''}`}
              >
                <input
                  type="radio"
                  name={q.id}
                  className="size-4"
                  disabled={submitted}
                  checked={chosen}
                  onChange={() => setAnswers({ ...answers, [q.id]: j })}
                />
                <span>
                  {o}
                  {right && <span className="sr-only"> (correct answer)</span>}
                  {wrong && <span className="sr-only"> (your answer, incorrect)</span>}
                </span>
              </label>
            );
          })}
          {submitted && q.why && <p className="muted text-sm">{q.why}</p>}
        </fieldset>
      ))}
      {!submitted && (
        <button type="submit" className="btn-primary" disabled={!all}>
          {submitLabel}
        </button>
      )}
      {submitted && (
        <p className="font-semibold" role="status">
          Score: {Math.round(score * 100)}%
        </p>
      )}
    </form>
  );
}
