/**
 * Distraction mode for counting drills: background noise, chip sounds, visual
 * clutter, table chatter and occasional questions that must be answered while
 * the cards keep coming. Sound plays only when enabled in settings.
 */
import { useEffect, useRef, useState } from 'react';
import { createRng } from '@bja/engine';
import { useSettings } from '../store/settings';

const CHATTER = [
  'Can I get a drink over here?',
  'Come on, dealer, give me a ten!',
  'I always split tens. Works for me.',
  'Is this seat taken?',
  'Change two hundred, please.',
  'Ugh, again?',
  'Nice hand!',
  'What time does the buffet close?',
];

interface Question {
  q: string;
  answer: string;
  options: string[];
}

function makeQuestion(r: ReturnType<typeof createRng>): Question {
  const kind = r.int(3);
  if (kind === 0) {
    const a = 3 + r.int(9);
    const b = 3 + r.int(9);
    const ans = String(a + b);
    const opts = new Set([ans, String(a + b + 1), String(a + b - 1), String(a + b + 2)]);
    return { q: `Quick: what is ${a} + ${b}?`, answer: ans, options: r.shuffle([...opts]) };
  }
  if (kind === 1) {
    return { q: 'The dealer asks: "Same bet again?"', answer: 'Yes', options: ['Yes', 'No'] };
  }
  const colours = ['red', 'green', 'black', 'purple'];
  const c = r.pick(colours);
  return {
    q: `Which chip colour did the player next to you just ask for? (They said "${c}")`,
    answer: c,
    options: r.shuffle([...colours]),
  };
}

function useAmbientSound(on: boolean) {
  const ctxRef = useRef<AudioContext | null>(null);
  useEffect(() => {
    if (!on || typeof AudioContext === 'undefined') return;
    const ctx = new AudioContext();
    ctxRef.current = ctx;
    // Brown-ish noise for room murmur.
    const buf = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
    const d = buf.getChannelData(0);
    let last = 0;
    for (let i = 0; i < d.length; i++) {
      last = (last + 0.02 * (Math.random() * 2 - 1)) / 1.02;
      d[i] = last * 3;
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const gain = ctx.createGain();
    gain.gain.value = 0.08;
    src.connect(gain).connect(ctx.destination);
    src.start();
    // Chip clicks at random intervals.
    const click = () => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.frequency.value = 2500 + Math.random() * 1500;
      g.gain.setValueAtTime(0.05, ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.05);
      o.connect(g).connect(ctx.destination);
      o.start();
      o.stop(ctx.currentTime + 0.06);
    };
    const t = setInterval(() => {
      if (Math.random() < 0.5) click();
    }, 700);
    return () => {
      clearInterval(t);
      void ctx.close();
    };
  }, [on]);
}

export function Distractions({
  active,
  onQuestion,
}: {
  active: boolean;
  onQuestion?: (ok: boolean) => void;
}) {
  const sound = useSettings((s) => s.sound);
  const reduced = useSettings((s) => s.reducedMotion);
  const rng = useRef(createRng(Date.now() & 0xffff));
  const [chat, setChat] = useState<{ id: number; text: string; x: number }[]>([]);
  const [blobs, setBlobs] = useState<{ id: number; x: number; y: number; c: string }[]>([]);
  const [question, setQuestion] = useState<Question | null>(null);
  useAmbientSound(active && sound);
  useEffect(() => {
    if (!active) return;
    let id = 0;
    const t = setInterval(() => {
      const r = rng.current;
      if (r.next() < 0.45) {
        const item = { id: id++, text: r.pick(CHATTER), x: 5 + r.int(70) };
        setChat((c) => [...c.slice(-2), item]);
      }
      if (!reduced)
        setBlobs(
          Array.from({ length: 6 }, (_, i) => ({
            id: i,
            x: r.int(95),
            y: r.int(90),
            c: r.pick(['#e69f00', '#56b4e9', '#cc79a7', '#f0e442', '#009e73']),
          })),
        );
      if (r.next() < 0.12) setQuestion((q) => q ?? makeQuestion(r));
    }, 1600);
    return () => clearInterval(t);
  }, [active, reduced]);
  if (!active) return null;
  return (
    <>
      <div aria-hidden className="pointer-events-none absolute inset-0 overflow-hidden">
        {blobs.map((b) => (
          <span
            key={b.id}
            className="absolute size-6 rounded-full opacity-40 transition-all duration-1000"
            style={{ left: `${b.x}%`, top: `${b.y}%`, background: b.c }}
          />
        ))}
        {chat.map((c) => (
          <span
            key={c.id}
            className="absolute top-2 rounded-lg bg-white/90 px-2 py-1 text-xs text-slate-900 shadow"
            style={{ left: `${c.x}%` }}
          >
            {c.text}
          </span>
        ))}
      </div>
      {question && (
        <div
          className="absolute inset-x-2 bottom-2 z-10 rounded-xl bg-white p-3 text-slate-900 shadow-lg"
          role="alertdialog"
          aria-label="Distraction question"
        >
          <p className="mb-2 text-sm font-medium">{question.q}</p>
          <div className="flex flex-wrap gap-2">
            {question.options.map((o) => (
              <button
                key={o}
                className="btn-ghost !min-h-9 !border-slate-400 text-sm"
                onClick={() => {
                  onQuestion?.(o === question.answer);
                  setQuestion(null);
                }}
              >
                {o}
              </button>
            ))}
          </div>
        </div>
      )}
    </>
  );
}
