import { lazy, Suspense, useEffect } from 'react';
import { Layout } from './components/Layout';
import { Loading } from './components/ui';
import { useRoute } from './lib/router';
import { useSettings } from './store/settings';
import { Onboarding } from './features/onboarding/Onboarding';
import type { StageId } from './config/stages';
import { LockGate } from './features/home/LockGate';

const Home = lazy(() => import('./features/home/Home'));
const Lesson = lazy(() => import('./features/lessons/Lesson'));
const Trainer = lazy(() => import('./features/trainer/StrategyTrainer'));
const ChartView = lazy(() => import('./features/trainer/ChartView'));
const Play = lazy(() => import('./features/play/PlayTable'));
const Counting = lazy(() => import('./features/counting/CountingTrainer'));
const TrueCount = lazy(() => import('./features/truecount/TrueCountDrill'));
const Bankroll = lazy(() => import('./features/bankroll/BetRampBuilder'));
const Martingale = lazy(() => import('./features/bankroll/Martingale'));
const Indices = lazy(() => import('./features/indices/IndexDrill'));
const Games = lazy(() => import('./features/games/GameSelection'));
const Casino = lazy(() => import('./features/casino/CasinoTable'));
const Exam = lazy(() => import('./features/exam/Exam'));
const Certificate = lazy(() => import('./features/exam/Certificate'));
const Settings = lazy(() => import('./features/settings/Settings'));
const ProgressPage = lazy(() => import('./features/home/ProgressPage'));
const Glossary = lazy(() => import('./features/lessons/Glossary'));
const Legal = lazy(() => import('./features/legal/Legal'));

function routeView(parts: string[]) {
  const [a, b] = parts;
  const gated = (stage: StageId, el: React.ReactNode) => <LockGate stage={stage}>{el}</LockGate>;
  switch (a) {
    case undefined:
      return <Home />;
    case 'lesson':
      return <Lesson id={b ?? 'rules'} />;
    case 'trainer':
      return gated('strategy', <Trainer />);
    case 'chart':
      return <ChartView />;
    case 'play':
      return <Play />;
    case 'counting':
      return gated('counting', <Counting />);
    case 'truecount':
      return gated('truecount', <TrueCount />);
    case 'bankroll':
      return gated('betting', <Bankroll />);
    case 'martingale':
      return <Martingale />;
    case 'indices':
      return gated('indices', <Indices />);
    case 'games':
      return <Games />;
    case 'casino':
      return gated('casino', <Casino />);
    case 'exam':
      return gated('casino', <Exam />);
    case 'certificate':
      return <Certificate />;
    case 'settings':
      return <Settings />;
    case 'progress':
      return <ProgressPage />;
    case 'glossary':
      return <Glossary />;
    case 'terms':
    case 'privacy':
      return <Legal which={a} />;
    default:
      return <Home />;
  }
}

export function App() {
  const { path, parts } = useRoute();
  const hydrated = useSettings((s) => s.hydrated);
  const onboarded = useSettings((s) => s.onboardedAt !== null && s.ageConfirmedAt !== null);
  const theme = useSettings((s) => s.theme);
  const reduced = useSettings((s) => s.reducedMotion);
  useEffect(() => {
    const dark =
      theme === 'dark' ||
      (theme === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches);
    document.documentElement.classList.toggle('dark', dark);
    document.documentElement.classList.toggle('reduce-motion', reduced);
  }, [theme, reduced]);
  if (!hydrated) return <Loading what="Loading" />;
  const legalPage = parts[0] === 'terms' || parts[0] === 'privacy';
  return (
    <Layout path={path}>
      <Suspense fallback={<Loading what="Loading" />}>
        {!onboarded && !legalPage ? <Onboarding /> : routeView(parts)}
      </Suspense>
    </Layout>
  );
}
