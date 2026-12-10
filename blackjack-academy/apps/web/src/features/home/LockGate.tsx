import type { ReactNode } from 'react';
import { STAGES, type StageId } from '../../config/stages';
import { isUnlocked, useProgress } from '../../store/progress';
import { Page } from '../../components/ui';

export function LockGate({ stage, children }: { stage: StageId; children: ReactNode }) {
  const passed = useProgress((p) => p.passed);
  const placement = useProgress((p) => p.placement);
  if (isUnlocked({ passed, placement }, stage)) return <>{children}</>;
  const st = STAGES.find((s) => s.id === stage)!;
  const prev = STAGES.find((s) => s.n === st.n - 1)!;
  return (
    <Page title={`Stage ${st.n}: ${st.title}`} intro="This stage is locked.">
      <div className="card space-y-3">
        <p>
          Pass stage {prev.n}, <strong>{prev.title}</strong>, first. Its test: {prev.test}
        </p>
        <a className="btn-primary" href={prev.route}>
          Go to stage {prev.n}
        </a>
      </div>
    </Page>
  );
}
