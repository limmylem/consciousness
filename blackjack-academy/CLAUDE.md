# CLAUDE.md — working guide for Blackjack Academy

Blackjack Academy (working title: `APP_NAME` in `apps/web/src/config/app.ts`)
is a **training tool** that teaches basic strategy and Hi-Lo card counting with
practice chips. Architecture of record: `docs/DESIGN.md`. Choices and
simplifications: `docs/DECISIONS.md`. Milestone log: `docs/MILESTONES.md`.
Launch checklist: `docs/LAUNCH.md`.

This project lives in the `blackjack-academy/` folder of a repository that also
holds an unrelated Python project (MIND). Do not touch files outside this folder
except `.github/workflows/blackjack-academy.yml`.

## Hard rules (never break)

1. Practice chips only, always labelled as such. No slot-style animation,
   jackpots, loot boxes, or rewards tied to winning. Rewards (streaks, mastery)
   come from accuracy and practice only.
2. Never write "always win", "guaranteed profit", "beat the casino" or similar.
   Wherever a profit estimate appears, show risk of ruin and the chance of a
   losing session next to it.
3. Mental techniques only. Nothing usable at a real table: no live card entry,
   no counting overlays, no device-assisted counting, no content on deceiving
   casino staff. No tool for online blackjack.
4. Every number shown to users comes from `packages/engine` (solver or
   simulator) and is covered by tests. Never type a house edge, index or chart
   in from memory. Reference values in tests are the only hand-typed numbers,
   and they are labelled as references.
5. Responsible-use features (age gate, helplines, break reminders, variance
   education) are required, not optional.
6. No real-money play, no affiliate links, no gambling promotions, never charge
   based on winnings.

## Layout

- `packages/engine/` pure TypeScript, no DOM. Rules, cards, RNG, shoe, hand
  evaluation, round state machine, strategy solver (infinite deck + finite
  composition-dependent), chart generation, counting systems, true count,
  simulator, index generator, bet ramp / Kelly / risk maths, game rating.
- `apps/web/` React + Vite + Tailwind + Zustand + Dexie PWA.
  - `src/config/` app name, region / helplines, presets, thresholds
  - `src/workers/` Web Workers for simulation and index generation
  - `src/store/` Zustand stores, Dexie persistence
  - `src/features/` one folder per module (trainer, play, counting, ...)
  - `src/components/` shared UI (cards SVG, chart grid, layout)
  - `src/content/` lessons and glossary (original text)
- `docs/` DESIGN, DECISIONS, MILESTONES

## Commands (run from `blackjack-academy/`)

- `npm install` install all workspaces
- `npm test` engine + web unit tests (Vitest)
- `npm run test:slow` slow simulation validation (tolerance bands)
- `npm run lint` ESLint + `tsc --noEmit` for every workspace
- `npm run format` Prettier
- `npm run dev` web app on http://localhost:5173
- `npm run build` production build of the web app
- `npm run e2e` Playwright end-to-end tests (builds + previews)

## Conventions

- TypeScript strict. Engine functions are pure where practical; the round
  state machine (`round.ts`) mutates internally for simulator speed and exposes
  immutable snapshots to the UI (see D-004).
- All randomness through `createRng(seed)` (`packages/engine/src/rng.ts`).
  Tests and simulations always pass a seed.
- Tunable numbers and rule presets live in typed config:
  `packages/engine/src/rules.ts` (rule presets), `apps/web/src/config/*`.
- Card values: Ace = 1 internally, ten-value cards = 10. Upcard index 1..10.
- Heavy work (simulation, index generation, finite-deck charts) runs in Web
  Workers from the UI.
- UI copy: calm, factual, no hype. Every page shows "practice chips" where
  chips appear. Footer shows the region helpline.
- After each milestone: `npm test`, `npm run lint`, update docs, commit, add a
  summary in `docs/MILESTONES.md` (what works, what is stubbed, what was
  measured). Be honest when results disagree with published figures.
