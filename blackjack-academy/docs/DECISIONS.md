# Decisions

Each entry: the choice, why, and what it would take to reverse.

## D-001 Project lives in a subfolder of the existing repository

The session's only repository is an unrelated project (MIND). To avoid touching
it, Blackjack Academy is self-contained in `blackjack-academy/` with its own
CLAUDE.md and docs, plus one CI workflow file. Moving it to its own repository
later is `git subtree split --prefix blackjack-academy`.

## D-002 npm workspaces, Vite + React SPA (no Next.js)

There are no server-rendered marketing pages yet; a static SPA/PWA is simplest
and hosts anywhere. Revisit if marketing pages need SSR.

## D-003 TypeScript 6.0, not 7

typescript-eslint supports TypeScript < 6.1 at the time of writing.

## D-004 Round state machine mutates internally

`round.ts` is used both by the UI and by the simulator (millions of rounds).
One implementation keeps rules consistent; mutation keeps simulation fast.
The UI only sees `snapshot()` copies, so React state stays immutable.

## D-005 Chart of record: composition-dependent, averaged per cell

Every deck count uses the finite (composition-dependent) solver, averaged over
the two-card hands that make up each chart cell, weighted by their chance of
being dealt. An infinite-deck chart was tried first for 4+ decks but it differs
from published 4–8 deck charts at A,2 vs 5 and A,4 vs 4 (real composition
effects), so it is used only for fast previews, index generation and hit/stand
EVs of multi-card hands. Hit continuations inside the finite solver play
composition-dependent optimal, which very slightly overstates hit EV compared
with a strictly total-dependent strategy. Cost: about 1–2 s per rule set,
cached, run in a worker.

## D-006 Finite-shoe split EV approximation

Exact composition-dependent split EV is expensive. Each split hand is valued
composition-dependently with both pair cards and the upcard removed (the hand
then plays optimally with or without DAS). The chance of drawing another pair
card, which drives resplits, uses the post-split composition held fixed, and
the branching over resplits is the exact infinite-deck recursion. A first
version that also treated the hand's own draws as an infinite deck got single
deck 2,2 vs 3 wrong; this version matches the published single-deck chart.

## D-007 Index generation by linear count shift

A Hi-Lo true count of T is modelled as an infinite deck whose per-deck
composition has T/2 fewer low cards (2–6) and T/2 more high cards (T, A),
spread evenly over ranks of each group; neutral cards unchanged. The infinite
solver is run at true counts on a 0.1 grid; the index is the crossover rounded
to the nearest integer. Published indices come from full simulations and
differ in some cells; tests compare within a tolerance and every disagreement
is listed in `docs/MILESTONES.md`.

## D-008 EV convention and no-peek games (ENHC)

In a peek game, decision EVs are conditional on the dealer not having
blackjack (the decision is made after the peek). In a no-peek game they are
unconditional and a dealer blackjack takes everything committed to the hand
(doubles and splits included): the dealer distribution keeps the blackjack
probability and every stand value subtracts it per unit bet, so doubles and
splits lose more automatically. The round engine settles the same way.

## D-009 Spaced repetition: Leitner boxes with due times

Simpler than full SM-2 and easy to explain; intervals in config.

## D-010 Simple hash router

A tiny hash router instead of a routing library: fewer dependencies, works on
any static host and offline.

## D-011 Paid modules not wired

Stripe and entitlements are M13. Until then every module is unlocked by
learning progress only; "Pro" modules are marked in config, nothing is charged.

## D-012 Casino table and exam use the drill ramp

The casino-realism table scores bet sizing against the fixed 1–12 drill ramp
(`DRILL_RAMP` in `TrueCountDrill.tsx`), not a ramp saved from the bet ramp
builder. Simplest consistent target; saving a personal ramp is a later step.

## D-013 Exam strategy section uses first decisions

"200 hands at table speed" is implemented as 200 first decisions on random
two-card hands (every chart cell is reachable), each within
`EXAM.strategyMaxMs`. Later decisions in a hand (after hitting) are practised
in play mode and the casino table, not in the exam.

## D-014 Exam deck counts hold back 1–4 cards

A full deck always sums to 0, so each exam deck holds back 1–4 random cards
and asks for the running count of the cards shown.

## D-015 Lesson figures computed at render time

Lessons quote no numbers from memory. The variance lesson runs a 100k-round
simulation in the worker; the game selection lesson computes infinite-deck
house edges for each rule change (labelled as infinite-deck figures); the
rules lesson computes dealer bust chances.

## D-016 End-to-end tests seed IndexedDB directly

Playwright tests write settings and progress straight into the Dexie table,
then load the app, so each screen can be tested without replaying
onboarding. `@axe-core/playwright` bundles a newer `playwright-core`; the
tests cast its `Page` type (runtime is compatible).

## D-017 Artifact build

`npm run build:artifact -w @bja/web` builds into `apps/web/dist-artifact`
for a sandboxed embed: no service worker (the PWA plugin is disabled), no
file download for export (a "Copy data" button instead), no print button.
Storage failures are ignored so the app keeps working in memory.
