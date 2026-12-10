# Milestones

Each entry says what works, what is stubbed and what was measured.

## M0 — repo, tooling, CI, docs

- npm workspaces (`packages/engine`, `apps/web`), TypeScript 6.0 strict,
  ESLint (flat config, includes an honest-copy rule that rejects phrases such
  as "always win" or "guaranteed profit" in code and JSX), Prettier, Vitest,
  GitHub Actions workflow (`.github/workflows/blackjack-academy.yml`: format,
  lint, unit tests, build; slow validation; Playwright e2e).
- CLAUDE.md, DESIGN.md, DECISIONS.md, README with the honest framing.
- The project lives in a subfolder of an unrelated repository (D-001).

## M1 — engine core

- Seeded RNG (sfc32 via splitmix32), cards, rules with presets, hand totals,
  shoe (cut card, burn, discard tray, CSM), round state machine (peek and
  no-peek, insurance, late surrender, double restrictions, DAS, split up to N
  hands, resplit aces, one card on split aces, 3:2 / 6:5).
- Tests: unit tests with rigged shoes for payouts, peek / no-peek, H17 / S17,
  splits, split aces, surrender; fast-check properties for shuffling, hand
  totals, card conservation in the shoe and random play always settling.

## M2 — strategy solver and generated charts

- Dealer distributions: infinite deck (recursive) and finite shoe (exact
  enumeration; a precomputed sequence table makes it 6–9× faster with
  identical results to 1e-12).
- Infinite-deck solver (exact split recursion with resplits, DAS, RSA) and a
  composition-dependent finite solver (D-006 for splits).
- Charts generated per rule set by averaging finite EVs over each cell's
  two-card hands (D-005); house edge computed analytically from the chart.
- **Measured against published charts (test references):**
  - 6D S17 DAS LS: all cells match.
  - 6D H17 DAS LS: all cells match (11 vs A double, 15 vs A and 17 vs A
    surrender, 8,8 vs A surrender-else-split, A,7 vs 2 and A,8 vs 6 double).
  - 1D H17 no DAS: all cells match. The first split model got 2,2 vs 3 wrong
    (hit instead of split); fixed by valuing split hands composition-
    dependently.
  - The infinite-deck chart differs from the 6-deck chart at A,2 vs 5 and
    A,4 vs 4; this is a real composition effect, so the finite model is the
    chart of record.
- **House edge (analytic, player expectation):** 6D S17 DAS LS −0.330%;
  6D S17 DAS no surrender −0.402%; 8D −0.430%; 1D H17 no DAS −0.152%. These
  sit inside the published ranges used as test bands.
- Timing: a full finite chart takes about 0.75 s (1 deck) to 1.8 s (8 decks)
  in Node on this machine.

### Engine work done ahead of later milestones

- Counting systems (Hi-Lo; KO, Omega II, Zen as data), true count with four
  rounding conventions, decks-remaining estimate.
- Index generator (D-007). Against published S17 Illustrious 18 and Fab 4:
  19 of 22 exact; three off by one (12 vs 3: +1 vs +2; 16 vs 9: +4 vs +5;
  15 vs A surrender: +2 vs +1). Under H17, 11 vs A falls to 0 and 10 vs A to
  +3, as expected.
- Monte Carlo simulator using the same round engine. Validation (slow suite):
  flat basic strategy −0.345% ± 0.129% (3M rounds) vs analytic −0.330%;
  Hi-Lo with a 1–12 ramp and indices at 75% penetration +0.96%
  (95% CI 0.75–1.17%, 3M rounds); the same counter at a continuous shuffler
  −0.19% (no edge). About 3 s per million rounds in Node.
- Risk maths: risk of ruin, n0, losing-session probability, fan chart,
  fractional Kelly ramp recommendation; game warnings and a documented
  heuristic counting-suitability rating.

## M3 — basic strategy trainer and chart view

- Works: adaptive trainer (Leitner SRS per chart cell, weak/slow cells come
  back sooner), mastery mode (200 in a row), focus filters (hard/soft/pairs),
  keyboard H/S/D/P/R, feedback with the engine's reason and EV cost of the
  mistake, accuracy heat map; chart view generated per rule set with legend
  and colour-blind-safe palette.
- Measured: keypress-to-DOM-update latency 3.5 ms (headless Chromium,
  Playwright `flows.spec.ts`; target < 50 ms).

## M4 — practice table

- Works: full rounds through the engine `Round` (splits, doubles, surrender,
  insurance decision, peek/ENHC), other players, hints, decision cost, a
  session summary comparing expected and actual results (practice chips).

## M5 — counting trainer

- Works: single cards, pairs (cancellation), groups, full deck with timing,
  multi-deck shoe with random checks, table-speed rounds with distraction
  mode (synthesised table noise only if sound is on, visual clutter, chatter,
  questions), drift report.

## M6 — true count

- Works: discard-tray estimation (half/quarter deck), conversion with four
  rounding conventions, combined drill ending with the ramp bet, mastery
  (20 prompts ≥ 90%).

## M7 — simulator, bet ramp builder, risk

- Works: ramp recommendation from simulated edge by true count and
  fractional Kelly, editable ramp, custom simulation in a worker with
  progress, risk panel (risk of ruin, chance of a losing session, n0, fan
  chart) next to every profit estimate; Martingale page (flat vs Martingale,
  300k rounds, distribution of session results).
- Fixed in this milestone: Martingale bet after a push stayed doubled
  (`betFor`), now keeps the last bet.

## M8 — index plays

- Works: Illustrious 18 + Fab 4 generated for the chosen rules (D-007),
  SRS drill with two-choice prompts, generated index table.
- Measured: see M2 (19/22 exact vs published S17 values, three off by one).

## M9 — game selection

- Works: rule presets and custom rules, house edge from the finite solver,
  warnings (6:5, CSM, shallow penetration, no-hole-card), heuristic counting
  rating (documented weights), quick counter simulation, "train with these
  rules", explanation of why online games cannot be counted.

## M10 — casino realism and certification

- Works: casino table (three seats, dealer pace, cut card and shuffle notice,
  distractions, count checks, decisions scored with indices at the current
  true count, insurance by index, ramp adherence, average drift).
  Certification exam with five sections (thresholds in `EXAM`): strategy
  200 first decisions at table speed with no mistakes (D-013), five deck
  counts under 30 s (D-014), a 6-deck shoe with distractions and checks
  within ±1, 50 true count prompts ≥ 95%, 50 index prompts ≥ 95%.
  Certificate page (print / copy as text, nothing uploaded) with a
  disclaimer that it is not a qualification and predicts nothing at a table.
- Stubbed: none of the exam sections; certificates are not signed or
  verifiable (no server).

## M11 — skill tree, plan, analytics, storage

- Works: nine-stage path with locks, placement, daily plan, progress page
  (accuracy, speed, SRS boxes, practice days, history), local-first Dexie
  storage with export / import / delete.
- Fixed: the plan generator dropped short stages (rules, variance, games)
  from 7-day plans; found by a new unit test.

## M12 — PWA, accessibility, performance, responsible use, honest copy

- Works: installable PWA, offline after the first visit (e2e test with the
  network off); axe (WCAG 2 A/AA) finds no serious or critical issues on any
  of the 23 screens, desktop and Pixel 7 emulation; one contrast issue (text
  on the "double" colour) found and fixed. Honest-copy checks: ESLint rule on
  all source strings, a unit test on lesson and glossary text, and an e2e
  test on the rendered text of every screen. Age gate, region helplines,
  break reminders, first-run variance demo, risk next to profit.
- Lessons: rules, variance, Hi-Lo, betting, game selection (original text,
  all figures computed, D-015) with quizzes that pass stages; glossary.
- Tests: engine 59 (+ slow validation suite), web unit 18, e2e 35 per device
  profile (70 total), all passing.
- Not measured: Lighthouse scores and real-device performance (only
  Playwright emulation).

## M13 — launch checklist

- See `docs/LAUNCH.md`. Not done: payments (D-011), accounts and sync,
  legal review of the draft Terms and Privacy pages, verification of
  helpline numbers and ages per region.
