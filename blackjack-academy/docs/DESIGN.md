# Blackjack Academy — design

## 1. Purpose and framing

A training tool that takes a beginner to accurate basic strategy and Hi-Lo
counting (running count, true count, bet ramp, index plays) at table speed.
It never promises profit. It uses practice chips only. It teaches that most
online blackjack and continuous shuffling machines cannot be counted, and that
casinos may refuse service to counters. It contains nothing meant to be used
at a real table.

All figures shown to users are produced by the engine in this repo and checked
by tests; published figures appear only in tests, as references.

## 2. Architecture

```
blackjack-academy/
  packages/engine     pure TS (no DOM)   <- unit + property tests (Vitest, fast-check)
  apps/web            React/Vite PWA      <- Vitest (logic), Playwright (e2e)
     workers/*.ts     Web Workers that import the engine
```

The engine is the single source of truth. The web app never re-implements
blackjack rules or maths: it calls engine functions or posts jobs to a worker
that calls them.

### 2.1 Engine modules (`packages/engine/src`)

| module                 | responsibility                                                                                                                                                            |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rng.ts`               | seeded PRNG (sfc32 seeded via splitmix32), `shuffle`, `int`, `pick`                                                                                                       |
| `cards.ts`             | ranks, suits, `Card`, value (A=1, T/J/Q/K=10), deck building                                                                                                              |
| `rules.ts`             | `Rules` type, validation, named presets, rule descriptions                                                                                                                |
| `hand.ts`              | totals, softness, blackjack, bust, pair detection                                                                                                                         |
| `shoe.ts`              | multi-deck shoe, shuffle, burn, cut card / penetration, CSM, discard tracking, composition                                                                                |
| `round.ts`             | one round of blackjack at a table with N seats: deal, peek, insurance, surrender, double, split/resplit, dealer play, settlement. Mutable internally, `snapshot()` for UI |
| `strategy/dealer.ts`   | dealer final-total distributions: infinite deck (from a probability vector) and finite (from a composition)                                                               |
| `strategy/infinite.ts` | total-dependent EVs for stand/hit/double/split/surrender for any probability vector                                                                                       |
| `strategy/finite.ts`   | composition-dependent EVs for a specific shoe composition                                                                                                                 |
| `strategy/chart.ts`    | generate a full basic strategy chart for a rule set; chart lookup with fallbacks; EV cost of a decision                                                                   |
| `counting.ts`          | counting systems as data (Hi-Lo; KO, Omega II, Zen Count as stretch), running count, true count with rounding conventions, decks-remaining estimate                       |
| `indices.ts`           | index generator: EV crossover per true count; Illustrious 18 and Fab 4 definitions                                                                                        |
| `sim.ts`               | Monte Carlo simulator: basic strategy, counting with bet ramp and indices; reports mean, SD, 95% CI, hands simulated                                                      |
| `risk.ts`              | Kelly, n0, risk of ruin, losing-session probability, percentile fan chart, recommended ramp                                                                               |
| `progression.ts`       | Martingale / progression simulation for the explainer                                                                                                                     |
| `gameRating.ts`        | house edge + counting suitability rating + warnings for a table                                                                                                           |

### 2.2 Strategy solver

- **Infinite deck (fast path).** Given a probability vector over card values
  1..10 (default 1/13 each, 4/13 for ten), compute dealer final distributions
  (17..21, bust; blackjack handled separately with peek / no-peek), then
  player EVs by dynamic programming over (total, soft). Split EV is exact for
  an infinite deck with a branching recursion over open hands up to
  `maxSplitHands`, with DAS, RSA and one-card split aces.
  The same solver with a _shifted_ probability vector models a given Hi-Lo
  true count (D-007); that is how indices are generated.
- **Finite shoe (composition-dependent).** Given exact counts per rank, compute
  dealer distributions by recursive enumeration with memoisation keyed on the
  dealer's cards, and player hit/stand/double EVs by recursion over the
  player's cards removed from the shoe. Split EV uses the post-split
  composition as a fixed draw distribution (standard approximation, D-006).
- **Chart generation.** For each cell (hard 5–21, soft 13–21, pairs) and
  upcard, average the EV of each action over every two-card starting hand that
  maps to that cell, weighted by its probability, then pick the best action
  and the best fallback when the first choice is not allowed (no double after
  two cards, no surrender after the first decision). Infinite-deck model for
  4+ decks; composition-dependent for 1–2 decks. Cached per rule set.
- **Verification.** Tests compare generated charts with well-known published
  charts for standard rule sets (references typed in the test files); any
  disagreement is documented in the test.

### 2.3 Simulator

Plays real rounds with `round.ts` from a seeded shoe: basic strategy from the
generated chart, optional Hi-Lo counting with bet ramp, insurance at index and
index plays. Reports result per initial bet with a 95% confidence interval and
the number of hands. Runs in a Web Worker in chunks, reporting progress.

### 2.4 Risk maths

From simulated mean and SD per round and a ramp: win rate per 100 rounds and
per hour (hands/hour is config), SD per hour, n0 = (SD/mean)^2, risk of ruin
(continuous approximation `exp(-2 μ B / σ²)`; when μ ≤ 0 it is 100%), losing
session probability (normal approximation), percentile fan chart over N hours.
Kelly: optimal bet fraction ≈ edge / variance; ramp recommended as a fraction
of Kelly per true count, rounded to table units and clamped to table limits.

## 3. Web app

### 3.1 Screens

Onboarding (age gate, region, honest framing, variance basics, helplines,
placement quiz) → Home (learning path, daily plan, streak) → modules:

1. Rules and table basics (lesson + quiz)
2. Basic strategy trainer (SRS per cell, heat map, speed targets, mastery test) + chart
3. Risk and variance (lesson + simulator demos)
4. Hi-Lo counting trainer (singles, pairs, groups, full deck, multi-deck, table speed, count checks, distraction)
5. True count drills (discard tray estimation, RC→TC, combined with bet)
6. Bet ramp builder, bankroll and risk tools, Martingale explainer
7. Index play drills
8. Game selection tool
9. Casino-realism table and certification exam
   Plus: practice table (play mode), glossary, settings (rules, region, reminders,
   sound, data export/import/delete), legal placeholders.

### 3.2 State and storage

- Zustand stores: settings (rules, region, sound, reminders), progress (SRS
  cards, mastery per skill, stage unlocks, streak, history).
- Dexie (IndexedDB) persistence, debounced writes; JSON export / import;
  "delete all my data".
- All computation goes through the engine; workers for simulations and
  finite-deck charts.

### 3.3 Learning engine

- Spaced repetition: a simplified SM-2 / Leitner scheduler per item (chart
  cell × rule set, index play, etc.). Weak items are over-sampled.
- Mastery per skill from rolling accuracy and response time. Stages unlock on
  passing that stage's mastery test.
- Daily plan generator: placement quiz + minutes per day → day-by-day plan
  of N days (14 / 30) across stages.

### 3.4 Responsible use

Age gate (18, or 21 by region; default Australia), region helplines in
onboarding, settings and the footer (config, flagged "verify before launch"),
first-run variance education, session-time reminders and break prompts,
risk shown next to every profit estimate, no promotions or affiliate links.

### 3.5 Accessibility and look

Mobile-first, dark mode by default with light option, `prefers-reduced-motion`
respected, ARIA labels on cards and controls, colour-blind-safe palette
(actions differ by letter and pattern, not only colour), keyboard shortcuts
(H, S, D, P, R; Space / Enter for next). Original SVG card faces.

## 4. Testing

- Engine: unit tests for every module, fast-check properties (shoe
  conservation, count of a full shoe is 0 for balanced systems, hand totals,
  EV bounds, chart totality).
- Simulation validation (slow suite) with tolerance bands against published
  house edges, and a positive edge for counting under good conditions.
- Web: unit tests for stores/SRS/plan; Playwright e2e for onboarding, trainer,
  play mode, counting and the exam flow; axe accessibility checks; a
  performance check that a drill answer renders in under 50 ms.

## 5. Out of scope

Real-money play; affiliate links or promotions; live-play tools, overlays or
devices for use at a real table; content about deceiving staff; multiplayer
betting; any tool for online blackjack.
