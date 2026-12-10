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
