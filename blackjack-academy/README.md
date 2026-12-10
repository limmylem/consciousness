# Blackjack Academy (working title)

A training app that teaches you to make the mathematically best decision on
every blackjack hand (basic strategy) and to count cards with Hi-Lo: running
count, true count, bet ramps and index plays. Practice chips only.

## What this app is honest about

- **It does not promise profit.** Nobody wins every session. Basic strategy
  only reduces the house edge; under good rules the casino keeps a small
  advantage (the app computes it for your rule set; for a common 6-deck game it
  is about 0.3–0.4%, see `docs/MILESTONES.md`). Counting with a large bet spread can move the edge to the
  player by roughly half a percent to one and a half percent, with very large
  swings. Losing sessions, and losing weeks, are normal even with an edge. Every
  figure the app shows comes from its own solver and simulator, with the number
  of hands simulated and a confidence interval.
- **Casinos can refuse you.** Mental card counting is legal in most places,
  but casinos are private businesses and can refuse service to or ban
  counters.
- **Most online blackjack cannot be counted.** Online games usually reshuffle
  every hand, and continuous shuffling machines in casinos do the same thing.
  Counting gives no edge there; the app's game-selection module shows why.
- **It is a training tool.** No real-money play, no betting, no casino
  affiliate links, no gambling promotions. Nothing in the app is meant to be
  used at a real table.

If gambling is causing you harm: in Australia call Gambling Help Online on
1800 858 858 or visit gamblinghelponline.org.au (24/7, free, confidential).
Other regions are listed in the app's settings.

## Development

```
npm install
npm test          # engine + web unit tests
npm run test:slow # simulation validation
npm run lint
npm run dev       # http://localhost:5173
npm run e2e       # Playwright
```

See `CLAUDE.md` for conventions, `docs/DESIGN.md` for architecture,
`docs/DECISIONS.md` for choices and `docs/MILESTONES.md` for progress.

## Further reading (references only; no text or tables are copied)

- Edward O. Thorp, _Beat the Dealer_
- Peter A. Griffin, _The Theory of Blackjack_
- Don Schlesinger, _Blackjack Attack_
- Stanford Wong, _Professional Blackjack_
