# Launch checklist

Nothing below is done unless ticked. Items marked **blocker** must be done
before any public release.

## Legal and compliance

- [ ] **blocker** Legal review of Terms and Privacy (`features/legal/Legal.tsx`
      is a draft placeholder and says so on screen).
- [ ] **blocker** Verify minimum ages and helpline numbers for every region in
      `apps/web/src/config/regions.ts` against official sources; set
      `verified: true` per region.
- [ ] Check app-store and payment-provider policies for gambling-adjacent
      education apps in each launch country.
- [ ] Confirm no copy implies guaranteed results (lint rule + e2e test exist;
      a human read-through is still needed).

## Payments (not wired, D-011)

- [ ] Stripe checkout for fixed-price modules (`PRO_MODULES` in config).
      Never charge based on winnings, never sell chips.
- [ ] Entitlement storage; keep learning-progress unlocks separate from
      purchases.
- [ ] Refund policy page.

## Accounts and sync (optional, not built)

- [ ] Only if needed: opt-in account with sync of the export format. Today all
      data stays on the device (Settings: export / import / delete).

## Quality

- [x] Engine tests, slow simulation validation, web unit tests, Playwright e2e
      with axe on desktop and mobile emulation.
- [ ] Lighthouse run and real-device testing (iOS Safari, Android Chrome).
- [ ] Screen-reader pass (VoiceOver, TalkBack) beyond automated axe checks.
- [ ] Replace the generated icon with final artwork (original, no casino
      branding).

## Responsible use

- [x] Age gate, region helplines in the footer, break reminders, variance
      education in onboarding, risk next to profit estimates.
- [ ] Review helpline wording with a problem-gambling service.
