import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';
import { ALL_UNLOCKED, collectErrors, ONBOARDED, open, seed } from './helpers';

const ROUTES = [
  '',
  'lesson/rules',
  'lesson/variance',
  'lesson/counting',
  'lesson/betting',
  'lesson/games',
  'trainer',
  'chart',
  'play',
  'counting',
  'truecount',
  'bankroll',
  'martingale',
  'indices',
  'games',
  'casino',
  'exam',
  'certificate',
  'progress',
  'settings',
  'glossary',
  'terms',
  'privacy',
];

test.beforeEach(async ({ page }) => {
  await seed(page, { settings: ONBOARDED, progress: ALL_UNLOCKED });
});

for (const r of ROUTES) {
  test(`#/${r} renders without errors and passes axe`, async ({ page }) => {
    const errs = collectErrors(page);
    await open(page, r);
    // Let workers finish (charts, sims) where the page needs them.
    await page.waitForLoadState('networkidle');
    await expect(page.getByText(/Preparing|Generating|Loading/)).toHaveCount(0, {
      timeout: 45_000,
    });
    await expect(page.getByText(/practice/i).first()).toBeVisible();
    // @axe-core/playwright bundles a newer playwright-core; its Page type differs only in new members.
    const axe = await new AxeBuilder({ page } as unknown as ConstructorParameters<
      typeof AxeBuilder
    >[0])
      .withTags(['wcag2a', 'wcag2aa'])
      .analyze();
    const serious = axe.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical');
    expect(
      serious.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(', ')}`),
    ).toEqual([]);
    expect(errs).toEqual([]);
  });
}

test('honest copy: no hype phrases anywhere in the rendered app', async ({ page }) => {
  const banned =
    /always win|guaranteed (profit|win)|beat the casino|risk-free|can.t lose|sure thing/i;
  for (const r of ROUTES) {
    await open(page, r);
    const text = await page.locator('body').innerText();
    expect(text, `#/${r}`).not.toMatch(banned);
  }
});
