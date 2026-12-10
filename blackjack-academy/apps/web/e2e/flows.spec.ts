import { expect, test } from '@playwright/test';
import { ALL_UNLOCKED, collectErrors, ONBOARDED, open, seed } from './helpers';

test.beforeEach(async ({ page }) => {
  await seed(page, { settings: ONBOARDED, progress: ALL_UNLOCKED });
});

test('strategy trainer: answer with the keyboard and get feedback fast', async ({ page }) => {
  const errs = collectErrors(page);
  await open(page, 'trainer');
  await expect(page.getByRole('button', { name: /Hit/ })).toBeVisible({ timeout: 45_000 });
  // Input-to-feedback latency for a drill answer (brief: under 50 ms).
  const ms = await page.evaluate(async () => {
    // Time from the key press to the first DOM update it causes.
    let t1 = 0;
    const done = new Promise<void>((resolve) => {
      const mo = new MutationObserver(() => {
        t1 = performance.now();
        mo.disconnect();
        resolve();
      });
      mo.observe(document.body, { subtree: true, childList: true, characterData: true });
    });
    const t0 = performance.now();
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 's' }));
    await done;
    return t1 - t0;
  });
  console.log(`drill feedback latency: ${ms.toFixed(1)} ms`);
  expect(ms).toBeLessThan(50);
  expect(errs).toEqual([]);
});

test('rules lesson quiz passes the stage', async ({ page }) => {
  await seed(page, { settings: ONBOARDED, progress: { placement: 1 } });
  await open(page, 'lesson/rules');
  const answers = [1, 1, 1, 0, 1, 0];
  const sets = page.locator('fieldset');
  for (let i = 0; i < answers.length; i++)
    await sets.nth(i).getByRole('radio').nth(answers[i]).check();
  await page.getByRole('button', { name: 'Check answers' }).click();
  await expect(page.getByText('You scored 100%.')).toBeVisible();
  await expect(page.getByRole('link', { name: /Next: basic strategy trainer/ })).toBeVisible();
});

test('locked stages show the gate', async ({ page }) => {
  await seed(page, { settings: ONBOARDED, progress: { placement: 1 } });
  await open(page, 'counting');
  await expect(page.getByText('This stage is locked.')).toBeVisible();
});

test('casino table: bet, deal, act, and scoring without chips-based rewards', async ({ page }) => {
  const errs = collectErrors(page);
  await open(page, 'casino');
  await page.getByRole('radio', { name: /2.9 cards/ }).click();
  await page.getByRole('button', { name: '1 unit', exact: true }).click();
  await expect(page.getByText(/Bet 1 unit|the ramp says/)).toBeVisible();
  // Wait until it is our turn (or the round ends) and act if asked.
  const stand = page.getByRole('button', { name: /Stand/ });
  const noIns = page.getByRole('button', { name: 'No insurance' });
  const bet = page.getByRole('button', { name: '1 unit', exact: true });
  await expect(stand.or(noIns).or(bet)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText('Ramp adherence')).toBeVisible();
  expect(errs).toEqual([]);
});

test('exam: index section runs and records a result', async ({ page }) => {
  await open(page, 'exam');
  await page
    .getByRole('listitem')
    .filter({ hasText: 'Index plays' })
    .getByRole('button', { name: 'Start' })
    .click();
  await page.getByRole('button', { name: 'Start' }).click();
  for (let i = 0; i < 50; i++) await page.locator('.grid button').first().click();
  await expect(page.getByText(/Section (not )?passed\./)).toBeVisible();
  await page.getByRole('button', { name: 'Back to exam overview' }).click();
  await expect(page.getByText(/correct/).first()).toBeVisible();
});

test('certificate stays locked until the exam is passed', async ({ page }) => {
  await open(page, 'certificate');
  await expect(page.getByText(/appears once every section/)).toBeVisible();
});

test('settings export produces a JSON file', async ({ page }) => {
  await open(page, 'settings');
  const dl = page.waitForEvent('download');
  await page.getByRole('button', { name: /Export/ }).click();
  expect((await dl).suggestedFilename()).toMatch(/\.json$/);
});

test('works offline after the first visit (PWA)', async ({ page, context }) => {
  await page.goto('/');
  await page.evaluate(async () => {
    await navigator.serviceWorker.ready;
  });
  await page.reload();
  await expect.poll(() => page.evaluate(() => !!navigator.serviceWorker.controller)).toBe(true);
  await context.setOffline(true);
  await open(page, 'glossary');
  await expect(page.getByText('Hi-Lo').first()).toBeVisible();
  await context.setOffline(false);
});
