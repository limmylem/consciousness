import { expect, test } from '@playwright/test';
import { collectErrors } from './helpers';

test('age gate refuses under-age users', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: /under/i }).click();
  await expect(page.getByRole('heading', { name: 'This app is for adults only' })).toBeVisible();
});

test('onboarding: age gate, honest framing, variance demo, placement, plan', async ({ page }) => {
  const errs = collectErrors(page);
  await page.goto('/');
  // Helpline is visible from the first screen.
  await expect(page.getByText('1800 858 858').first()).toBeVisible();
  await page.getByRole('checkbox').check();
  await page.getByRole('button', { name: 'Continue' }).click();
  await page.getByRole('button', { name: 'I understand' }).click();
  await page.getByRole('button', { name: 'Continue' }).click();
  const groups = await page.locator('fieldset').all();
  for (const g of groups) await g.getByRole('radio').first().check();
  await page.getByRole('button', { name: 'See my starting point' }).click();
  await page.getByRole('button', { name: 'Continue' }).click();
  await page.getByRole('button', { name: 'Start training' }).click();
  await expect(page.getByRole('heading', { name: 'Your training' })).toBeVisible();
  await expect(page.getByRole('heading', { name: /Rules and table basics/ })).toBeVisible();
  expect(errs).toEqual([]);
});
