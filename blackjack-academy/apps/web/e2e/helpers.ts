import { expect, type Page } from '@playwright/test';

/** Write settings/progress straight into IndexedDB (same layout Dexie uses), then reload. */
export async function seed(page: Page, data: { settings?: object; progress?: object }) {
  await page.goto('/');
  await page.evaluate(async (d) => {
    await new Promise<void>((resolve, reject) => {
      // Dexie stores version n as n * 10.
      const req = indexedDB.open('blackjack-academy', 10);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains('kv'))
          req.result.createObjectStore('kv', { keyPath: 'key' });
      };
      req.onerror = () => reject(req.error);
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction('kv', 'readwrite');
        const kv = tx.objectStore('kv');
        if (d.settings) kv.put({ key: 'settings', value: d.settings });
        if (d.progress) kv.put({ key: 'progress', value: d.progress });
        tx.oncomplete = () => {
          db.close();
          resolve();
        };
        tx.onerror = () => reject(tx.error);
      };
    });
  }, data);
  // Leave the app so the next goto is a full load that hydrates from the seeded data.
  await page.goto('about:blank');
}

export const ONBOARDED = { region: 'AU', ageConfirmedAt: 1, onboardedAt: 1, reminderMinutes: 999 };
/** Placement past every stage: every screen unlocked. */
export const ALL_UNLOCKED = { placement: 10 };

export function collectErrors(page: Page): string[] {
  const errs: string[] = [];
  page.on('pageerror', (e) => errs.push(String(e)));
  page.on('console', (m) => {
    if (m.type() === 'error') errs.push(m.text());
  });
  return errs;
}

export async function open(page: Page, hash: string) {
  await page.goto(`/#/${hash}`);
  await expect(page.locator('h1').first()).toBeVisible({ timeout: 30_000 });
  await expect(
    page.getByRole('heading', { name: /Welcome|adults only|Before you start/ }),
  ).toHaveCount(0);
}
