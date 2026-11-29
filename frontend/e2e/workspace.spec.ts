import { expect, test, type Page } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import { healthFixture, statsFixture } from '../src/test/fixtures';

async function mockDataset(page: Page) {
  const questions: unknown[] = [];
  await page.route(/\/(health|api\/dataset\/stats|api\/chat)$/, async (route) => {
    const request = route.request();
    const headers = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Headers': 'Content-Type, Accept',
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    };
    if (request.method() === 'OPTIONS') {
      await route.fulfill({ status: 204, headers });
      return;
    }
    const path = new URL(request.url()).pathname;
    const body = path === '/health' ? healthFixture : path === '/api/dataset/stats' ? statsFixture : {
      answer: '## A grounded perspective\n\nJaipur conversations in the dataset.',
      latency_ms: 28, status: 'success',
    };
    if (path === '/api/chat') questions.push(request.postDataJSON());
    await route.fulfill({ status: 200, headers, contentType: 'application/json', body: JSON.stringify(body) });
  });
  return questions;
}

async function expectAccessible(page: Page) {
  const result = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze();
  expect(result.violations).toEqual([]);
}

test('desktop production workspace, themes, and a real stateless browser request', async ({ page }, testInfo) => {
  const questions = await mockDataset(page);
  const runtimeErrors: string[] = [];
  page.on('pageerror', (error) => runtimeErrors.push(error.message));
  await page.goto('/');
  await expect(page.locator('.desktop-sidebar .connection-status')).toContainText('Dataset connected');
  await page.evaluate(async () => { await document.fonts.ready; });
  await expect(page.getByRole('heading', { name: 'Your dataset. A clearer perspective.' })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('workspace-light.png') });
  await expectAccessible(page);

  await page.getByRole('button', { name: 'Collapse sidebar' }).click();
  await expect(page.locator('.desktop-sidebar')).toHaveCSS('width', '72px');
  await page.getByRole('button', { name: 'Expand sidebar', exact: true }).click();
  await expect(page.locator('.desktop-sidebar')).toHaveCSS('width', '274px');
  await page.getByRole('button', { name: 'Use dark theme' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await page.screenshot({ path: testInfo.outputPath('workspace-dark.png') });
  await expectAccessible(page);

  await page.getByRole('button', { name: 'Use example: What are people saying about Jaipur?' }).click();
  const input = page.getByRole('textbox', { name: 'Ask a question about your dataset' });
  await expect(input).toBeFocused();
  await expect(input).toHaveValue('What are people saying about Jaipur?');
  expect(questions).toEqual([]);
  await input.press('Enter');
  await expect(page.getByText('Jaipur conversations in the dataset.', { exact: true })).toBeVisible();
  await expect(page.getByText('Dataset response', { exact: true })).toBeVisible();
  await expect(page.getByText('28 ms', { exact: true })).toBeVisible();
  expect(questions).toEqual([{ question: 'What are people saying about Jaipur?', max_steps: 5 }]);
  await expectAccessible(page);

  await page.getByRole('button', { name: 'Clear chat', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Your dataset. A clearer perspective.' })).toBeVisible();
  await expect(input).toBeFocused();
  expect(runtimeErrors).toEqual([]);
});

test('responsive composer bounds and native mobile drawer focus management', async ({ page }, testInfo) => {
  const questions = await mockDataset(page);
  await page.goto('/');
  await expect(page.locator('.desktop-sidebar .connection-status')).toContainText('Dataset connected');
  for (const viewport of [
    { width: 1440, height: 900 }, { width: 1024, height: 768 },
    { width: 820, height: 1180 }, { width: 390, height: 844 }, { width: 320, height: 568 },
  ]) {
    await page.setViewportSize(viewport);
    const inputBounds = await page.getByRole('textbox', { name: 'Ask a question about your dataset' }).boundingBox();
    const sendBounds = await page.getByRole('button', { name: 'Send question' }).boundingBox();
    expect(inputBounds).not.toBeNull();
    expect(sendBounds).not.toBeNull();
    expect(inputBounds!.x).toBeGreaterThanOrEqual(0);
    expect(inputBounds!.x + inputBounds!.width).toBeLessThanOrEqual(viewport.width);
    expect(sendBounds!.x + sendBounds!.width).toBeLessThanOrEqual(viewport.width);
    expect(sendBounds!.y + sendBounds!.height).toBeLessThanOrEqual(viewport.height);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
  }

  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: testInfo.outputPath('workspace-mobile.png') });
  await expectAccessible(page);
  const trigger = page.getByRole('button', { name: 'Open sidebar' });
  await trigger.click();
  const dialog = page.getByRole('dialog', { name: 'Dataset sidebar' });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole('button', { name: 'Close sidebar' })).toBeFocused();
  for (let step = 0; step < 8; step += 1) {
    await page.keyboard.press('Tab');
    expect(await dialog.evaluate((element) => element.contains(document.activeElement))).toBe(true);
  }
  await expectAccessible(page);
  await page.keyboard.press('Escape');
  await expect(dialog).not.toBeVisible();
  await expect(trigger).toBeFocused();

  await page.getByRole('button', { name: 'Open prompt library' }).click();
  const library = page.getByRole('dialog', { name: 'Prompt library' });
  await library.getByRole('button', { name: 'Use example: What is the average number of shares?' }).click();
  const input = page.getByRole('textbox', { name: 'Ask a question about your dataset' });
  await expect(input).toHaveValue('What is the average number of shares?');
  await expect(input).toBeFocused();
  expect(questions).toEqual([]);
  await input.press('Shift+Enter');
  await expect(input).toHaveValue('What is the average number of shares?\n');
  expect(questions).toEqual([]);

  await page.setViewportSize({ width: 1440, height: 900 });
  await input.fill('Explore the social-media dataset and explain what people are saying about books, travel, and Jaipur.');
  const wideHeight = await input.evaluate((element) => element.clientHeight);
  await page.setViewportSize({ width: 320, height: 568 });
  await expect.poll(() => input.evaluate((element) => element.clientHeight)).toBeGreaterThan(wideHeight);
  await expect(input).toHaveValue('Explore the social-media dataset and explain what people are saying about books, travel, and Jaipur.');
  expect(questions).toEqual([]);
});
