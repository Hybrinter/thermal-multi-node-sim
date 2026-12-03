// Browser check of view.html (run by test_html_view.py; needs Node and Playwright).
// Usage: node view_browser_check.js <view.html> <heatflow page.html> [screenshot folder]
// Loads each page from file://, records console errors, page errors and every request that
// is not file://, switches every selector (environment, pose, life) and tab, checks that no
// finish or coating selector exists, clicks a node, a conductor, a radiation link and a
// surface, checks the side panel, and writes screenshots (deviceScaleFactor 1) when a
// screenshot folder is given (none for an absent or empty argument).
// The geometry tab is one canvas (#geo-c, with the marks on #geo-o above it). After every
// paint #geo-c carries data-scene (environment/pose), data-surfaces (surfaces drawn) and
// data-px (pixels covered); the part list (.part, and .surf of the selected part) is the
// way to pick a surface without knowing where it is drawn.
// Prints one JSON summary line; exit code 1 on any problem.
'use strict';
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');
const { chromium } = require('playwright');

const [pagePath, flowPath, shotDir] = process.argv.slice(2);
const errors = [];
const failed = [];
const problems = [];
let panels = 0;
let scenes = 0;

function check(cond, what) { if (!cond) problems.push(what); }

async function open(browser, file) {
  const ctx = await browser.newContext({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('requestfailed', (r) => failed.push(r.url()));
  page.on('request', (r) => { if (!r.url().startsWith('file:')) failed.push('external ' + r.url()); });
  page.setDefaultTimeout(5000);
  await page.goto(pathToFileURL(file).href);
  return page;
}

async function tab(page, name) { await page.click('#tabs button[data-tab="' + name + '"]'); }
async function painted(page, scene) {
  await page.waitForFunction((s) => document.getElementById('geo-c').dataset.scene === s, scene);
}
async function panelText(page) {
  const hidden = await page.$eval('#panel', (e) => e.hidden);
  return hidden ? '' : await page.$eval('#panel-body', (e) => e.textContent);
}
async function clickFirst(page, selector, expect, what) {
  const n = await page.locator(selector).count();
  check(n > 0, 'no element ' + selector);
  if (!n) return;
  await page.locator(selector).first().dispatchEvent('click');
  const text = await panelText(page);
  check(text.includes(expect), what + ': panel lacks "' + expect + '"');
  if (text.includes(expect)) panels += 1;
}
async function choose(page, id, value) {
  if (await page.$eval('#' + id, (e) => e.disabled)) return;
  await page.selectOption('#' + id, value);
}
async function options(page, id) { return page.$$eval('#' + id + ' option', (os) => os.map((o) => o.value)); }
async function shot(page, name) {
  if (!shotDir) return;
  await page.screenshot({ path: path.join(shotDir, name + '.png'), fullPage: true });
}

async function mainPage(browser) {
  const page = await open(browser, pagePath);
  check(await page.locator('#sel-coating').count() === 0, 'a coating selector exists');
  check((await page.locator('header select').count()) === 3, 'header selectors are not environment, pose, life');
  check(JSON.stringify(await options(page, 'sel-life')) === '["bol","eol"]', 'life selector is not bol, eol');
  for (const env of await options(page, 'sel-env')) {
    await choose(page, 'sel-env', env);
    for (const pose of await options(page, 'sel-pose')) {
      await choose(page, 'sel-pose', pose);
      scenes += 1;
      for (const life of await options(page, 'sel-life')) {
        await choose(page, 'sel-life', life);
        for (const t of ['graph', 'geometry', 'tables', 'validation']) await tab(page, t);
      }
      await tab(page, 'graph');
      check(await page.locator('.gnode').count() > 10, env + '/' + pose + ': few nodes');
      await tab(page, 'geometry');
      await painted(page, env + '/' + pose);
      check(Number(await page.getAttribute('#geo-c', 'data-surfaces')) > 40, env + '/' + pose + ': few surfaces drawn');
      check(Number(await page.getAttribute('#geo-c', 'data-px')) > 1000, env + '/' + pose + ': empty picture');
      check(await page.locator('.part').count() > 10, env + '/' + pose + ': few parts in the list');
    }
  }
  await choose(page, 'sel-env', (await options(page, 'sel-env'))[0]);
  await tab(page, 'graph');
  await page.fill('#g-slider', '-6');
  await page.dispatchEvent('#g-slider', 'input');
  const all = await page.locator('.link.rad').count();
  await page.fill('#g-slider', '-1.5');
  await page.dispatchEvent('#g-slider', 'input');
  check(await page.locator('.link.rad').count() < all, 'slider hides nothing');
  await page.fill('#g-slider', '-2.5');
  await page.dispatchEvent('#g-slider', 'input');
  await shot(page, 'graph');
  await clickFirst(page, '.gnode >> nth=11', 'Mass items', 'node');
  await shot(page, 'graph_node_panel');
  await clickFirst(page, '.link.cond[data-id="backstop_port"]', 'Parts in series', 'conductor');
  await shot(page, 'graph_conductor_panel');
  await clickFirst(page, '.link.rad', 'Surface pairs', 'radiation link');
  check((await panelText(page)).includes('%'), 'radiation link: no pair shares');
  await shot(page, 'graph_radiation_panel');
  await tab(page, 'geometry');
  await painted(page, (await page.inputValue('#sel-env')) + '/' + (await page.inputValue('#sel-pose')));
  const box = await page.locator('#geo-o').boundingBox();
  const mid = [box.x + box.width / 2, box.y + box.height / 2];
  await page.mouse.move(mid[0] - 3, mid[1] - 3);
  await page.mouse.move(mid[0], mid[1]);
  check(!(await page.$eval('#geo-tip', (e) => e.hidden)), 'hover in the picture shows no tooltip');
  await shot(page, 'geometry_hover');
  await page.mouse.click(mid[0], mid[1]);
  check((await panelText(page)).length > 0, 'a click in the picture selects nothing');
  await page.locator('.part:not(.none)').first().dispatchEvent('click');
  check(await page.locator('.part.sel').count() === 1, 'a click in the part list selects no part');
  await clickFirst(page, '.surf', 'Reference loads', 'surface');
  check((await panelText(page)).includes('As written'), 'surface panel: no shape as written');
  for (const life of ['bol', 'eol']) {
    await choose(page, 'sel-life', life);
    const text = await panelText(page);
    check(new RegExp('absorbed \\(' + life + '\\)\\d').test(text), 'surface panel: no absorbed load at ' + life);
  }
  await shot(page, 'geometry');
  await page.click('#panel-close');
  await tab(page, 'tables');
  for (const name of ['Nodes', 'Conductors', 'Surfaces', 'Radiation links', 'Sky regions']) {
    await page.click('.subtabs button:text-is("' + name + '")');
    const rows = await page.locator('table.data tbody tr').count();
    check(rows > 0, 'table ' + name + ' empty');
    await page.locator('table.data th').nth(1).click();
    await page.locator('table.data th').nth(1).click();
    await shot(page, 'tables_' + name.split(' ')[0].toLowerCase());
  }
  await page.click('.subtabs button:text-is("Surfaces")');
  await page.locator('table.data tbody tr').first().click();
  check((await panelText(page)).includes('Sees'), 'table row click: no surface panel');
  await page.click('#panel-close');
  await tab(page, 'validation');
  const firstHead = await page.locator('#page-validation h3').first().textContent();
  check(firstHead.includes('finishes (O1)'), 'validation does not start with the finish table');
  check(!(await page.locator('#page-validation').textContent()).includes('Coating'), 'validation has a coating table');
  await shot(page, 'validation');
}

async function flowPage(browser) {
  const page = await open(browser, flowPath);
  check(!(await page.$eval('#flowbar', (e) => e.hidden)), 'flow bar hidden');
  check(await page.locator('#sel-coating').count() === 0, 'flow page: a coating selector exists');
  check((await page.$eval('#flowbar', (e) => e.textContent)).includes('flux set'), 'flow bar names no flux set');
  check(await page.locator('.lab.flow').count() > 10, 'no flow labels');
  await shot(page, 'flows_graph');
  await clickFirst(page, '.gnode >> nth=11', 'T mean', 'flow node');
  await shot(page, 'flows_node_panel');
  await tab(page, 'tables');
  await page.click('.subtabs button:text-is("Heat flows")');
  check(await page.locator('table.data tbody tr').count() > 20, 'flow table short');
  await shot(page, 'flows_table');
}

(async () => {
  if (shotDir) fs.mkdirSync(shotDir, { recursive: true });
  const browser = await chromium.launch();
  try {
    await mainPage(browser);
    await flowPage(browser);
  } catch (e) {
    problems.push('exception: ' + String(e && e.stack ? e.stack : e));
  }
  await browser.close();
  const ok = !errors.length && !failed.length && !problems.length;
  console.log(JSON.stringify({ ok: ok, errors: errors, failed_requests: failed, problems: problems, panels: panels, scenes: scenes }));
  process.exit(ok ? 0 : 1);
})();
