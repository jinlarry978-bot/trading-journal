/** 執行全部：node test/run.js；只跑一組：node test/run.js 後端｜手機｜電腦 */
const only = process.argv[2];
const assert = require('assert'), http = require('http'), fs = require('fs'), path = require('path');
const { chromium } = require('playwright'), { boot, ymd } = require('./gas');
const isDate = v => Object.prototype.toString.call(v) === '[object Date]';
let n = 0, bad = 0;
const test = async (name, fn) => { n++; try { await fn(); console.log('通過  ' + name); } catch (e) { bad++; console.log('失敗  ' + name + '\n      ' + (e.stack || e).split('\n').slice(0, 6).join('\n      ')); } };
const g = (r, c, v) => ({ r, c, v });

async function backend() {
  await test('白名單：未設定、非名單、無法識別的帳號都拒絕', () => {
    let a = boot({}); assert.throws(() => a.call('apiLoad'), /ALLOWED_EMAILS/);
    a = boot(); for (const e of ['x@example.com', '']) { a.b.email = e; for (const f of ['apiLoad', 'apiLoadModules', 'apiSave', 'apiAppend', 'apiDelete', 'apiSetup', 'apiCheck']) assert.throws(() => a.call(f, {}), /沒有使用權限/); }
  });
  await test('內部函式無法從前端呼叫', () => assert.throws(() => boot().call('open_')));
  await test('修改：型別正確、有異動紀錄', () => {
    const a = boot(), s = a.b.sheet('配件');
    a.call('apiSave', { sheet: '配件', edits: [g(2, 1, '2025-05-01'), g(2, 4, '1,234'), g(2, 3, '=1+1')], guard: [g(2, 1, '2025-03-18'), g(2, 4, '400'), g(2, 3, '犀牛皮')] });
    assert(isDate(s.at(2, 1)) && ymd(s.at(2, 1)) === '2025-05-01'); assert.strictEqual(s.at(2, 4), 1234); assert.strictEqual(s.at(2, 3), '=1+1'); assert(!s.f['2,3']);
    const log = a.b.sheet('_異動紀錄'); assert(log.hidden); assert.strictEqual(log.getLastRow(), 4); assert.strictEqual(log.at(4, 7), '=1+1');
  });
  await test('舊值不符或缺少舊值時拒絕，資料不變', () => {
    const a = boot(); assert.throws(() => a.call('apiSave', { sheet: '配件', edits: [g(2, 4, '1')], guard: [g(2, 4, '999')] }), /別處被修改/);
    assert.throws(() => a.call('apiSave', { sheet: '配件', edits: [g(2, 4, '1')], guard: [] }), /缺少舊值/); assert.strictEqual(a.b.sheet('配件').at(2, 4), 400);
  });
  await test('不開放的分頁與欄位、錯誤日期與數字都拒絕', () => {
    const a = boot(), S = (sheet, r, c, v, old) => () => a.call('apiSave', { sheet, edits: [g(r, c, v)], guard: [g(r, c, old)] });
    assert.throws(S('模組製造數據', 5, 3, 'x', '0100'), /不開放/); assert.throws(S('菜單', 24, 2, '1', '-40416'), /不開放/); assert.throws(S('constructor', 1, 1, 'x', ''), /不開放/);
    assert.throws(S('配件', 2, 1, '2025-02-30', '2025-03-18'), /日期不正確/); assert.throws(S('配件', 2, 4, 'abc', '400'), /請輸入數字/); assert.throws(S('配件', 1.5, 4, '1', ''), /位置不正確/);
  });
  await test('欄列被搬動時停止寫入', () => { const a = boot(); a.b.sheet('配件').g.unshift(['x']); assert.throws(() => a.call('apiSave', { sheet: '配件', edits: [g(3, 4, '1')], guard: [g(3, 4, '400')] }), /位置已變動/); });
  await test('寫入後讀回不符會報錯並還原', () => { const a = boot(), s = a.b.sheet('配件'); a.call('apiSetup'); const put = s.put; let k = 0; s.put = function (r, c, v) { put.call(this, r, c, k++ ? v : 'X'); }; assert.throws(() => a.call('apiSave', { sheet: '配件', edits: [g(2, 4, '5')], guard: [g(2, 4, '400')] }), /讀回不符/); assert.strictEqual(s.at(2, 4), 400); });
  await test('唯讀使用者無法儲存', () => { const a = boot(); a.b.readonly = true; a.call('apiLoad'); assert.throws(() => a.call('apiSave', { sheet: '配件', edits: [g(2, 4, '1')], guard: [g(2, 4, '400')] }), /沒有權限/); });
  await test('新增與刪除配件：沿用格式、整列比對', () => {
    const a = boot(), s = a.b.sheet('配件'), before = s.getLastRow(), v = ['2026-01-02', '新店', '新品', '99', '自行安裝', '', ''];
    const r = a.call('apiAppend', { sheet: '配件', values: v }); assert.strictEqual(r.row, before + 1); assert(isDate(s.at(r.row, 1))); assert.strictEqual(s.at(r.row, 4), 99); assert(a.b.copies > 0);
    assert.throws(() => a.call('apiAppend', { sheet: '配件', values: ['', '', 'x', '', '', '', ''] }), /必填/);
    assert.throws(() => a.call('apiDelete', { sheet: '配件', row: r.row, guard: [] }), /別處被修改/); assert.throws(() => a.call('apiDelete', { sheet: '輪胎', row: 3, guard: [] }), /不開放刪除/);
    a.call('apiDelete', { sheet: '配件', row: r.row, guard: v }); assert.strictEqual(s.getLastRow(), before);
  });
  await test('冷氣濾網價格沿用數字型別，文字價格保留文字', () => { const a = boot(), s = a.b.sheet('冷氣濾網'); let r = a.call('apiAppend', { sheet: '冷氣濾網', values: ['丁牌', '', '', '200', ''] }); assert.strictEqual(s.at(r.row, 4), 200); r = a.call('apiAppend', { sheet: '冷氣濾網', values: ['戊牌', '', '', '約 300', ''] }); assert.strictEqual(s.at(r.row, 4), '約 300'); });
  await test('貸款登錄後自動補合計公式', () => { const a = boot(), s = a.b.sheet('貸款細目'); a.call('apiSave', { sheet: '貸款細目', edits: [g(12, 7, '90'), g(12, 8, '910')], guard: [g(12, 7, ''), g(12, 8, '')] }); assert.strictEqual(s.f['12,9'], '=G12+H12'); assert.strictEqual(s.at(12, 9), 1000); });
  await test('初始化：執行兩次結果相同，之後合計隨明細更新', () => {
    const a = boot(), s = a.b.sheet('菜單'); assert.strictEqual(a.call('apiSetup').done.length, 5); assert.strictEqual(a.call('apiSetup').done.length, 0);
    assert.deepStrictEqual([9, 22, 23, 24].map(r => s.at(r, 2)), [-9000, -3000, -37416, -40416]);
    a.call('apiSave', { sheet: '菜單', edits: [g(20, 2, '250')], guard: [g(20, 2, '150')] }); assert.strictEqual(s.at(24, 2), -40516);
    assert(a.call('apiCheck').every(x => x.ok), JSON.stringify(a.call('apiCheck'))); assert.strictEqual(a.b.sheet('_異動紀錄').getLastRow(), 6);
  });
  await test('初始化：現值與明細不符時完全不動', () => { const a = boot(); a.b.sheet('菜單').put(24, 2, -1); assert.throws(() => a.call('apiSetup'), /未做任何變更/); assert(!a.b.sheet('_異動紀錄')); assert.deepStrictEqual(a.b.sheet('菜單').f, {}); });
}

async function browser() {
  const html = fs.readFileSync(path.join(__dirname, '../src/Index.html'), 'utf8');
  const shim = `<meta name="viewport" content="width=device-width, initial-scale=1"><script>window.google={script:{get run(){let ok,no;const p=new Proxy({},{get:(_,k)=>k==='withSuccessHandler'?f=>(ok=f,p):k==='withFailureHandler'?f=>(no=f,p):a=>{fetch('/rpc',{method:'POST',body:JSON.stringify([k,a])}).then(r=>r.json()).then(r=>r.e?no(new Error('Error: '+r.e)):ok(r.v))}});return p}}}</script>`;
  let app = boot();
  const srv = http.createServer((q, s) => {
    if (q.url !== '/rpc') return s.writeHead(200, { 'content-type': 'text/html' }).end(q.url === '/' ? html.replace('<head>', '<head>' + shim) : '');
    let b = ''; q.on('data', d => b += d).on('end', () => { const [f, a] = JSON.parse(b); let r; try { r = { v: app.call(f, a ?? undefined) }; } catch (e) { r = { e: e.message }; } s.end(JSON.stringify(r)); });
  }).listen(0);
  const url = 'http://localhost:' + srv.address().port, br = await chromium.launch(), shots = process.env.SHOTS;
  for (const [dev, width, height] of [['手機', 390, 844], ['電腦', 1440, 900]].filter(x => !only || x[0] === only)) {
    app = boot(); const ctx = await br.newContext({ viewport: { width, height }, deviceScaleFactor: 1, locale: 'zh-TW' }), p = await ctx.newPage(), errs = []; p.setDefaultTimeout(5000);
    p.on('pageerror', e => errs.push(e.message)); p.on('dialog', d => { errs.push('意外的對話框'); d.dismiss(); });
    const T = (name, fn) => test(`${dev}：${name}`, fn);
    const go = async k => { const b = p.locator(`nav [data-p=${k}]`); if (await b.isVisible()) await b.click(); else { await p.click('nav [data-p=more]'); await p.click(`#app [data-p=${k}]`); } };
    const fill = async o => { for (const [k, v] of Object.entries(o)) { const e = p.locator('#fields label', { hasText: k }).first().locator('input,select'); (await e.evaluate(x => x.tagName)) === 'SELECT' ? await e.selectOption(v) : await e.fill(v); await e.dispatchEvent('change'); } };
    const save = async () => { await p.click('#ok'); await p.waitForFunction(() => !document.getElementById('dlg').open); };
    const text = () => p.locator('#app').innerText();
    await p.goto(url); await p.waitForSelector('#total');
    await T('總覽數字與提醒正確', async () => { const t = await text(); assert(t.includes('NT$65,196'), t); for (const x of ['2027/01/18', '32,396 km', '車險紀錄已過期 287 天', '貸款有 11 期未登錄', '第12期繳完', '1 件配件未標示', '保養 24 天後到期', '尚未初始化']) assert(t.includes(x), x); });
    await T('九個頁面皆可開啟且無水平溢出', async () => { for (const k of ['home', 'care', 'loan', 'part', 'buy', 'safe', 'spec', 'mod', 'more']) { await go(k); if (k === 'mod') await p.waitForSelector('#fM'); const o = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth); assert(o <= 0, `${k} 溢出 ${o}px`); if (shots) await p.screenshot({ path: `${shots}/${width}-${k}.png`, fullPage: true }); } });
    await T('初始化', async () => { await go('more'); await p.click('[data-a=setup]'); await p.waitForSelector('text=已完成初始化，'); assert.strictEqual(app.b.sheet('菜單').f['24,2'], '=B22+B23'); });
    await T('系統檢查全部正常', async () => { await p.click('[data-a=check]'); await p.waitForSelector('#checks'); assert.strictEqual(await p.locator('#checks .red').count(), 0); });
    await T('配件：搜尋、篩選、小計、特殊字元不被當成 HTML', async () => {
      await go('part'); assert((await text()).includes('護片 <b>4入</b>')); await p.fill('#fQ', '護片'); assert.strictEqual(await p.innerText('#sum'), '1 件，NT$180'); await p.fill('#fQ', ''); await p.selectOption('#fShop', '丙店'); assert.strictEqual(await p.innerText('#sum'), '1 件，NT$13,000'); await p.selectOption('#fShop', ''); await p.selectOption('#fSt', 'n'); assert.strictEqual(await p.innerText('#sum'), '1 件，NT$180'); await p.selectOption('#fSt', '');
    });
    await T('配件：新增、修改、刪除', async () => {
      const s = app.b.sheet('配件'), n0 = s.getLastRow(); await p.click('[data-a=part].main'); await p.click('#ok'); assert((await p.innerText('#err')).includes('品項')); await fill({ 品項: '測試品', 購買地點: '丁店', 價格: 'abc' }); await p.click('#ok'); assert((await p.innerText('#err')).includes('數字')); await fill({ 價格: '777', 安裝方式: '自行安裝' }); if (shots) await p.screenshot({ path: `${shots}/${width}-form.png` }); await save();
      assert.strictEqual(s.getLastRow(), n0 + 1); assert.strictEqual(s.at(n0 + 1, 4), 777); await p.click('text=測試品'); await fill({ 價格: '888', 安裝狀態: '已安裝' }); await save(); assert.strictEqual(s.at(n0 + 1, 4), 888); assert.strictEqual(s.at(n0 + 1, 7), '已安裝');
      await p.click('text=測試品'); await p.click('#del'); assert.strictEqual(s.getLastRow(), n0 + 1); await p.click('#del'); await p.waitForFunction(() => !document.getElementById('dlg').open); assert.strictEqual(s.getLastRow(), n0);
    });
    await T('同時修改：後存者被擋下', async () => { await p.click('text=車頂膜'); app.b.sheet('配件').put(4, 4, 12000); await fill({ 價格: '1' }); await p.click('#ok'); await p.waitForSelector('#err:not([hidden])'); assert((await p.innerText('#err')).includes('別處被修改')); assert.strictEqual(app.b.sheet('配件').at(4, 4), 12000); await p.click('#cancel'); assert(await p.locator('#dlg').evaluate(d => d.open)); await p.click('#cancel'); assert(!await p.locator('#dlg').evaluate(d => d.open)); });
    await T('貸款：登錄一期，自動帶出本金並更新剩餘本金', async () => { await go('loan'); assert((await text()).includes('NT$31,485')); await p.click('[data-a=pay][data-r="12"]'); await fill({ 實際扣帳日期: '2025-09-19', 利息: '94' }); assert.strictEqual(await p.locator('#f4').inputValue(), '906'); await p.fill('#f4', '1'); await p.click('#ok'); assert((await p.innerText('#err')).includes('應等於')); await p.fill('#f4', '906'); await save(); const s = app.b.sheet('貸款細目'); assert(isDate(s.at(12, 6))); assert.strictEqual(s.at(12, 9), 1000); assert((await text()).includes('NT$30,579')); });
    await T('貸款：期別篩選', async () => { await p.selectOption('#fLoan', 'gap'); assert.strictEqual(await p.locator('[data-a=pay]').count(), 11); await p.selectOption('#fLoan', ''); });
    await T('保養：新增一次，含時程表新項目，下次保養跟著更新', async () => {
      await go('care'); await p.click('[data-a=visit].main'); const f = await p.innerText('#fields'); for (const x of ['煞車油', '燃油濾芯']) assert(f.includes(x), x); assert(!f.includes('放油塞墊片'));
      await fill({ 費用: '5000', 里程: '100', 機油: '5罐', 煞車油: '1罐' }); await p.click('#ok'); assert((await p.innerText('#err')).includes('里程不能低於')); await fill({ 里程: '31000' }); await save();
      const s = app.b.sheet('保養時程'); assert(isDate(s.at(17, 6))); assert.deepStrictEqual([s.at(18, 6), s.at(19, 6), s.at(20, 6), s.at(21, 6), s.at(28, 1), s.at(28, 6), s.at(29, 1)], [5000, 31000, '實際保養', '5罐', '煞車油', '1罐', '']); const t = await text(); assert(t.includes('41,000 km') && t.includes('2027/06/25') && t.includes('NT$15,000'), t.slice(0, 200));
    });
    await T('保養：修改既有紀錄', async () => { await p.click('[data-a=visit][data-c="3"]'); await fill({ 費用: '2500' }); await save(); assert.strictEqual(app.b.sheet('保養時程').at(18, 3), 2500); });
    await T('購車：修改明細後合計更新，車牌可遮罩與顯示', async () => { await go('buy'); assert(!(await text()).includes('AAA-0001')); await p.click('[data-k=車牌號碼]'); assert((await text()).includes('AAA-0001')); await p.click('[data-a=cell][data-r="20"]'); await p.fill('#f0', '250'); await save(); assert((await text()).includes('NT$40,516')); await p.click('[data-a=cell][data-r="2"][data-c="7"]'); await p.fill('#f0', 'BP50'); await save(); assert.strictEqual(app.b.sheet('菜單').at(2, 7), 'BP50'); });
    await T('保險：日期檢查與更新', async () => { await go('safe'); await p.click('[data-a=policy]'); await fill({ 起日: '2027-03-13', 迄日: '2026-03-13' }); await p.click('#ok'); assert((await p.innerText('#err')).includes('晚於')); await fill({ 起日: '2026-03-13', 迄日: '2027-03-13' }); await save(); assert((await text()).includes('還有 78 天到期')); });
    await T('規格：搜尋、修改、輪胎排序與新增', async () => { await go('spec'); await p.fill('#fQ', '容量'); await p.click('[data-a=spec]'); await p.fill('#f0', '4.8 L'); await save(); assert.strictEqual(app.b.sheet('原廠規格').at(2, 8), '4.8 L'); await p.click('[data-t=輪胎]'); await p.selectOption('#fSort', '6'); assert((await p.locator('[data-a=item].row').first().innerText()).includes('T-C')); await p.click('[data-a=item].main'); await fill({ 品牌: '丁', 型號: 'T-D', 噪音分貝: '60 dB' }); await save(); assert((await p.locator('[data-a=item].row').first().innerText()).includes('T-D')); await p.click('[data-t=冷氣濾網]'); await p.click('[data-a=item][data-r="2"]'); await fill({ 價格: '180' }); await save(); assert.strictEqual(app.b.sheet('冷氣濾網').at(2, 4), 180); });
    await T('模組：預設只列有說明，搜尋位址', async () => { await go('mod'); await p.waitForSelector('#fM'); assert((await p.innerText('#sum')).startsWith('6 筆')); await p.fill('#fM', '726-01-123'); assert((await p.innerText('#sum')).startsWith('1 筆')); });
    await T('無權限時不顯示資料', async () => { app.b.email = 'x@example.com'; await p.reload(); await p.waitForSelector('text=無法讀取資料'); assert(await p.locator('nav').isHidden()); app.b.email = 'me@example.com'; await p.click('[data-a=reload]'); await p.waitForSelector('#total'); });
    await T('深色模式', async () => { await p.emulateMedia({ colorScheme: 'dark' }); const c = await p.evaluate(() => getComputedStyle(document.body).backgroundColor); assert.strictEqual(c, 'rgb(13, 26, 34)'); if (shots) await p.screenshot({ path: `${shots}/${width}-dark.png`, fullPage: true }); });
    await T('全程沒有程式錯誤', () => assert.deepStrictEqual(errs, []));
    await ctx.close();
  }
  await br.close(); srv.close();
}
(async () => { if (!only || only === '後端') await backend(); if (only !== '後端') await browser(); console.log(`\n共 ${n} 項，失敗 ${bad} 項`); process.exit(bad ? 1 : 0); })();
