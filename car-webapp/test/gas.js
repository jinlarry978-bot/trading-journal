/** 模擬 Apps Script 服務，讓 Code.js 可在 Node 執行。資料全為虛構。 */
const fs = require('fs'), path = require('path'), vm = require('vm');
const D = (s) => new Date(s + 'T00:00:00+08:00');
const TZ = 8 * 36e5;
const ymd = d => new Date(+d + TZ).toISOString().slice(0, 10);
const col = s => [...s].reduce((a, c) => a * 26 + c.charCodeAt(0) - 64, 0);

class Sheet {
  constructor(book, name, rows, id) { this.book = book; this.name = name; this.id = id; this.hidden = false; this.f = {}; this.max = 1000; this.g = rows.map(r => r.map(v => v ?? '')); }
  at(r, c) {
    const f = this.f[r + ',' + c]; if (!f) return this.g[r - 1]?.[c - 1] ?? '';
    const n = (a) => { const m = /([A-Z]+)(\d+)/.exec(a); return Number(this.at(+m[2], col(m[1]))) || 0; };
    const e = f.slice(1).replace(/SUM\(([^)]*)\)/g, (_, a) => '(' + a.split(',').reduce((t, x) => {
      const m = /([A-Z]+)(\d+):[A-Z]+(\d+)/.exec(x); for (let i = +m[2]; i <= +m[3]; i++) t += n(m[1] + i); return t; }, 0) + ')').replace(/[A-Z]+\d+/g, a => '(' + n(a) + ')');
    return vm.runInNewContext(e);
  }
  put(r, c, v) {
    if (this.book.readonly) throw new Error('您沒有權限編輯這個試算表');
    while (this.g.length < r) this.g.push([]);
    const row = this.g[r - 1]; while (row.length < c) row.push('');
    delete this.f[r + ',' + c];
    // 比照試算表的輸入解析：單引號為純文字、等號為公式、像數字或日期的文字會被轉型
    if (typeof v === 'string') {
      if (v[0] === "'") v = v.slice(1);
      else if (v[0] === '=') { this.f[r + ',' + c] = v; return; }
      else if (v.trim() !== '' && isFinite(Number(v.replace(/,/g, '')))) v = Number(v.replace(/,/g, ''));
      else if (/^\d{4}[-/]\d{1,2}[-/]\d{1,2}$/.test(v)) v = D(v.replace(/\//g, '-'));
    }
    if (this.book.corrupt) v = 'X';
    row[c - 1] = v;
  }
  getLastRow() { let n = this.g.length; while (n && this.g[n - 1].every((v, i) => this.at(n, i + 1) === '')) n--; return n; }
  getMaxRows() { return this.max; } insertRowAfter() { this.max++; }
  getSheetId() { return this.id; } setFrozenRows() {} hideSheet() { this.hidden = true; }
  getDataRange() { return this.getRange(1, 1, Math.max(1, this.getLastRow()), Math.max(1, ...this.g.map(r => r.length))); }
  deleteRow(r) { if (this.book.readonly) throw new Error('您沒有權限編輯這個試算表'); this.g.splice(r - 1, 1); }
  appendRow(v) { const r = this.getLastRow() + 1; v.forEach((x, i) => this.put(r, i + 1, x)); }
  getRange(r, c, h = 1, w = 1) {
    if (typeof r === 'string') { const m = /([A-Z]+)(\d+)/.exec(r); c = col(m[1]); r = +m[2]; }
    const s = this, map = fn => Array.from({ length: h }, (_, i) => Array.from({ length: w }, (_, j) => fn(s.at(r + i, c + j))));
    return {
      getValue: () => s.at(r, c), getValues: () => map(v => v), getFormula: () => s.f[r + ',' + c] || '',
      getDisplayValues: () => map(v => v instanceof Date ? ymd(v).replace(/-/g, '/') : String(v)),
      setValue: v => s.put(r, c, v), setFormula: v => s.put(r, c, v), clearContent: () => s.put(r, c, ''),
      setValues: vs => vs.forEach((x, i) => x.forEach((v, j) => s.put(r + i, c + j, v))),
      copyTo: (dst, o) => { if (!o || !o.formatOnly) throw new Error('只允許複製格式'); s.book.copies = (s.book.copies || 0) + 1; }
    };
  }
}

function fixture() {
  const loan = [['範例銀行汽車貸款'], ['轉帳資料'], ['銀行代號', 999], ['繳款帳號', 11112222333], ['總期數', '36期'], ['期數', '應繳金額', '繳款期限', '提早繳款時間', '提早預繳金額', '實際扣帳時間', '利息', '本金', '合計']];
  for (let i = 1; i <= 36; i++) {
    const m = 3 + i - 1, due = D(new Date(Date.UTC(2025, m, 19)).toISOString().slice(0, 10)), r = [i, 1000, due, '', '', '', '', '', '', ''];
    if (i <= 5) { r[3] = D('2025-03-27'); r[4] = 1000; r[5] = due; r[6] = 100 - i; r[7] = 900 + i; r[8] = 1000; } else if (i <= 10) { r[3] = D('2025-07-01'); r[4] = 1000; }
    if (i === 12) r[9] = '第12期繳完，可提前清償'; loan.push(r);
  }
  const Y = '更換', all = n => Array(24).fill('').map((_, i) => (i + 1) % n === 0 ? Y : '');
  const care = [['月數', 1, '6    (半年)', ...Array.from({ length: 22 }, (_, i) => (i + 2) * 6)], ['里程', '1 千', ...Array.from({ length: 23 }, (_, i) => i + 1 + ' 萬')],
    ...['機油', '機油芯', '放油塞墊片'].map(n => [n, ...Array(24).fill(Y)]), ['變速箱油       + 濾芯', '', ...all(2).slice(0, 23)], ['煞車油', '', ...all(4).slice(0, 23)], ['火星塞', '', ...all(5).slice(0, 23)],
    ['機油幫浦      皮帶', '', ...all(8).slice(0, 23)], ['正時皮帶'], ['綜合皮帶'], ['水幫浦'], ['冷卻液', '', '', '', Y], ['空氣濾芯', '', '', ...Array(22).fill(Y)], ['冷氣濾芯', '', ...Array(23).fill(Y)], ['燃油濾芯', '', ...all(4).slice(0, 23)],
    ['實際保養         日期', D('2025-04-08'), D('2025-08-11'), D('2026-01-21'), D('2026-07-18')], ['保養價格', 1000, 2000, 3000, 4000], ['保養             公里數', 982, 9562, 19581, 22396], ['實際保養', ...Array(4).fill('實際保養')],
    ['機油', ...Array(4).fill('5罐')], ['機油芯', ...Array(4).fill('1個')], ['卸油螺絲', ...Array(4).fill('1個')], ['冷氣濾芯', '', '1個', '自換', '自換'], ['空氣濾芯', ' ', '自換               (高流量)', '自換', '自換'], ['變速箱油       + 濾芯', '', '', '5罐'], ['冷卻液', '', '', '', '5罐']];
  const buy = [['訂車日期', D('2025-03-14'), '', '', '', '隔熱紙型號'], ['訂車地點', '範例汽車', '', '', '', '前檔', 'BP40'], ['購買車款', '範例車款 1.5T', '', '', '', '前座', 'BP30'], ['顏色', '荒島藍', '', '', '', '後座+三角窗', 'BP5'], ['車輛定價', -10000, '', '', '', '後檔', 'BP30'], ['原廠紅包折扣金', 1000], ['業務舊換新折扣', 500], ['隔熱紙升級', -500], ['合計車輛款項', -9000],
    ['舊車折價(範例)', 3000, '', '', '', '型號', '可見光透光率(%)', '外反光率(%)', '內反光率(%)', '紫外線總隔熱率(%)', '紅外線阻隔率(%)', '太陽能總隔熱率(%)'], ['訂金', 1000, '支出(已付)', '', '', 'BP75', 76, 8, 8, '>99%', 94, 51], ['車款餘款', 0, '支出(已付)'], ['車款貸款', 36000, '支出'], ['貸款預付利息', 20], ['剩下利息', 60], ['貸款設定費', 35], ['其他'], ['保險(丙式)', 140], ['保險(強制險)', 11], ['稅金', 150], [], ['合計(舊車)', -3000], ['合計(其他)', -37416], ['總計', -40416], [],
    ['業務贈送', '延長保固'], ['', '避光墊'], ['', '腳踏墊'], ['', '托盤'], ['', '牌框'], ['', '皮套'], [], ['車牌號碼', 'AAA-0001']];
  const part = [['購買時間', '購買地點', '品項', '價格', '備註'], [D('2025-03-18'), '甲店', '犀牛皮', 400, '自行安裝', '已到貨', '已安裝'], [D('2025-03-21'), '乙店', '護片 <b>4入</b>', 180, '自行安裝', '已到貨'], [D('2025-04-28'), '丙店', '車頂膜', 13000, '廠商安裝', '', '已安裝']];
  for (let i = 0; i < 12; i++) part.push([D('2025-04-15'), '甲店', '配件' + i, 100, '自行安裝', '已到貨', '已安裝']);
  const mod = [['', '', '', '', '', '', 'VIN', 'TESTVIN0000000001'], [], ['Module', 'Address', '', 'Instructions'], []];
  for (let i = 0; i < 300; i++) mod.push([i % 50 ? '' : 'BCM', '726-01-' + String(i).padStart(3, '0'), '0100', '0000', '00FF', '', i % 50 ? '' : 'xxxx-xx2x', i % 50 ? '' : '測試說明 ' + i]);
  const data = { '菜單': buy, '貸款細目': loan, '保養時程': care,
    '原廠規格': [['輪胎規格', '正常負載', '', '全負載', '', '', '引擎機油容量和規格'], ['', '前輪', '後輪', '前輪', '後輪', '', '容量：', '4.73 L'], ['225/60 R18', '34 Psi', '34 Psi', '34 Psi', '34 Psi', '', '原廠認證標準：', 'WSS-A', 'WSS-B'], ['燈泡 請依據下表'], ['類型', '规格', '功率(瓦特)'], ['後霧燈', 'P21W', '21W']],
    '冷氣濾網': [['品牌／型號', '類型', '功能特色', '價格範圍'], ['甲牌', '活性碳', '紙質', 168, '基本防塵'], ['乙牌', 'HEPA', '抗菌', '約 NT$500', '過敏']].map((r, i) => i ? r : r).concat([['丙牌', 'PM2.5', '靜電', 350, '空污']]),
    '輪胎': [['', '225/60/R18'], ['品牌', '型號', '滾動阻力等級', '濕地抓地力等級', '滾動噪音等級'], ['甲', 'T-A', 'C', 'A', 'A', '69 dB'], ['乙', 'T-B', 'A', 'B', 'B', '72 dB'], ['丙', 'T-C', 'B', 'A', 'A', '67 dB']],
    '車險': [['保險期間', D('2025-03-13'), '~', D('2026-03-13')], ['保險公司', '範例產物'], ['保險項目', '丙式車體險', '免折舊', '100萬']],
    '配件': part, '備註': [], '保養廠': [], '解隱藏': [], '模組製造數據': mod };
  const b = { readonly: false, corrupt: false, email: 'me@example.com', now: '2026-12-25' };
  b.list = Object.keys(data).map((n, i) => new Sheet(b, n, data[n], i));
  b.sheet = n => b.list.find(s => s.name === n);
  return b;
}

function boot(props = { ALLOWED_EMAILS: 'Me@example.com, other@example.com', SPREADSHEET_ID: 'fake' }) {
  const b = fixture(); let busy = false;
  const ss = { getSheetByName: n => b.sheet(n) || null, getSpreadsheetTimeZone: () => 'Asia/Hong_Kong', getUrl: () => 'https://docs.google.com/spreadsheets/d/fake/edit', getSheets: () => b.list,
    insertSheet: n => { if (b.readonly) throw new Error('您沒有權限編輯這個試算表'); const s = new Sheet(b, n, [], 99); b.list.push(s); return s; } };
  class Now extends Date { constructor(...a) { a.length ? super(...a) : super(b.now + 'T04:00:00Z'); } }
  const ctx = { Date: Now, JSON, SpreadsheetApp: { openById: () => ss, getActiveSpreadsheet: () => ss, flush() {} },
    PropertiesService: { getScriptProperties: () => ({ getProperty: k => props[k] || null }) }, Session: { getActiveUser: () => ({ getEmail: () => b.email }) },
    LockService: { getScriptLock: () => ({ tryLock: () => !busy && (busy = true), releaseLock: () => { busy = false; } }) },
    Utilities: { formatDate: d => ymd(d), parseDate: s => D(s) } };
  vm.createContext(ctx); vm.runInContext(fs.readFileSync(path.join(__dirname, '../src/Code.js'), 'utf8'), ctx);
  // google.script.run 只能傳純資料，而且底線結尾的函式無法呼叫
  const call = (fn, arg) => { if (/_$/.test(fn) || typeof ctx[fn] !== 'function') throw new Error('無法呼叫 ' + fn); return JSON.parse(JSON.stringify(ctx[fn](arg === undefined ? undefined : JSON.parse(JSON.stringify(arg))))); };
  return { b, call, props };
}
module.exports = { boot, ymd };
