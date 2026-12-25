/**
 * 車輛管理網頁：後端
 * 試算表是唯一資料來源。前端只透過 api 開頭的函式讀寫。
 * 設定值來源：指令碼屬性 > 部署時產生的 Config.js > 綁定的試算表。
 */

var LOG_SHEET = '_異動紀錄';

/** 可編輯範圍：[起列, 起欄, 迄列, 迄欄, 型別]，列與欄都從 1 起算。auto＝沿用原儲存格型別 */
var EDITABLE = {
  '菜單': [
    [1, 2, 1, 2, 'date'], [2, 2, 4, 2, 'text'], [5, 2, 8, 2, 'number'],
    [10, 2, 16, 2, 'number'], [18, 2, 20, 2, 'number'], [11, 3, 20, 3, 'text'],
    [26, 2, 31, 2, 'text'], [33, 2, 33, 2, 'text'], [2, 7, 5, 7, 'text']
  ],
  '貸款細目': [
    [7, 4, 42, 4, 'date'], [7, 5, 42, 5, 'number'], [7, 6, 42, 6, 'date'],
    [7, 7, 42, 8, 'number'], [7, 10, 42, 10, 'text']
  ],
  '保養時程': [
    [17, 2, 17, 25, 'date'], [18, 2, 19, 25, 'number'], [20, 2, 40, 25, 'text'], [28, 1, 40, 1, 'text']
  ],
  '車險': [[1, 2, 1, 2, 'date'], [1, 4, 1, 4, 'date'], [2, 2, 2, 2, 'text'], [3, 2, 3, 5, 'auto']],
  '配件': [[2, 1, 998, 1, 'date'], [2, 2, 998, 3, 'text'], [2, 4, 998, 4, 'number'], [2, 5, 998, 7, 'text']],
  '原廠規格': [[1, 2, 60, 5, 'auto'], [1, 8, 60, 9, 'auto']],
  '冷氣濾網': [[2, 1, 998, 5, 'auto']],
  '輪胎': [[3, 1, 998, 6, 'auto']]
};

/** 可新增整列的分頁：欄數、首筆資料列、必填欄、是否可刪除 */
var TABLES = {
  '配件': { cols: 7, first: 2, required: [1, 3], deletable: true },
  '冷氣濾網': { cols: 5, first: 2, required: [1], deletable: false },
  '輪胎': { cols: 6, first: 3, required: [1, 2], deletable: false }
};

/** 結構檢查點：分頁欄列若被搬動，拒絕寫入，避免寫錯格 */
var ANCHORS = {
  '菜單': [[5, 1, '車輛定價'], [10, 1, '舊車折價'], [18, 1, '保險'], [24, 1, '總計'], [33, 1, '車牌號碼']],
  '貸款細目': [[6, 1, '期數'], [6, 4, '提早繳款時間'], [6, 7, '利息'], [6, 8, '本金']],
  '保養時程': [[1, 1, '月數'], [3, 1, '機油'], [17, 1, '實際保養'], [18, 1, '保養價格'], [21, 1, '機油']],
  '車險': [[1, 1, '保險期間'], [2, 1, '保險公司'], [3, 1, '保險項目']],
  '配件': [[1, 1, '購買時間'], [1, 3, '品項'], [1, 4, '價格']],
  '原廠規格': [[1, 1, '輪胎規格'], [1, 7, '引擎機油']],
  '冷氣濾網': [[1, 1, '品牌'], [1, 4, '價格']],
  '輪胎': [[2, 1, '品牌'], [2, 2, '型號']]
};

/** 「菜單」四個合計的公式 */
var TOTALS = [
  ['B9', '=SUM(B5:B8)'], ['B22', '=-B10'],
  ['B23', '=-SUM(B11:B16,B18:B20)'], ['B24', '=B22+B23']
];

var LINK_ONLY = ['備註', '保養廠', '解隱藏'];

/* ---------- 進入點 ---------- */

function doGet() {
  return HtmlService.createHtmlOutputFromFile('Index')
    .setTitle('車輛管理')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}

/* ---------- 對前端公開的函式 ---------- */

/** 載入全部資料（模組數據筆數多，另外載入） */
function apiLoad() {
  var ss = open_();
  var out = { today: Utilities.formatDate(new Date(), 'Asia/Taipei', 'yyyy-MM-dd'), sheets: {}, links: {}, missing: [] };
  Object.keys(EDITABLE).forEach(function (name) {
    var sh = ss.getSheetByName(name);
    if (sh) out.sheets[name] = grid_(ss, sh); else out.missing.push(name);
  });
  LINK_ONLY.concat(Object.keys(EDITABLE)).forEach(function (name) {
    var sh = ss.getSheetByName(name);
    if (sh) out.links[name] = ss.getUrl().split('#')[0] + '#gid=' + sh.getSheetId();
  });
  out.ready = isReady_(ss);
  return out;
}

/** 載入模組製造數據（唯讀） */
function apiLoadModules() {
  var sh = open_().getSheetByName('模組製造數據');
  if (!sh) throw new Error('找不到分頁「模組製造數據」');
  return trim_(sh.getDataRange().getDisplayValues());
}

/**
 * 修改儲存格。
 * req = { sheet, edits:[{r,c,v}], guard:[{r,c,v}] }，guard 是前端載入時看到的舊值
 */
function apiSave(req) {
  return locked_(function (ss) {
    var name = req && req.sheet;
    var sh = target_(ss, name);
    var edits = req.edits || [], guard = req.guard || [];
    if (!edits.length) throw new Error('沒有要儲存的變更');
    if (edits.length > 80 || guard.length > 200) throw new Error('一次修改的儲存格過多');

    var guarded = {};
    guard.forEach(function (g) {
      cellRef_(g);
      guarded[g.r + ',' + g.c] = true;
      if (norm_(ss, sh.getRange(g.r, g.c).getValue()) !== clean_(g.v)) conflict_();
    });

    // 先全部驗證，通過後才寫入
    var jobs = edits.map(function (e) {
      cellRef_(e);
      if (!guarded[e.r + ',' + e.c]) throw new Error('缺少舊值，無法確認資料是否被修改');
      var type = typeOf_(name, e.r, e.c);
      if (!type) throw new Error('這個欄位不開放編輯：' + name + ' ' + a1_(e.r, e.c));
      var cell = sh.getRange(e.r, e.c);
      if (cell.getFormula()) throw new Error('公式欄位不可直接修改：' + a1_(e.r, e.c));
      if (type === 'auto') type = typeof cell.getValue() === 'number' && isNum_(e.v) ? 'number' : 'text';
      return { cell: cell, r: e.r, c: e.c, old: cell.getValue(), val: parse_(ss, e.v, type) };
    });

    var log = logSheet_(ss);
    // 新增一次保養時，沿用前一欄的格式
    if (name === '保養時程') {
      jobs.forEach(function (j) {
        if (j.r === 17 && j.c > 2 && j.old === '' && j.val.norm !== '') {
          sh.getRange(17, j.c - 1, 24, 1).copyTo(sh.getRange(17, j.c, 24, 1), { formatOnly: true });
        }
      });
    }
    write_(ss, jobs);
    jobs.forEach(function (j) {
      record_(log, '修改', name, a1_(j.r, j.c), norm_(ss, j.old), j.val.norm);
    });
    if (name === '貸款細目') fillLoanSum_(sh, jobs);
    SpreadsheetApp.flush();
    return { sheet: name, grid: grid_(ss, sh) };
  });
}

/** 新增一列。req = { sheet, values:[...] } */
function apiAppend(req) {
  return locked_(function (ss) {
    var name = req && req.sheet, t = TABLES[name];
    if (!t) throw new Error('這個分頁不開放新增');
    var sh = target_(ss, name), values = req.values || [];
    if (values.length !== t.cols) throw new Error('欄位數量不符');
    t.required.forEach(function (c) {
      if (clean_(values[c - 1]).trim() === '') throw new Error('必填欄位未填寫');
    });
    var last = lastRow_(sh, t), row = last + 1;
    var jobs = values.map(function (v, i) {
      var type = typeOf_(name, Math.max(row, t.first), i + 1);
      if (!type) throw new Error('超出可新增的範圍');
      if (type === 'auto') {
        type = last >= t.first && typeof sh.getRange(last, i + 1).getValue() === 'number' && isNum_(v) ? 'number' : 'text';
      }
      return { r: row, c: i + 1, old: '', val: parse_(ss, v, type) };
    });
    var log = logSheet_(ss);
    if (row > sh.getMaxRows()) sh.insertRowAfter(sh.getMaxRows());
    if (last >= t.first) sh.getRange(last, 1, 1, t.cols).copyTo(sh.getRange(row, 1, 1, t.cols), { formatOnly: true });
    jobs.forEach(function (j) { j.cell = sh.getRange(j.r, j.c); });
    write_(ss, jobs);
    record_(log, '新增', name, '第 ' + row + ' 列', '', JSON.stringify(jobs.map(function (j) { return j.val.norm; })));
    SpreadsheetApp.flush();
    return { sheet: name, grid: grid_(ss, sh), row: row };
  });
}

/** 刪除一列。req = { sheet, row, guard:[整列舊值] } */
function apiDelete(req) {
  return locked_(function (ss) {
    var name = req && req.sheet, t = TABLES[name];
    if (!t || !t.deletable) throw new Error('這個分頁不開放刪除');
    var sh = target_(ss, name), row = Number(req.row);
    if (!(row >= t.first && row <= lastRow_(sh, t)) || row % 1) throw new Error('列號不正確');
    var now = sh.getRange(row, 1, 1, t.cols).getValues()[0].map(function (v) { return norm_(ss, v); });
    var seen = (req.guard || []).map(clean_);
    if (JSON.stringify(now) !== JSON.stringify(seen)) conflict_();
    var log = logSheet_(ss);
    sh.deleteRow(row);
    record_(log, '刪除', name, '第 ' + row + ' 列', JSON.stringify(now), '');
    SpreadsheetApp.flush();
    return { sheet: name, grid: grid_(ss, sh) };
  });
}

/** 初始化：建立異動紀錄、把合計改為公式。重複執行不會重複異動 */
function apiSetup() {
  return locked_(function (ss) {
    var sh = target_(ss, '菜單'), done = [];
    var hadLog = !!ss.getSheetByName(LOG_SHEET);
    var todo = TOTALS.filter(function (t) { return !sh.getRange(t[0]).getFormula(); });
    // 先用明細試算，與現值不符就停止，不動任何儲存格
    var n = function (r) { return Number(sh.getRange(r, 2).getValue()) || 0; };
    var sum = function (a, b) { var s = 0; for (var r = a; r <= b; r++) s += n(r); return s; };
    var b9 = sum(5, 8), b22 = -n(10), b23 = -(sum(11, 16) + sum(18, 20));
    var expect = { B9: b9, B22: b22, B23: b23, B24: b22 + b23 };
    todo.forEach(function (t) {
      var now = sh.getRange(t[0]).getValue();
      if (Math.abs(Number(now) - expect[t[0]]) > 0.001) {
        throw new Error('合計 ' + t[0] + ' 現值 ' + now + ' 與明細加總 ' + expect[t[0]] + ' 不同，未做任何變更');
      }
    });
    var log = logSheet_(ss);
    if (!hadLog) done.push('建立隱藏分頁「' + LOG_SHEET + '」');
    todo.forEach(function (t) {
      var cell = sh.getRange(t[0]), old = cell.getValue();
      cell.setFormula(t[1]);
      record_(log, '初始化', '菜單', t[0], old, t[1]);
      done.push('菜單 ' + t[0] + ' 改為公式');
    });
    SpreadsheetApp.flush();
    return { done: done, grid: grid_(ss, sh) };
  });
}

/** 系統檢查：逐項確認結構與寫入能力，測試資料只寫在異動紀錄分頁並立即刪除 */
function apiCheck() {
  return locked_(function (ss) {
    var out = [];
    var step = function (label, fn) {
      try { var m = fn(); out.push({ label: label, ok: true, note: m || '' }); }
      catch (e) { out.push({ label: label, ok: false, note: e.message }); }
    };
    Object.keys(EDITABLE).forEach(function (name) {
      step('分頁「' + name + '」結構', function () { target_(ss, name); });
    });
    step('初始化', function () { if (!isReady_(ss)) throw new Error('尚未執行初始化'); });
    step('購車合計等於明細加總', function () {
      var v = target_(ss, '菜單').getRange(1, 2, 24, 1).getValues().map(function (r) { return Number(r[0]) || 0; });
      var s = 0; [10, 11, 12, 13, 14, 15, 16, 18, 19, 20].forEach(function (r) { s += v[r - 1]; });
      if (Math.abs(v[23] + s) > 0.001) throw new Error('合計 ' + v[23] + '，明細 ' + (-s));
    });
    step('寫入、讀回、刪除', function () {
      var log = logSheet_(ss), row = log.getLastRow() + 1;
      var types = [['2026-01-31', 'date'], ['1234.5', 'number'], ['=1+1', 'text'], ['007', 'text']];
      try {
        write_(ss, types.map(function (t, i) {
          return { cell: log.getRange(row, i + 1), r: row, c: i + 1, old: '', val: parse_(ss, t[0], t[1]) };
        }));
      } finally {
        if (log.getLastRow() >= row) log.deleteRow(row);
      }
      return '日期、數字、文字皆正確';
    });
    return out;
  });
}

/* ---------- 內部函式（底線結尾，前端無法呼叫） ---------- */

function config_(key) {
  var v = PropertiesService.getScriptProperties().getProperty(key);
  if (v) return v;
  return typeof DEPLOY_CONFIG !== 'undefined' && DEPLOY_CONFIG[key] ? DEPLOY_CONFIG[key] : '';
}

/** 檢查白名單後開啟試算表 */
function open_() {
  var me = (Session.getActiveUser().getEmail() || '').toLowerCase();
  var allow = config_('ALLOWED_EMAILS').toLowerCase().split(/[\s,;]+/).filter(String);
  if (!allow.length) throw new Error('尚未設定可使用的帳號（ALLOWED_EMAILS）');
  if (!me || allow.indexOf(me) < 0) throw new Error('這個 Google 帳號沒有使用權限');
  var id = config_('SPREADSHEET_ID');
  var ss = id ? SpreadsheetApp.openById(id) : SpreadsheetApp.getActiveSpreadsheet();
  if (!ss) throw new Error('尚未設定試算表（SPREADSHEET_ID）');
  return ss;
}

function locked_(fn) {
  var ss = open_();
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(15000)) throw new Error('系統忙碌中，請稍後再試');
  try { return fn(ss); } finally { lock.releaseLock(); }
}

/** 取得分頁並確認欄列結構沒有被搬動 */
function target_(ss, name) {
  if (!Object.prototype.hasOwnProperty.call(EDITABLE, name)) throw new Error('不開放編輯的分頁');
  var sh = ss.getSheetByName(name);
  if (!sh) throw new Error('找不到分頁「' + name + '」');
  ANCHORS[name].forEach(function (a) {
    if (String(sh.getRange(a[0], a[1]).getValue()).trim().indexOf(a[2]) !== 0) {
      throw new Error('「' + name + '」的欄列位置已變動（' + a1_(a[0], a[1]) + ' 應為「' + a[2] + '」），已停止寫入');
    }
  });
  return sh;
}

function typeOf_(name, r, c) {
  var hit = EDITABLE[name].filter(function (z) { return r >= z[0] && c >= z[1] && r <= z[2] && c <= z[3]; })[0];
  return hit ? hit[4] : null;
}

function cellRef_(e) {
  if (!e || !(e.r >= 1 && e.c >= 1) || e.r % 1 || e.c % 1) throw new Error('儲存格位置不正確');
}

function conflict_() { throw new Error('資料已在別處被修改，請重新整理後再試一次'); }
function clean_(v) { return v === null || v === undefined ? '' : String(v); }
function isNum_(v) { var s = clean_(v).replace(/,/g, '').trim(); return s !== '' && isFinite(Number(s)); }

/** 儲存格值轉為可比對的字串：日期 yyyy-MM-dd，其餘原樣 */
function norm_(ss, v) {
  return v instanceof Date || Object.prototype.toString.call(v) === '[object Date]'
    ? Utilities.formatDate(v, ss.getSpreadsheetTimeZone(), 'yyyy-MM-dd') : clean_(v);
}

/** 驗證並轉換輸入值，raw 為寫入值、norm 為預期讀回的字串 */
function parse_(ss, v, type) {
  var s = clean_(v).trim();
  if (s === '') return { raw: '', norm: '' };
  if (type === 'date') {
    var m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
    var d = m && new Date(Date.UTC(+m[1], +m[2] - 1, +m[3]));
    if (!m || d.toISOString().slice(0, 10) !== s || +m[1] < 2000 || +m[1] > 2100) throw new Error('日期不正確：' + s);
    return { raw: Utilities.parseDate(s, ss.getSpreadsheetTimeZone(), 'yyyy-MM-dd'), norm: s };
  }
  if (type === 'number') {
    if (!isNum_(s)) throw new Error('請輸入數字：' + s);
    var n = Number(s.replace(/,/g, ''));
    return { raw: n, norm: String(n) };
  }
  if (s.length > 500) throw new Error('文字過長（上限 500 字）');
  return { raw: safeText_(s), norm: s };
}

/** 會被試算表誤判為公式、數字或日期的文字，前面加上單引號，以純文字存入 */
function safeText_(s) {
  return /^[=+\-@']/.test(s) || /^[\d\s.,:\/%\-]+$/.test(s) || /^(true|false)$/i.test(s) ? "'" + s : s;
}

/** 寫入後讀回比對，任何一格不符就全部還原 */
function write_(ss, jobs) {
  try {
    jobs.forEach(function (j) {
      if (j.val.raw === '') j.cell.clearContent(); else j.cell.setValue(j.val.raw);
    });
    SpreadsheetApp.flush();
    jobs.forEach(function (j) {
      var got = norm_(ss, j.cell.getValue());
      if (got !== j.val.norm) throw new Error(a1_(j.r, j.c) + ' 寫入後讀回不符（' + got + '），已還原');
    });
  } catch (e) {
    jobs.forEach(function (j) {
      try {
        if (j.old === '') j.cell.clearContent();
        else j.cell.setValue(typeof j.old === 'string' ? safeText_(j.old) : j.old);
      } catch (ignore) { /* 沒有編輯權限時，本來就沒有寫入 */ }
    });
    throw e;
  }
}

/** 登錄利息與本金後，比照既有列補上合計公式 */
function fillLoanSum_(sh, jobs) {
  var rows = {};
  jobs.forEach(function (j) { if (j.c === 7 || j.c === 8) rows[j.r] = true; });
  Object.keys(rows).forEach(function (r) {
    var sum = sh.getRange(+r, 9);
    if (sum.getValue() === '' && !sum.getFormula() &&
        sh.getRange(+r, 7).getValue() !== '' && sh.getRange(+r, 8).getValue() !== '') {
      sum.setFormula('=G' + r + '+H' + r);
    }
  });
}

function lastRow_(sh, t) {
  var v = sh.getRange(1, 1, sh.getLastRow(), t.cols).getValues();
  for (var i = v.length; i >= t.first; i--) {
    if (v[i - 1].some(function (x) { return x !== ''; })) return i;
  }
  return t.first - 1;
}

function isReady_(ss) {
  var sh = ss.getSheetByName('菜單');
  return !!ss.getSheetByName(LOG_SHEET) && !!sh &&
    TOTALS.every(function (t) { return !!sh.getRange(t[0]).getFormula(); });
}

function logSheet_(ss) {
  var sh = ss.getSheetByName(LOG_SHEET);
  if (sh) return sh;
  sh = ss.insertSheet(LOG_SHEET, ss.getSheets().length);
  sh.getRange(1, 1, 1, 7).setValues([['時間', '使用者', '動作', '分頁', '位置', '舊值', '新值']]);
  sh.setFrozenRows(1);
  sh.hideSheet();
  return sh;
}

function record_(log, action, sheet, where, before, after) {
  var t = function (s) { return safeText_(clean_(s)); };
  log.appendRow([new Date(), Session.getActiveUser().getEmail(), action, sheet, where, t(before), t(after)]);
}

/** 讀整個分頁：v＝可比對的值，d＝畫面顯示值 */
function grid_(ss, sh) {
  var range = sh.getDataRange();
  var v = range.getValues().map(function (r) { return r.map(function (x) { return norm_(ss, x); }); });
  var d = range.getDisplayValues(), n = v.length;
  while (n > 0 && v[n - 1].every(function (x) { return x === ''; })) n--;
  return { v: v.slice(0, n), d: d.slice(0, n) };
}

function trim_(rows) {
  var n = rows.length;
  while (n > 0 && rows[n - 1].every(function (x) { return x === ''; })) n--;
  return rows.slice(0, n);
}

function a1_(r, c) {
  var s = '';
  while (c > 0) { s = String.fromCharCode(65 + (c - 1) % 26) + s; c = Math.floor((c - 1) / 26); }
  return s + r;
}
