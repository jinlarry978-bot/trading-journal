# 車輛管理網頁

以 Google Apps Script 把車輛試算表做成手機、電腦皆可瀏覽與編輯的網頁。規格與計算口徑見 [SPEC.md](SPEC.md)。

> 本 repo 是公開的。試算表 ID、Email、指令碼 ID、部署 ID 與登入憑證只能放在 GitHub Secrets，不要寫進任何檔案。

> 自動推送是選用功能。沒有設定 `CLASPRC_JSON` 時，GitHub 只跑測試、不部署；改版時在已登入 clasp 的電腦執行 `deploy.sh`，並帶入 `DEPLOYMENT_ID` 以沿用同一個網址。

## 啟用自動推送（只做一次）

請用**對試算表有編輯權限**的 Google 帳號操作。

1. 到 <https://script.google.com/home/usersettings> 開啟「Google Apps Script API」。
2. 到 <https://script.google.com> 建立新專案，在「專案設定」複製**指令碼 ID**。
3. 在自己的電腦安裝 Node.js 後執行，並在瀏覽器完成登入：
   ```
   npx @google/clasp@3.4.1 login
   ```
   登入憑證會存在使用者資料夾的 `.clasprc.json`（Windows：`%USERPROFILE%\.clasprc.json`）。這個檔案等同密碼，不要傳給任何人。
4. 到 GitHub repo 的 Settings → Secrets and variables → Actions，新增：

   | 名稱 | 內容 |
   |---|---|
   | `CLASPRC_JSON` | `.clasprc.json` 的完整內容 |
   | `SCRIPT_ID` | 步驟 2 的指令碼 ID |
   | `SPREADSHEET_ID` | 試算表網址中 `/d/` 與 `/edit` 之間的字串 |
   | `ALLOWED_EMAILS` | 可使用的 Google 帳號，以逗號分隔 |

5. 合併到 `main`（或在 Actions 手動執行「車輛管理網頁」）。第一次會推送程式碼，然後因為缺少 `DEPLOYMENT_ID` 而顯示失敗，屬正常。
6. 回到 Apps Script 專案：部署 → 新增部署作業 → 網頁應用程式，執行身分選「存取網頁應用程式的使用者」，存取權選「任何擁有 Google 帳戶的使用者」。複製**部署作業 ID**，新增為 GitHub Secret `DEPLOYMENT_ID`。
7. 開啟網頁應用程式網址並授權。到「更多」按「初始化」，再按「系統檢查」，確認全部顯示正常。

之後只要 `main` 上的 `car-webapp/` 有變更，就會自動測試、推送並更新同一個網址；測試失敗不會部署。

## 試算表共用設定

網頁的白名單只管網頁。試算表若設為「知道連結的任何人」，拿到連結的人仍可直接開啟，請改為「限制」並只加入需要的帳號。

## 測試

```
npm install --no-save playwright@1.63.0 && npx playwright install chromium
node test/run.js
```

測試使用虛構資料與模擬的 Apps Script 服務，不會連到真正的試算表。正式環境請以「系統檢查」確認。

## 常見問題

| 狀況 | 處理 |
|---|---|
| 顯示「沒有使用權限」 | 把該帳號加入 `ALLOWED_EMAILS` 後重新執行部署 |
| 顯示「欄列位置已變動」 | 試算表的列或欄被插入或刪除，請還原位置 |
| 部署出現 401 或 `invalid_grant` | 重新執行 clasp login，並更新 `CLASPRC_JSON` |
