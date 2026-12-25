#!/usr/bin/env bash
# 推送到 Apps Script 並更新網頁應用程式。
# 需要環境變數：SCRIPT_ID、SPREADSHEET_ID、ALLOWED_EMAILS（逗號分隔）
# 選用：DEPLOYMENT_ID（沿用同一個網址；未提供則建立新部署）
set -euo pipefail
cd "$(dirname "$0")"
: "${SCRIPT_ID:?缺少 SCRIPT_ID}" "${SPREADSHEET_ID:?缺少 SPREADSHEET_ID}" "${ALLOWED_EMAILS:?缺少 ALLOWED_EMAILS}"
CLASP="npx --yes @google/clasp@3.4.1"

# 敏感設定只在部署當下產生，兩個檔案都列在 .gitignore
node -e '
const fs = require("fs"), e = process.env;
fs.writeFileSync(".clasp.json", JSON.stringify({ scriptId: e.SCRIPT_ID, rootDir: "src" }));
fs.writeFileSync("src/Config.js", "var DEPLOY_CONFIG = " + JSON.stringify({
  SPREADSHEET_ID: e.SPREADSHEET_ID, ALLOWED_EMAILS: e.ALLOWED_EMAILS }) + ";\n");
'
trap 'rm -f src/Config.js .clasp.json' EXIT

$CLASP push --force
if [ -n "${DEPLOYMENT_ID:-}" ]; then
  $CLASP update-deployment "$DEPLOYMENT_ID" --description "自動部署 ${GITHUB_SHA:-local}" >/dev/null
  echo "已更新既有部署，網址不變"
elif [ -n "${GITHUB_ACTIONS:-}" ]; then
  # 公開 repo 的執行紀錄任何人都看得到，不在這裡印出部署 ID
  echo "::error::程式碼已推送，但缺少 DEPLOYMENT_ID，未更新網頁。請依 README 完成首次部署" ; exit 1
else
  $CLASP create-deployment --description "首次部署"
fi
