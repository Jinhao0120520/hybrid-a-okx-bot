# Hybrid A (合體版 A) — OKX 4H 自動化交易機器人 & 即時戰情監控台

> **Note:** **Gemini made** — 本專案策略架構、Walk-Forward 嚴格回測、實盤風控機器人與 Web 戰情監控台均由 **Gemini (Antigravity)** 協助設計與實作。

---

## 核心策略與架構特色

1. **三態雙引擎切換（4H K 線週期 + 1D 大趨勢濾網）**
   - **牛市 (`1D Bull + 4H Bull`)**：採用 `2B` 神經網路評分（`p_up >= 0.50`）順勢抱波段做多。
   - **熊市 (`1D Bear`)**：採用 **45 個異質 NumPy 小頭腦**（通道派 15 / 動能派 15 / 資金流派 15）多數決投票做空（`>= 28/45` 票）。
   - **猴市 (`4H Neutral + ER < 0.16`)**：極端箱型均值回歸高拋低吸。
   - **季度重訓**：每 `91` 天自動用過去 `360` 天資料重訓一次，純 NumPy 計算（無需 GPU，峰值記憶體 ~28 MB）。

2. **實盤安全三大鐵律**
   - **交易所端硬止損 (`place_exchange_sl`)**：開倉立即向 OKX 送出逐倉 `reduceOnly` 條件止損單；若掛單失敗立即市價平倉，絕不裸奔。移動止損同步更新 OKX 伺服器端止損單。
   - **Write-Ahead `PENDING` + 開機自動對帳 (`reconcile_with_exchange`)**：下單前先寫入待確認狀態；重開機先向 OKX 查詢真實持倉與條件委託，防止失憶重複開倉。
   - **`1,500 U` 交易池封頂 + 超額自動鎖利 (`sweep_excess_profit`)**：超過 `POOL_CAP_U` 的利潤透過 OKX 零手續費內部劃轉至資金帳戶 / 活存賺幣（API Key 不需開啟提幣權限）。

3. **即時 HTML 戰情監控台 (`hybrid_a_dashboard.py`)**
   - 監控 `http://127.0.0.1:8765`（每 30 秒自動更新）：帳戶餘額、鎖利進度、持倉與 OKX 硬止損、4 幣 `1D/4H` 狀態、`45` 頭腦三派系投票進度條、OKX 即時大單巨鯨動向與新聞 RSS。

---

## 快速啟動

### 1. 設定環境變數
複製 `hybrid_a.env.example` 為 `.env`，填入你的 OKX API 資訊（**強烈建議先用 `IS_DEMO=True` 模擬盤，且絕對不要開啟 API 提幣權限**）：

```bash
cp hybrid_a.env.example .env
```

### 2. Ubuntu 一鍵部署（含 `1.1.1.1` DNS 與 `systemd` 24/7 守護）
```bash
chmod +x deploy_hybrid_a_ubuntu.sh
./deploy_hybrid_a_ubuntu.sh
```

### 3. 手動執行 / 測試
```bash
# 執行單元測試
python3 test_hybrid_a_bot.py

# 只抓公開行情檢查最新訊號（免 API Key，不下單）
python3 hybrid_a_bot.py --dry-run

# 啟動 Web 戰情監控台 (http://127.0.0.1:8765)
python3 hybrid_a_dashboard.py
```

---

## 免責聲明
本專案僅供量化交易研究與模擬盤測試參考，加密貨幣合約交易具高風險，請務必自行控管資金與槓桿。
