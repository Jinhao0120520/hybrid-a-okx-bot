#!/usr/bin/env bash
set -euo pipefail

# 合體版 A (Hybrid A) Ubuntu 一鍵部署腳本
# 用法：chmod +x deploy_hybrid_a_ubuntu.sh && ./deploy_hybrid_a_ubuntu.sh

BOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$BOT_DIR/.venv"
USER_NAME="$(whoami)"

echo "=== [1/4] 設定 Cloudflare 1.1.1.1 DNS (防止 ISP DNS 抽風) ==="
if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet systemd-resolved; then
    sudo mkdir -p /etc/systemd/resolved.conf.d
    cat <<'EOF' | sudo tee /etc/systemd/resolved.conf.d/cloudflare-dns.conf >/dev/null
[Resolve]
DNS=1.1.1.1 1.0.0.1
FallbackDNS=8.8.8.8
EOF
    sudo systemctl restart systemd-resolved
    echo "已設定系統 DNS 為 1.1.1.1 / 1.0.0.1"
else
    echo "未偵測到 systemd-resolved，跳過 DNS 自動設定（可手動檢查 /etc/resolv.conf）"
fi

echo "=== [2/4] 安裝 Python 虛擬環境與相依套件 ==="
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip
python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/pip" install --upgrade pip
"$VENV_DIR/bin/pip" install "ccxt>=4.2.0" "pandas>=2.0.0" "numpy>=1.24.0" "python-dotenv>=1.0.0" "requests>=2.31.0"

echo "=== [3/4] 檢查 .env 設定檔 ==="
if [ ! -f "$BOT_DIR/.env" ]; then
    cp "$BOT_DIR/hybrid_a.env.example" "$BOT_DIR/.env"
    echo "⚠️  已建立 .env，請務必填入 OKX_API_KEY / OKX_SECRET / OKX_PASSPHRASE！"
fi

echo "=== [4/4] 建立 systemd 守護服務 (斷線/崩潰自動重啟) ==="
cat <<EOF | sudo tee /etc/systemd/system/hybrid-a-bot.service >/dev/null
[Unit]
Description=Hybrid A OKX 4H Trading Bot
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$BOT_DIR
ExecStart=$VENV_DIR/bin/python $BOT_DIR/hybrid_a_bot.py
Restart=always
RestartSec=5
StandardOutput=append:$BOT_DIR/hybrid_a_bot.log
StandardError=append:$BOT_DIR/hybrid_a_bot.log

[Install]
WantedBy=multi-user.target
EOF

cat <<EOF | sudo tee /etc/systemd/system/hybrid-a-dashboard.service >/dev/null
[Unit]
Description=Hybrid A Live Web Monitoring Dashboard
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$USER_NAME
WorkingDirectory=$BOT_DIR
ExecStart=$VENV_DIR/bin/python $BOT_DIR/hybrid_a_dashboard.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable hybrid-a-bot.service hybrid-a-dashboard.service
sudo systemctl restart hybrid-a-bot.service hybrid-a-dashboard.service

echo ""
echo "✅ Ubuntu 部署完成！"
echo "1. 查看機器人即時日誌：  journalctl -u hybrid-a-bot -f  或  tail -f $BOT_DIR/hybrid_a_bot.log"
echo "2. 查看服務狀態：        sudo systemctl status hybrid-a-bot hybrid-a-dashboard"
echo "3. 電腦開啟監控台：      若在本機 Ubuntu 直接開 http://127.0.0.1:8765"
echo "                         若在遠端 VPS，在自己電腦執行：ssh -N -L 8765:127.0.0.1:8765 $USER_NAME@你的VPS_IP"
echo "                         然後瀏覽器打開 http://127.0.0.1:8765（安全加密，不對公網裸露）"
