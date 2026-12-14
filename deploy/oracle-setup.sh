#!/usr/bin/env bash
# DeltaSAT — one-command install on an Ubuntu server (Oracle Cloud Always
# Free Ampere A1, or any Ubuntu 22.04/24.04 machine). See DEPLOY.md.
#
# Run on the server:
#   curl -fsSL https://raw.githubusercontent.com/NTahsin/DeltaSAT-/main/deploy/oracle-setup.sh -o setup.sh
#   sudo bash setup.sh                       # http://<server-ip>/toolkit.html
#   sudo bash setup.sh deltasat.example.org  # https with your own domain
#
# Run it again at any time to update to the latest code on GitHub; the
# downloaded satellite data are kept.
set -euo pipefail

DOMAIN="${1:-}"
REPO="https://github.com/NTahsin/DeltaSAT-.git"
APP_DIR=/opt/deltasat
DATA_DIR=/opt/deltasat-data
ENV_FILE=/opt/deltasat.env

say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run with sudo:  sudo bash $0 $*"; exit 1
fi

# 1. Firewall inside the server. Oracle's Ubuntu images block every port
#    except SSH; open 80 (http) and 443 (https). Done before Docker is
#    installed, so Docker's own rules are not saved into the file.
say "Opening ports 80 and 443 in the server firewall"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git curl iptables-persistent >/dev/null
for p in 80 443; do
  iptables -C INPUT -p tcp --dport "$p" -j ACCEPT 2>/dev/null \
    || iptables -I INPUT 1 -p tcp --dport "$p" -j ACCEPT
done
if ! command -v docker >/dev/null; then
  netfilter-persistent save >/dev/null
fi

# 2. Docker (official packages; includes BuildKit, which the Dockerfile needs)
if ! command -v docker >/dev/null; then
  say "Installing Docker"
  curl -fsSL https://get.docker.com | sh
fi
systemctl enable --now docker >/dev/null

# 3. Code
say "Getting the latest DeltaSAT code"
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" pull --ff-only
else
  git clone --depth 1 "$REPO" "$APP_DIR"
fi

# 4. Settings, kept in a file only root can read
if [ ! -f "$ENV_FILE" ]; then
  say "GitHub token"
  echo "Paste a GitHub fine-grained token with read-only access to public"
  echo "repositories (avoids GitHub's download limit), or press Enter to skip:"
  TOKEN=""
  if [ -r /dev/tty ]; then read -rs TOKEN </dev/tty || true; fi
  echo
  umask 077
  {
    echo "GITHUB_TOKEN=${TOKEN}"
    echo "DATA_OFFLINE=0"
    echo "MAX_CONCURRENT_JOBS=1"
    echo "MAX_QUEUED_JOBS=10"
    echo "JOB_TTL_HOURS=24"
  } > "$ENV_FILE"
fi

# 5. Build the image. The satellite data are not baked in: they are
#    downloaded once into $DATA_DIR and survive rebuilds and updates.
say "Building the DeltaSAT image (first time: about 5–10 minutes)"
mkdir -p "$DATA_DIR"
chown -R 1000:1000 "$DATA_DIR"
docker build --build-arg PREFETCH_KINDS=none -t deltasat "$APP_DIR"

# 6. Start DeltaSAT and the Caddy web server (automatic HTTPS for a domain)
say "Starting DeltaSAT"
docker network inspect deltasat >/dev/null 2>&1 || docker network create deltasat >/dev/null
docker rm -f deltasat >/dev/null 2>&1 || true
docker run -d --name deltasat --restart unless-stopped --network deltasat \
  --memory 10g --env-file "$ENV_FILE" \
  -v "$DATA_DIR":/home/user/work \
  -p 127.0.0.1:7860:7860 \
  deltasat >/dev/null

SITE="${DOMAIN:-:80}"
docker rm -f caddy >/dev/null 2>&1 || true
docker run -d --name caddy --restart unless-stopped --network deltasat \
  -p 80:80 -p 443:443 -v caddy_data:/data -v caddy_config:/config \
  caddy:2 caddy reverse-proxy --from "$SITE" --to deltasat:7860 >/dev/null

say "Waiting for DeltaSAT to answer"
for _ in $(seq 1 60); do
  if curl -fs http://127.0.0.1:7860/health >/dev/null; then break; fi
  sleep 2
done
curl -fs http://127.0.0.1:7860/health >/dev/null \
  || { echo "DeltaSAT did not start. Show its log with:  sudo docker logs deltasat"; exit 1; }

# 7. Download the whole database once in the background (≈ 5.7 GB)
if [ ! -f "$DATA_DIR/.prefetch_started" ]; then
  say "Downloading the satellite database in the background (≈ 5.7 GB)"
  touch "$DATA_DIR/.prefetch_started"
  docker exec -d deltasat sh -c 'python prefetch_data.py > /home/user/work/prefetch.log 2>&1'
  echo "Follow progress with:  sudo tail -f $DATA_DIR/prefetch.log"
fi

IP="$(curl -fs4 https://ifconfig.me 2>/dev/null || hostname -I | awk '{print $1}')"
say "Done"
if [ -n "$DOMAIN" ]; then
  echo "Open:  https://$DOMAIN/toolkit.html"
else
  echo "Open:  http://$IP/toolkit.html"
fi
