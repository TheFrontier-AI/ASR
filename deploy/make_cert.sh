#!/usr/bin/env bash
# Copyright (c) 2026 The Frontier Company Limited. All rights reserved.
# Licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use requires written permission from The Frontier Company Limited.
# Self-signed certificate so the web UI can serve HTTPS (needed for the browser microphone
# on any address other than localhost). Usage: bash deploy/make_cert.sh [out_dir] [extra-ip ...]
set -euo pipefail
OUT="${1:-data/certs}"; shift || true
mkdir -p "$OUT"
SAN="DNS:localhost,IP:127.0.0.1"
for ip in $(hostname -I 2>/dev/null || true) "$@"; do SAN="$SAN,IP:$ip"; done
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=asr-webui" \
  -addext "subjectAltName=$SAN" -keyout "$OUT/key.pem" -out "$OUT/cert.pem" 2>/dev/null
chmod 600 "$OUT/key.pem"
echo "wrote $OUT/cert.pem and $OUT/key.pem (SAN: $SAN)"
echo "set in .env:  ASR_SSL_CERT=$OUT/cert.pem  ASR_SSL_KEY=$OUT/key.pem"
