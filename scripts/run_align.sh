#!/usr/bin/env bash
# Simple wrapper to align a folder using MFA if installed.
AUDIO_DIR=$1
TRANS_DIR=$2
OUT_DIR=$3
MODEL=${4:-english}

if ! command -v mfa >/dev/null 2>&1; then
  echo "MFA not found in PATH. Install MFA first."
  exit 1
fi

mfa align "$AUDIO_DIR" "$TRANS_DIR" "$MODEL" "$OUT_DIR"

