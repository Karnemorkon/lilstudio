#!/usr/bin/env bash
# Типова перевірка Java-коду Android-модуля без Android SDK (мінімальні API-stubs)
# та live-перевірка чистого HTTP/WAV-ядра проти запущеного lilstudio-server.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${TMPDIR:-/tmp/opencode}/lilstudio-android-javac"
rm -rf "$OUT"
mkdir -p "$OUT"
javac -encoding UTF-8 -d "$OUT" \
  $(find tools/stubs -name '*.java') \
  $(find app/src/main/java -name '*.java') \
  tools/VerifyClient.java
echo "javac OK (Android API stubs + pure-Java core)"
if [[ -n "${LILSTUDIO_URL:-}" ]]; then
  java -cp "$OUT" VerifyClient "$LILSTUDIO_URL"
fi
