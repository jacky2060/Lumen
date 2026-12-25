#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(grep '^version = ' "${ROOT}/Cargo.toml" | head -n1 | sed 's/.*"\(.*\)".*/\1/')"
DIST_DIR="${ROOT}/dist"

echo "==> Building Lumen v${VERSION} Android arm64-v8a lumen_ffi"
cd "${ROOT}"
cargo ndk -t arm64-v8a --platform 29 \
  -o apps/flutter/android/app/src/main/jniLibs \
  build --release -p lumen-ffi --no-default-features --features android

echo "==> Building Flutter Android release APK (arm64-v8a)"
cd "${ROOT}/apps/flutter"
flutter pub get
flutter build apk --release --target-platform android-arm64

mkdir -p "${DIST_DIR}"
OUT="${DIST_DIR}/Lumen-${VERSION}-arm64-v8a.apk"
cp "${ROOT}/apps/flutter/build/app/outputs/flutter-apk/app-release.apk" "${OUT}"
(cd "${DIST_DIR}" && sha256sum "$(basename "${OUT}")" > "$(basename "${OUT}").sha256")
echo "==> Done: ${OUT}"
