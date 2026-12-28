#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(grep '^version = ' "${ROOT}/Cargo.toml" | head -n1 | sed 's/.*"\(.*\)".*/\1/')"
DIST_DIR="${ROOT}/dist"

if command -v glslc >/dev/null 2>&1; then
  export Vulkan_GLSLC_EXECUTABLE="$(command -v glslc)"
fi

echo "==> Building Lumen v${VERSION} Android arm64-v8a lumen_ffi"
cd "${ROOT}"
cargo ndk -t arm64-v8a --platform 29 \
  -o apps/flutter/android/app/src/main/jniLibs \
  build --release -p lumen-ffi --no-default-features --features android

echo "==> Copying llama.cpp/ggml companion libraries and libc++_shared.so"
JNILIBS_DIR="${ROOT}/apps/flutter/android/app/src/main/jniLibs/arm64-v8a"
cp -f "${ROOT}"/target/aarch64-linux-android/release/libllama*.so \
  "${ROOT}"/target/aarch64-linux-android/release/libmtmd*.so \
  "${ROOT}"/target/aarch64-linux-android/release/libggml*.so \
  "${JNILIBS_DIR}/"
cp -f "${ANDROID_NDK_HOME}"/toolchains/llvm/prebuilt/*/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so \
  "${JNILIBS_DIR}/"

NM_BIN=$(ls "${ANDROID_NDK_HOME}"/toolchains/llvm/prebuilt/*/bin/llvm-nm 2>/dev/null | head -n 1 || true)
if [[ -n "${NM_BIN}" && -x "${NM_BIN}" ]]; then
  echo "==> Verifying nativeInitHooks symbol"
  "${NM_BIN}" -D --defined-only \
    "${JNILIBS_DIR}/liblumen_ffi.so" | grep -q nativeInitHooks
fi

echo "==> Building Flutter Android release APK (arm64-v8a)"
cd "${ROOT}/apps/flutter"
flutter pub get
flutter build apk --release --target-platform android-arm64

mkdir -p "${DIST_DIR}"
OUT="${DIST_DIR}/Lumen-${VERSION}-arm64-v8a.apk"
cp "${ROOT}/apps/flutter/build/app/outputs/flutter-apk/app-release.apk" "${OUT}"
(cd "${DIST_DIR}" && sha256sum "$(basename "${OUT}")" > "$(basename "${OUT}").sha256")
echo "==> Done: ${OUT}"
