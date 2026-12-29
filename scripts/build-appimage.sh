#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(grep '^version = ' "${ROOT}/Cargo.toml" | head -n1 | sed 's/.*"\(.*\)".*/\1/')"
DIST_DIR="${ROOT}/dist"
APPDIR="${ROOT}/target/AppDir"
BUNDLE_DIR="${ROOT}/apps/flutter/build/linux/x64/release/bundle"

echo "==> Building Lumen v${VERSION} Rust libraries & CLI"
cd "${ROOT}"
cargo build --release -p lumen-ffi -p lumen-desktop

echo "==> Building Flutter Linux release bundle"
cd "${ROOT}/apps/flutter"
CMAKE_CACHE="build/linux/x64/release/CMakeCache.txt"
if [[ -f "${CMAKE_CACHE}" ]] && ! grep -q "^CMAKE_HOME_DIRECTORY:INTERNAL=${ROOT}/apps/flutter/linux$" "${CMAKE_CACHE}"; then
  echo "==> Clearing stale CMake cache from another directory"
  rm -rf build/linux/x64/release
fi
flutter pub get
flutter build linux --release

echo "==> Staging AppDir"
rm -rf "${APPDIR}"
mkdir -p "${APPDIR}/usr/bin" "${APPDIR}/usr/lib" "${APPDIR}/usr/share/applications" "${APPDIR}/usr/share/icons/hicolor/256x256/apps"
cp -a "${BUNDLE_DIR}/." "${APPDIR}/usr/bin/"
cp "${ROOT}/target/release/lumen" "${APPDIR}/usr/bin/lumen"

# Bundle minimal self-compiled libmpv + FFmpeg when present (/opt/lumen-mpv/lib)
if [[ -d /opt/lumen-mpv/lib ]]; then
  echo "==> Bundling minimal libmpv & FFmpeg from /opt/lumen-mpv/lib"
  if compgen -G "/opt/lumen-mpv/lib/libmpv.so*" > /dev/null; then
    cp -a /opt/lumen-mpv/lib/libmpv.so* "${APPDIR}/usr/bin/lib/"
  fi
  if compgen -G "/opt/lumen-mpv/lib/x86_64-linux-gnu/libmpv.so*" > /dev/null; then
    cp -a /opt/lumen-mpv/lib/x86_64-linux-gnu/libmpv.so* "${APPDIR}/usr/bin/lib/"
  fi
  cp -a /opt/lumen-mpv/lib/libav*.so* "${APPDIR}/usr/bin/lib/"
  cp -a /opt/lumen-mpv/lib/libsw*.so* "${APPDIR}/usr/bin/lib/"
  for pat in \
    "/usr/lib/x86_64-linux-gnu/libdav1d.so*" \
    "/usr/lib/x86_64-linux-gnu/libplacebo.so*" \
    "/usr/lib/x86_64-linux-gnu/libass.so*" \
    "/usr/lib/x86_64-linux-gnu/libunibreak.so*" \
    "/usr/lib/x86_64-linux-gnu/libXpresent.so*" \
    "/usr/lib/x86_64-linux-gnu/libXss.so*" \
    "/usr/lib/x86_64-linux-gnu/libjpeg.so*" \
    "/usr/lib/x86_64-linux-gnu/libbz2.so*" \
    "/usr/lib/x86_64-linux-gnu/liblcms2.so*"; do
    if compgen -G "${pat}" > /dev/null; then
      cp -a ${pat} "${APPDIR}/usr/bin/lib/"
    fi
  done
fi

mkdir -p "${APPDIR}/usr/share/licenses/lumen"
cp "${ROOT}/LICENSE" "${APPDIR}/usr/share/licenses/lumen/LICENSE"
if [[ -f "${ROOT}/THIRD_PARTY_NOTICES.md" ]]; then
  cp "${ROOT}/THIRD_PARTY_NOTICES.md" "${APPDIR}/usr/share/licenses/lumen/THIRD_PARTY_NOTICES.md"
fi

cp "${ROOT}/packaging/io.github.jacky2060.lumen.desktop" "${APPDIR}/io.github.jacky2060.lumen.desktop"
cp "${ROOT}/packaging/io.github.jacky2060.lumen.desktop" "${APPDIR}/usr/share/applications/"

if command -v rsvg-convert >/dev/null 2>&1; then
  rsvg-convert -w 256 -h 256 "${ROOT}/packaging/lumen.svg" -o "${APPDIR}/io.github.jacky2060.lumen.png"
  cp "${APPDIR}/io.github.jacky2060.lumen.png" "${APPDIR}/usr/share/icons/hicolor/256x256/apps/"
else
  cp "${ROOT}/packaging/lumen.svg" "${APPDIR}/io.github.jacky2060.lumen.svg"
fi

cat > "${APPDIR}/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "${0}")")"
export LUMEN_ORIG_LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}"
export LD_LIBRARY_PATH="${HERE}/usr/bin/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${HERE}/usr/bin/lumen_app" "$@"
EOF
chmod +x "${APPDIR}/AppRun"

echo "==> Packaging AppImage"
mkdir -p "${DIST_DIR}"
OUT="${DIST_DIR}/Lumen-${VERSION}-x86_64.AppImage"
UPDATE_INFO="gh-releases-zsync|jacky2060|Lumen|latest|Lumen-*-x86_64.AppImage.zsync"
(cd "${DIST_DIR}" && ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 appimagetool -u "${UPDATE_INFO}" "${APPDIR}" "$(basename "${OUT}")")
(cd "${DIST_DIR}" && sha256sum "$(basename "${OUT}")" > "$(basename "${OUT}").sha256")
echo "==> Done: ${OUT}"
