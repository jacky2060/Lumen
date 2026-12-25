# Lumen

A fast, local-first AI image and video gallery for **Linux** and **Android**, built with **Rust** (`ort` / ONNX Runtime) and **Flutter** (Material 3).

> **Privacy:** All indexing, embeddings, OCR, face grouping, and duplicate detection run locally on your device. Optional model downloads fetch directly from Hugging Face (and GitHub for PP-OCRv6 ONNX weights) into your local cache.

## Features

- **Fast metadata discovery & on-demand thumbnails:** Opens large libraries immediately with blank placeholders while a viewport-prioritized loader generates cached JPEG thumbnails (using Android `ContentResolver.loadThumbnail` when available).
- **Semantic Smart Search:** Local vision-language embeddings with selectable models (**EmbeddingGemma 2**, **SigLIP 2 NaFlex INT8**, **CLIP ViT-B/32 INT8**) and RAM-only MRL truncation (`768` / `512` / `256`).
- **Hybrid OCR + Metadata Search:** Local PP-OCR indexing into SQLite FTS5 fused with semantic similarity via Reciprocal Rank Fusion (RRF).
- **People, Categories & Folder Albums:** On-device face detection/clustering (`YuNet` + `SFace`), smart & custom prompt-based categories with permanent exclusions, and directory-based albums.
- **Exact & Near Duplicates:** SHA-256 exact duplicate detection (backfilled in the background) plus cosine-similarity near-duplicate clustering.
- **In-App Media Viewer:**
  - Smooth pinch/pan/double-tap zoom and 90° snapping rotation
  - Native video playback via direct **`libmpv` (`FlTextureGL` + VAAPI EGLImage)** on Linux and **`Media3 ExoPlayer`** on Android
  - Animated GIF/WebP playback with `GIF` grid badges
  - Live QR/barcode detection (`rxing`), Copy Image, Share, and Move to Trash
- **Adaptive Material 3 UI:** System / Dark / Light / AMOLED modes, plus optional Android 12+ dynamic wallpaper colors.
- **Smart Auto-Scan & Handover:** Configurable startup scanning with per-pipeline toggles (`Embeddings`, `Faces`, `OCR`) and optional ReFra Handover server sync.
- **Headless CLI:** `lumen` binary (`scan`, `search`, `dupes`, `models`, `index`, `people`, `categories`, `scan-qr`, `benchmark`).

## Runtime Requirements (Linux)

- On Linux, Lumen dynamically links system `libmpv` (or bundles a minimal codec-only `libmpv` + `FFmpeg` build in the AppImage), `gtk3`, and Mesa/VAAPI drivers.
- Hardware acceleration for ML search uses ONNX Runtime `1.31.0` (`WebGPU` with CPU fallback on Linux, `CPU` / `XNNPACK` on Android).

## Local Data Paths

| Platform | Database | Config | Cache / Models |
| --- | --- | --- | --- |
| Linux (XDG) | `~/.local/share/lumen/lumen.db` | `~/.config/lumen/config.toml` | `~/.cache/lumen/` |
| Android | App internal `files/lumen.db` | App internal `files/config.toml` | App `cache/` |

## Building from Source

### Prerequisites
- Rust stable (`edition = 2024`) + `cargo-ndk` (for Android)
- Flutter `3.50+` + `flutter_rust_bridge_codegen v2.13.0`
- **Linux:** `gtk3`, `mpv` (`libmpv`), `libepoxy`, `dav1d`, `cmake`, `ninja`, `clang`, `pkg-config`
- **Android:** JDK 17, Android SDK (`platforms;android-36`, `build-tools;36.0.0`, `ndk;30.0.16248370`, `cmake;3.22.1`)

### Linux Desktop
```bash
cargo build --release -p lumen-ffi
cargo build --release -p lumen-desktop
cd apps/flutter
flutter pub get
flutter build linux --release
./build/linux/x64/release/bundle/lumen_app
```

### Android (`arm64-v8a`)
```bash
cargo ndk -t arm64-v8a --platform 29 \
  -o apps/flutter/android/app/src/main/jniLibs \
  build --release -p lumen-ffi --no-default-features --features android
cd apps/flutter
flutter build apk --release --target-platform android-arm64
```

Optional release signing reads `apps/flutter/android/key.properties` (gitignored) or environment variables `LUMEN_KEYSTORE_PATH`, `LUMEN_KEYSTORE_PASSWORD`, `LUMEN_KEY_ALIAS`, `LUMEN_KEY_PASSWORD`.

### Reproducible Containers & Packaging
```bash
# Build minimal libmpv/FFmpeg + AppImage inside Ubuntu 24.04 container
podman build -f containers/Containerfile.appimage -t lumen-appimage .
./scripts/build-appimage.sh

# Build Android APK inside container
podman build -f containers/Containerfile.android -t lumen-android .
./scripts/build-apk.sh
```

## Model Licenses

ML model weights are **never bundled** in Lumen binaries or this repository. When downloaded at runtime from Hugging Face (or GitHub for PP-OCRv6 ONNX weights), each model remains subject to its upstream license. In particular, EmbeddingGemma 2 uses Google's **Gemma Terms of Use** (which include redistribution restrictions and require keeping weights unbundled); SigLIP 2, YuNet, SFace, PP-OCRv6, and MobileSAM use MIT/Apache-2.0; CLIP ViT-B/32 uses MIT.

## License

Lumen is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
