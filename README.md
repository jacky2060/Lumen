<div align="center">
  <img src="packaging/lumen.svg" width="96" alt="Lumen icon" />
  <h1>Lumen</h1>
  <p>A fast, local-first AI image and video gallery for <strong>Linux</strong> and <strong>Android</strong>.</p>
  <p>
    <a href="https://github.com/jacky2060/Lumen/actions/workflows/ci.yml"><img src="https://github.com/jacky2060/Lumen/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://github.com/jacky2060/Lumen/releases"><img src="https://img.shields.io/github/v/release/jacky2060/Lumen?include_prereleases" alt="Latest Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg" alt="License: GPL-3.0-or-later" /></a>
    <img src="https://img.shields.io/badge/platforms-Linux%20x86__64%20%7C%20Android%20arm64--v8a-informational.svg" alt="Platforms" />
  </p>
  <p>Built with <strong>Rust</strong> (ONNX Runtime) and <strong>Flutter</strong> (Material 3). Inspired by <a href="https://github.com/IacobIonut01/ReFra">ReFra</a>.</p>
</div>

> **Privacy:** All indexing, search embeddings, OCR, face grouping, and duplicate detection run locally on your device. No cloud uploads, no accounts, and no telemetry. Optional AI models are downloaded directly from Hugging Face (and GitHub for PP-OCRv6 ONNX weights) into your local cache.

## Screenshots

<p align="center">
  <img src="docs/screenshots/desktop-timeline.png" alt="Lumen desktop Timeline view" width="49%" />
  <img src="docs/screenshots/desktop-search.png" alt="Lumen semantic Smart Search for 'yummy food'" width="49%" />
</p>
<p align="center"><em>Desktop Timeline (Month view) and local semantic Smart Search (<code>"yummy food"</code>) using public-domain / CC0 photos from Wikimedia Commons and NASA.</em></p>

## Features

- **First-Setup Welcome Guide:** Walks you through theme preferences, folder access or Android permissions, and optional AI downloads on first launch. Re-run it anytime from **Settings**.
- **Fast Full-Library Timeline:** Opens large libraries right away with viewport-prioritized JPEG thumbnails (using Android `ContentResolver.loadThumbnail` when available) and an always-visible grid size control.
- **Semantic Smart Search & Hybrid OCR:** Search your photos and videos by description or visible text using on-device vision-language models (**EmbeddingGemma 2**, **SigLIP 2**, **CLIP**) fused with local **PP-OCRv6** SQLite FTS5 indexing via Reciprocal Rank Fusion (RRF).
- **Albums, Categories & People:** Dedicated tabs ordered **Albums → Categories → People**, smart and custom prompt-based categories (with a Settings prompt if no search model is installed), and high-resolution original-crop face avatars.
- **Exact & Near Duplicates:** Background SHA-256 exact duplicate hashing plus cosine-similarity near-duplicate clustering.
- **Immersive Media Viewer:**
  - Edge-to-edge full screen with tap-to-hide UI chrome for both images and videos
  - Focal double-tap zoom, one-handed tap-and-drag quick zoom, pinch/pan, pull-down-to-dismiss, and smooth button-based 90° rotation
  - Native video playback via direct **`libmpv` (`FlTextureGL` + VAAPI)** on Linux and **`Media3 ExoPlayer`** on Android
  - Animated GIF/WebP playback with `GIF` grid badges
  - Live QR/barcode detection (`rxing`), Copy Image, Share, and Move to Trash
- **Adaptive Material 3 UI:** System / Dark / Light / AMOLED themes, plus Android 12+ dynamic wallpaper colors.
- **Smart Auto-Scan & Handover:** Configurable startup scanning with per-pipeline toggles (`Embeddings`, `Faces`, `OCR`) and optional ReFra Handover server sync.
- **Headless CLI:** `lumen` binary (`gui`, `scan`, `search`, `search-hybrid`, `dupes`, `models`, `index`, `albums`, `people`, `categories`, `scan-qr`, `favorite`, `stats`, `watch`, `handover-test`, `benchmark`).

## Status & Known Limitations

- **Early pre-release (`v0.1.x`):** Core gallery, search, and playback work end-to-end, but expect rough edges as features continue to settle.
- **Android architecture & OS:** Pre-built APKs target **`arm64-v8a`** on **Android 10+ (`minSdk 29`)** only.
- **Android ML acceleration:** Inference defaults to **CPU / XNNPACK** for stability, with an optional **WebGPU (Experimental)** toggle in Settings (deprecated NNAPI is not used).
- **Subject Cutout (Coming Soon):** `MobileSAM` is listed in the model manifest for upcoming background-isolation features and is not yet active in the UI.

## Download & Install

Pre-built binaries are published on [GitHub Releases](https://github.com/jacky2060/Lumen/releases).

### Linux (`x86_64` AppImage)
1. Download `Lumen-*.AppImage` from Releases.
2. Make it executable and run it:
   ```bash
   chmod +x Lumen-*.AppImage
   ./Lumen-*.AppImage
   ```
   The AppImage bundles a minimal codec-only `libmpv` + `FFmpeg` build, so you do **not** need `mpv` installed on your system. Some distributions require FUSE 2 (`libfuse2` / `fuse2`) to run AppImages.

### Android (`arm64-v8a` APK)
1. Download `app-release.apk` (or the versioned `.apk`) from Releases on an **Android 10+** (`arm64-v8a`) device.
2. Install it and grant photo/video access during the welcome guide.

### Verify Downloads
Each release includes a combined `SHA256SUMS.txt`. Verify your download with:
```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
```

## Optional AI Models

Lumen works as a fast local gallery with **no models installed**. When you want AI features, you can download, import offline, or remove any model anytime in **Settings**:

| Model | Role | Size | License | Notes |
| --- | --- | --- | --- | --- |
| **EmbeddingGemma 2 (Recommended)** | Smart Search (photos + videos) | `301.2 MB` | Apache-2.0 | Default; multilingual, adjustable detail (`768` / `512` / `256`) |
| **SigLIP 2** | Smart Search (photos) | `475.0 MB` | Apache-2.0 | Keeps full image shape without cropping |
| **CLIP (Lightweight)** | Smart Search (photos) | `147.8 MB` | MIT | Smallest and fastest for basic English search |
| **Faces — Balanced** | Face Grouping | `9.5 MB` | MIT / Apache-2.0 | Compact YuNet + INT8 SFace |
| **Faces — High Accuracy** | Face Grouping | `37.0 MB` | MIT / Apache-2.0 | Better at tricky angles and lighting |
| **Text Recognition (OCR)** | Text Search | `16.0 MB` | Apache-2.0 | PP-OCRv6; reads text in photos and screenshots (incl. upside-down) |
| **Subject Cutout** | Background Isolation | `42.4 MB` | Apache-2.0 | Coming soon (MobileSAM) |

## Local Data Paths

| Platform | Database | Config | Cache / Models |
| --- | --- | --- | --- |
| Linux (XDG) | `~/.local/share/lumen/lumen.db` | `~/.config/lumen/config.toml` | `~/.cache/lumen/` |
| Android | App internal `files/lumen.db` | App internal `files/config.toml` | `cache/thumbs/` (models in `no_backup/models/`) |

## FAQ & Troubleshooting

- **Do I need to download AI models to use Lumen?**  
  No. Skip model downloads during setup to use Lumen strictly as a fast, offline photo and video gallery.
- **Does the Linux AppImage require system `mpv`?**  
  No. The AppImage ships with a minimal codec-only `libmpv` + `FFmpeg` build. Source builds link against your system `libmpv`.
- **Why does Android run AI models on CPU instead of GPU/NNAPI?**  
  NNAPI is deprecated, and WebGPU can lose the GPU context on some mobile drivers (`DeviceLost`). Lumen defaults to ONNX Runtime's reliable CPU/XNNPACK backend on Android, and you can opt into **WebGPU (Experimental)** in **Settings**.
- **Video playback or hardware decoding fails on a Linux source build:**  
  Install your distro's Mesa/VAAPI drivers (e.g., `intel-media-driver` or `mesa-va-drivers`). The Flutter Linux plugin automatically calls `setlocale(LC_NUMERIC, "C")` before initializing `libmpv`.
- **How do I re-run the welcome guide?**  
  Open **Settings** and select **Run setup guide again** near the bottom of the screen.

## Support

Found a bug or have a feature request? Open an issue on [GitHub Issues](https://github.com/jacky2060/Lumen/issues).

## Building from Source

### Prerequisites
- Rust stable (`edition = 2024`, `rust-version = 1.92`) + `cargo-ndk` (for Android)
- Flutter `3.50.4+` + `flutter_rust_bridge_codegen v2.13.0`
- **Ubuntu / Debian (24.04):**
  ```bash
  sudo apt-get install -y libgtk-3-dev libmpv-dev libepoxy-dev libdav1d-dev cmake ninja-build clang pkg-config nasm
  ```
- **Arch Linux:**
  ```bash
  sudo pacman -S --needed gtk3 mpv libepoxy dav1d cmake ninja clang pkgconf nasm
  ```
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
flutter pub get
flutter build apk --release --target-platform android-arm64
```

Optional release signing reads `apps/flutter/android/key.properties` (gitignored) or environment variables `LUMEN_KEYSTORE_PATH`, `LUMEN_KEYSTORE_PASSWORD`, `LUMEN_KEY_ALIAS`, and `LUMEN_KEY_PASSWORD`.

### Reproducible Containers & Packaging
```bash
# Build minimal libmpv/FFmpeg + AppImage inside Ubuntu 24.04 container
podman build -f containers/Containerfile.appimage -t lumen-appimage .
./scripts/build-appimage.sh

# Build Android APK inside container
podman build -f containers/Containerfile.android -t lumen-android .
./scripts/build-apk.sh
```

### Runtime Requirements (Linux Source Builds)
- Dynamically links system `libmpv`, `gtk3`, and Mesa/VAAPI drivers (the AppImage bundles codec-only `libmpv` + `FFmpeg`).
- ML inference uses ONNX Runtime `1.31.0` (`WebGPU` with CPU fallback on Linux, `CPU` / `XNNPACK` on Android).

## Model Licenses

ML model weights are **never bundled** in Lumen binaries or this repository. When downloaded at runtime from Hugging Face (or GitHub for PP-OCRv6 ONNX weights), each model remains subject to its upstream license. EmbeddingGemma 2 is licensed under **`Apache-2.0`** (its model card separately asks deployments to follow Google's **Gemma Prohibited Use Policy**); SigLIP 2, PP-OCRv6, and MobileSAM use `Apache-2.0`; YuNet and SFace use `MIT` / `Apache-2.0`; CLIP ViT-B/32 uses `MIT`.

## License

Lumen is inspired by [**ReFra**](https://github.com/IacobIonut01/ReFra) and licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (including ported Apache-2.0 components and GPLv3 corresponding source details).
