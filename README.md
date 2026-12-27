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
  <p>Built with <strong>Rust</strong> and <strong>Flutter</strong>. Inspired by <a href="https://github.com/IacobIonut01/ReFra">ReFra</a>.</p>
</div>

> **Privacy:** Indexing, search, text recognition, face grouping, and duplicate detection all run locally on your device. No cloud uploads, no accounts, and no telemetry. Optional AI models are downloaded only when you choose them in **Settings**.

## Screenshots

<p align="center">
  <img src="docs/screenshots/desktop-timeline.png" alt="Lumen desktop Timeline view" width="49%" />
  <img src="docs/screenshots/desktop-search.png" alt="Lumen semantic Smart Search for 'yummy food'" width="49%" />
</p>
<p align="center"><em>Desktop Timeline and local Smart Search (<code>"yummy food"</code>) using public-domain / CC0 photos from Wikimedia Commons and NASA.</em></p>

## Features

- **Fast Library Browsing:** Opens large photo and video libraries immediately with smooth on-demand thumbnails, pinch/scroll column resizing, and multi-select for sharing or trashing.
- **Smart Search & Text Recognition:** Search photos and videos by description or visible text using optional on-device models (**EmbeddingGemma 2**, **SigLIP 2**, **CLIP**, and **PP-OCRv6**).
- **Albums, Categories & People:** Browse by folder albums, built-in or custom smart categories, and local face groups (with merging, review suggestions, and undo).
- **Duplicates:** Find exact file copies and visually similar photos so you can review and clean them up.
- **Media Viewer:** Full-screen viewer with tap-to-hide controls, zoom/pan, pull-down-to-dismiss, rotation, animated GIF playback, native video playback, QR/barcode detection, copy image/video, share, and trash.
- **Adaptive Design:** Material 3 interface with System, Dark, Light, and AMOLED themes, plus Android dynamic wallpaper colors.
- **Optional Sync & CLI:** Background auto-scanning, optional ReFra Handover server sync, and a headless `lumen` CLI for scripting and search.

## Status

- **Early release (`v0.2.x`):** Core browsing, search, face grouping, and playback work end-to-end, with active polish ongoing.
- **Android:** Pre-built APKs target **`arm64-v8a`** on **Android 10+** (`minSdk 29`). AI runs on CPU by default for stability, with an optional **WebGPU (Experimental)** toggle in Settings.
- **Coming soon:** Subject cutout (`MobileSAM`) is listed in Settings but not yet active in the viewer.

## Download & Install

Pre-built binaries are published on [GitHub Releases](https://github.com/jacky2060/Lumen/releases).

### Linux (`x86_64` AppImage)
1. Download `Lumen-*.AppImage` from Releases.
2. Make it executable and run it:
   ```bash
   chmod +x Lumen-*.AppImage
   ./Lumen-*.AppImage
   ```
   The AppImage bundles `libmpv` and `FFmpeg` (so you don't need `mpv` installed) and embeds update metadata for tools like **Gear Lever**. Some distributions require FUSE 2 (`libfuse2` / `fuse2`).

### Android (`arm64-v8a` APK)
1. Download the `.apk` from Releases on an **Android 10+** (`arm64-v8a`) device.
2. Install it and grant media access during the welcome guide.

### Verify Downloads
```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
```

## Optional AI Models

Lumen works as a fast offline gallery with **no models installed**. Download, import offline, or remove any model anytime in **Settings**:

| Model | Purpose | Size | License | Notes |
| --- | --- | --- | --- | --- |
| **EmbeddingGemma 2** | Smart Search (photos + videos) | `301.2 MB` | Apache-2.0 | Default; multilingual, adjustable detail |
| **SigLIP 2** | Smart Search (photos) | `475.0 MB` | Apache-2.0 | Preserves full aspect ratio |
| **CLIP (Lightweight)** | Smart Search (photos) | `147.8 MB` | MIT | Smallest and fastest for basic English search |
| **Faces — Balanced** | Face Grouping | `9.5 MB` | MIT / Apache-2.0 | Compact and fast |
| **Faces — High Accuracy** | Face Grouping | `37.0 MB` | MIT / Apache-2.0 | Better at tricky angles and lighting |
| **Text Recognition (OCR)** | Text Search | `16.0 MB` | Apache-2.0 | Reads text in photos and screenshots |
| **Subject Cutout** | Background Isolation | `42.4 MB` | Apache-2.0 | Coming soon |
| **ColQwen3.5 4.5B** | Smart Search + Heatmaps (Desktop) | `3.15 GB` | Apache-2.0 | Opt-in high-RAM multilingual late-interaction image & text retrieval |
| **d1-2B Search Verifier** | Search Verification (Desktop) | `2.00 GB` | LFM Open License v1.0 | Opt-in Stage-2 verifier streaming out false positives; royalty-free under $10M commercial revenue |

## Local Data Paths

| Platform | Database | Config | Cache / Models |
| --- | --- | --- | --- |
| Linux | `~/.local/share/lumen/lumen.db` | `~/.config/lumen/config.toml` | `~/.cache/lumen/` |
| Android | App internal `files/lumen.db` | App internal `files/config.toml` | `cache/thumbs/` (models in `no_backup/models/`) |

## FAQ

- **Do I need AI models to use Lumen?**  
  No. Skip model downloads during setup to use Lumen strictly as a local photo and video gallery.
- **Does the Linux AppImage need system `mpv`?**  
  No, it's bundled. Source builds use your system `libmpv`.
- **How do I re-run the welcome guide?**  
  Open **Settings** and select **Run setup guide again** near the bottom.
- **Where should I report bugs?**  
  Open an issue on [GitHub Issues](https://github.com/jacky2060/Lumen/issues).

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
- **Android:** JDK 17, Android SDK (`platforms;android-37.0`, `build-tools;36.0.0`, `ndk;30.0.16248370`, `cmake;3.22.1`)

### Linux Desktop
```bash
cargo build --release -p lumen-ffi -p lumen-desktop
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

Optional release signing reads `apps/flutter/android/key.properties` (gitignored) or `LUMEN_KEYSTORE_PATH`, `LUMEN_KEYSTORE_PASSWORD`, `LUMEN_KEY_ALIAS`, and `LUMEN_KEY_PASSWORD`.

### Containers & Packaging
```bash
podman build -f containers/Containerfile.appimage -t lumen-appimage .
./scripts/build-appimage.sh

podman build -f containers/Containerfile.android -t lumen-android .
./scripts/build-apk.sh
```

## Model Licenses

Model weights are **never bundled** in Lumen binaries or this repository. When downloaded in Settings (from Hugging Face, or GitHub for PP-OCRv6), each model remains under its upstream license. EmbeddingGemma 2 uses `Apache-2.0` (its model card asks deployments to follow Google's Gemma Prohibited Use Policy); SigLIP 2, PP-OCRv6, and MobileSAM use `Apache-2.0`; YuNet and SFace use `MIT` / `Apache-2.0`; CLIP ViT-B/32 uses `MIT`.

## License

Inspired by [**ReFra**](https://github.com/IacobIonut01/ReFra) and licensed under **`GPL-3.0-or-later`**. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
