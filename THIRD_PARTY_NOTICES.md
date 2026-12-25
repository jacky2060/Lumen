# Third-Party Notices

Lumen is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**; see [LICENSE](LICENSE).

This file summarizes notable third-party components, ported code, and bundled native libraries used by Lumen. All Rust (`Cargo.lock`), Dart/Flutter (`apps/flutter/pubspec.lock`), and Android Gradle dependencies were audited for compatibility with `GPL-3.0-or-later`.

## Ported Code (Apache-2.0)

Portions of the following files were adapted from **ReFra 6.0.0** (licensed under the **Apache License 2.0**, no `NOTICE` file):

- `crates/lumen-ml-preprocess/src/ocr.rs` — OCR tile planning adapted from `OcrTilePlanner.kt`
- `crates/lumen-indexer/src/face_clusterer.rs` — Face clustering logic adapted from `FaceClusterer.kt`
- `crates/lumen-indexer/src/handover.rs` — Handover golden test vector

## Notable Runtime Dependencies

| Component | Version / Source | License | Notes |
| --- | --- | --- | --- |
| `allo-isolate` | `0.1.27` (Rust) | `Apache-2.0` | Verified via crate `LICENSE` file |
| `rxing` | `0.9.4` (Rust) | `Apache-2.0` | QR / barcode decoding |
| `tokenizers` | `0.22.2` (Rust) | `Apache-2.0` | Text tokenization |
| `mp4parse` | `0.17.0` (Rust, Linux) | `MPL-2.0` | No Exhibit B; compatible with GPLv3+ per MPL-2.0 §3.3 |
| `option-ext` | `0.2.0` (Rust) | `MPL-2.0` | No Exhibit B; compatible with GPLv3+ per MPL-2.0 §3.3 |
| `dbus` | `0.7.15` (Dart) | `MPL-2.0` | Transitive via `file_picker`; no Exhibit B |
| `webpki-roots` | `1.0.12` (Rust) | `CDLA-Permissive-2.0` | Mozilla root certificate bundle |
| `ring` | `0.17.14` (Rust) | `Apache-2.0 AND ISC` | TLS cryptography |
| `unicode-ident` / `icu_*` | Various (Rust) | `Unicode-3.0` | Unicode tables |
| `onnxruntime` | `1.31.0` (Linux / Android) | `MIT` | Microsoft ONNX Runtime |
| `libwebgpu_dawn.so` | Bundled on Linux | `BSD-3-Clause` / `Apache-2.0` | Google Dawn WebGPU runtime |
| `libdav1d` | System / AppImage | `BSD-2-Clause` | VideoLAN AV1 decoder |
| `androidx.media3:media3-exoplayer` | `1.5.1` (Android) | `Apache-2.0` | Android video playback |
| `androidx.core:core-ktx` | `1.15.0` (Android) | `Apache-2.0` | AndroidX core helpers |
| `FFmpeg` | `7.1` (AppImage build) | `GPL-3.0-or-later` | Built with `--enable-gpl --enable-version3 --disable-nonfree --enable-libdav1d --enable-vaapi` |
| `libmpv` | `0.39.0` (Linux / AppImage) | `GPL-2.0-or-later` | Built with `-Dgpl=true` (upgraded to `GPL-3.0-or-later` in combined distribution) |

## Corresponding Source Offer (GPLv3 §6)

When distributed as binary AppImages or APKs, the exact source code, `Containerfile.appimage`, `Containerfile.android`, and build scripts used to compile Lumen (including upstream **FFmpeg 7.1** and **libmpv 0.39.0** configuration flags) are available in this repository.

## Optional Runtime ML Models

ML model weights are **never bundled** in Lumen binaries or this repository. Users may optionally download them at runtime from **Hugging Face** (or **GitHub** for PP-OCRv6 ONNX weights). Each downloaded model remains subject to its own upstream license terms, notably:

- **EmbeddingGemma 2:** Google Gemma Terms of Use (must remain unbundled)
- **SigLIP 2 NaFlex INT8:** `Apache-2.0`
- **CLIP ViT-B/32 INT8:** `MIT`
- **YuNet / SFace:** `MIT` / `Apache-2.0`
- **PP-OCRv6:** `Apache-2.0`
- **MobileSAM:** `Apache-2.0`
