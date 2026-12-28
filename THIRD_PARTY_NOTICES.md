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
| `ring` | `0.17.14` (Rust) | `Apache-2.0 AND ISC` | TLS cryptography (`LICENSE` also references `src/polyfill/once_cell/LICENSE-{APACHE,MIT}` for `once_cell` code) |
| `unicode-ident` | Various (Rust) | `(MIT OR Apache-2.0) AND Unicode-3.0` | Unicode identifier tables |
| `icu_*` | Various (Rust) | `Unicode-3.0` | Unicode / ICU4X tables |
| `onnxruntime` | `1.31.0` (Linux / Android) | `MIT` | Microsoft ONNX Runtime |
| `llama.cpp` / `ggml` / `mtmd` | `fb64e154a` (`b13759`, Linux / Android) | `MIT` | Dynamic Vulkan + CPU ISA backend plugins (`third_party/llama.cpp`) |
| `libwebgpu_dawn.so` | Bundled on Linux | `BSD-3-Clause` | Google Dawn WebGPU runtime (certain bundled third-party components, such as Khronos headers, are `Apache-2.0`) |
| `libdav1d` | System / AppImage | `BSD-2-Clause` | VideoLAN AV1 decoder |
| `libplacebo` | `6.338.2` (System / AppImage) | `LGPL-2.1-or-later` | Required by `libmpv 0.39.0`; compatible with `GPL-3.0-or-later` |
| `libass` | System / AppImage | `ISC` | Mandatory subtitle/OSD dependency of `libmpv 0.39.0` |
| `androidx.media3:media3-exoplayer` | `1.5.1` (Android) | `Apache-2.0` | Android video playback |
| `androidx.core:core-ktx` | `1.15.0` (Android) | `Apache-2.0` | AndroidX core helpers |
| `FFmpeg` | `7.1` (AppImage build) | `GPL-3.0-or-later` | Built with `--enable-gpl --enable-version3 --disable-nonfree --enable-libdav1d --enable-vaapi` |
| `libmpv` | `0.39.0` (Linux / AppImage) | `GPL-2.0-or-later` | Built with `-Dgpl=true` (upgraded to `GPL-3.0-or-later` in combined distribution; upstream `mpv` also includes code under `LGPL-2.1-or-later`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, and `MIT`) |

## Corresponding Source Offer (GPLv3 §6)

When distributed as binary AppImages or APKs, the exact source code, `Containerfile.appimage`, `Containerfile.android`, and build scripts used to compile Lumen (including upstream **FFmpeg 7.1** and **libmpv 0.39.0** configuration flags) are available in this repository.

## Optional Runtime ML Models

ML model weights are **never bundled** in Lumen binaries or this repository. Users may optionally download them at runtime from **Hugging Face** (or **GitHub** for PP-OCRv6 ONNX weights). Each downloaded model remains subject to its own upstream license terms, notably:

- **EmbeddingGemma 2:** `Apache-2.0` (ungated open weights; its model card separately asks deployments to follow Google's **Gemma Prohibited Use Policy**)
- **SigLIP 2 NaFlex INT8:** `Apache-2.0`
- **SigLIP 2 Fast (patch32-256) W8A8:** `Apache-2.0` (`raonigabriel/siglip2-base-patch32-256-static-w8a8`, quantized from `google/siglip2-base-patch32-256`)
- **CLIP ViT-B/32 INT8:** `MIT`
- **YuNet / SFace:** `MIT` / `Apache-2.0`
- **PP-OCRv6:** `Apache-2.0`
- **MobileSAM:** `Apache-2.0`
- **ColQwen3.5-4.5B-v3-ONNX (Desktop / High-RAM):** `Apache-2.0` (derived from `athrael-soju/colqwen3.5-4.5B-v3` and `Qwen/Qwen3.5-4B`)
- **ColQwen3.5-4.5B-v3-GGUF (Desktop / High-RAM):** `Apache-2.0` (`jacky2060/colqwen3.5-4.5B-v3-GGUF`, derived from `athrael-soju/colqwen3.5-4.5B-v3` and `Qwen/Qwen3.5-4B`)
- **pplx-embed-v2-late-0.6b (GGUF):** `MIT` (`bigdawg003/pplx-embed-v2-late-0.6b-GGUF`, converted from `perplexity-ai/pplx-embed-v2-late-0.6b`)
- **EmbeddingGemma 2 GGUF:** `Apache-2.0` (`unsloth/embeddinggemma-2-GGUF`; unused audio encoder stripped locally on install)
- **LiquidAI/d1-2B-ONNX & d1-Omni-2B-GGUF (Desktop / High-RAM):** `LFM Open License v1.0` (royalty-free under $10M USD annual commercial revenue; non-profits exempt for non-commercial/research use; unused audio encoder stripped locally on install for GGUF)
