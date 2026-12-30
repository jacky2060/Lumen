# Changelog

All notable changes to Lumen will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.1] - 2026-12-30

### Changed
- Kept the viewer's flat edge-to-edge bottom action bar identical and centered across both images and videos so action buttons never shift horizontally when stepping between media.
- Moved the video scrubber into a slim floating rounded pill (`40px` tall, `maxWidth: 520`, `8px` gap) above the bottom action bar via a shared `VideoTransport` controller, adjusting secondary viewer overlays cleanly above it.

### Fixed
- Fixed fresh-launch Linux (`libmpv`) videos playing back while showing the **Play** icon instead of **Pause** by emitting the initial `playing` state event from `open`.

## [0.5.0] - 2026-12-30

### Added
- Compact Material 3 **`NavigationBar`** (`Photos`, `Library`, `Search`) replacing the floating pill and detached Search FAB on mobile (`< 600px`), styled across Light, Dark, AMOLED, and Material You themes.
- **`InlineHeaderProgress`** swapping in-place inside the **Photos** header slot on compact and medium (`< 840px`) views — zero overlap and zero vertical shift; tapping opens a detail sheet with a full-width **Stop** / **Stopping…** button.
- Tappable circular progress ring at the bottom of the collapsed tablet rail (`600–839px`) opening the same progress detail / **Stop** sheet from any tab.
- Auto-dismiss timeouts on non-progress popups (`4s` toast, `6s` action toast, `8s` error; sticky messages opt out) and horizontal swipe-to-dismiss (`Dismissible`).

### Changed
- Moved toast and error banners into a non-shifting top overlay (`Positioned`) so page content never jumps when popups appear or disappear.
- Flattened image viewer top bar, bottom action bar, and video scrubber edge-to-edge behind system bars with `1px` inner hairline dividers and `SafeArea` inside each bar; flattened secondary info/heatmap/feedback overlays.
- Replaced `LibraryView`'s fixed-aspect `GridView.count` shortcut tiles with a `LayoutBuilder` using actual content-pane width (`2` cols `< 720px`, `4` cols `>= 720px`) and `IntrinsicHeight` rows (`minHeight: 108`), unified `12px` padding, and top-anchored title baselines so **Smart Index** never clips `Faces`/`OCR` or balloons into empty squares.
- Unified the expanded desktop header title from **Timeline** to **Photos**, matching the rail item and mobile view.

## [0.4.4] - 2026-12-30

### Added
- Batched SigLIP 2 text encoding (`EmbeddingEngine::embed_text_batch`, `MAX_BATCH = 16` with graceful `B=1` fallback) shared by `SigLIP 2 Fast (patch32-256)` and `SigLIP 2 (NaFlex)` to amortize text-tower weight reads during category anchor building.
- Incremental per-category checkpointing (`CategoryAnchors::bank_complete` + `load_partial_from_file`) so interrupted anchor builds resume where they left off instead of restarting from scratch.
- Immediate `Stopping…` UI state across the progress banner and Library Smart Index tile when tapping **Stop**, plus a double-tap guard (`_rescorePending`) and disabling **Rescore All** while any scan/indexing job is active.

### Changed
- Category rescoring (`build_or_resume_category_anchors`, `rescore_categories_with_anchors_ext`) now emits exact `done/total` progress updates and checks cancellation between every prompt batch and category.
- Switched `LumenStore::replace_category_scores()` to `tx.prepare_cached(...)` for faster bulk category writes on large libraries.
- Upgraded scan/verify/watcher cancellation flags from `Ordering::Relaxed` to `Release`/`Acquire`.

### Fixed
- Fixed `run_embed_phase()` launching a multi-minute un-cancellable `Categorizing` pass even after tapping **Stop** during indexing.
- Fixed manual **Rescore All** bypassing `scan_running`, `scan_cancel`, and `ScanProgress`, which allowed multiple parallel rescores with no progress bar.

## [0.4.3] - 2026-12-29

### Fixed
- Fixed host `ffmpeg`/`ffprobe`/`xdg-open` failing inside the Linux AppImage due to inherited `LD_LIBRARY_PATH` hijacking Lumen's bundled minimal playback-only `libav*.so*` (e.g. `Requested output format 'image2pipe' is not known`). `build-appimage.sh` now saves `LUMEN_ORIG_LD_LIBRARY_PATH`, and `lumen_media::host_command()` restores it or strips `$APPDIR`-prefixed entries for `probe_video`, `extract_video_poster`, `extract_video_frames`, HEIC/RAW `ffmpeg` fallback, and Linux `xdg-open`.
- Surfaced `ffmpeg` stderr/exit status in `extract_video_frames()` when zero frames are extracted instead of returning an opaque `"no video frames extracted"` error.

## [0.4.2] - 2026-12-29

### Added
- **`pplx-embed-v2-late-0.6b` (GGUF / Vulkan)** late-interaction search engine (`pplx-embed-v2-late-0.6b-gguf`, `engine_index = 8`, MIT): compact `~652 MB` multilingual multi-vector model (`128`-d per patch, `Q8_0` + `mmproj-Q8_0`, `[D] ` / `[Q] ` prefixes) with match heatmaps and shared **Image tokens** budget selector (`256`–`1024`).
- `128`-d rotation matrix and zero-pad patch heatmap support (`rotation_matrix_128`, `rotation_matrix_for_dim`, `compute_patch_heatmap_with_pad`, `MultiVectorEmbeddingEngine::query_pad_tokens`) preserving bit-exact `320`-d `ColQwen3.5` indexes and heatmaps.
- **`SigLIP 2 Fast (patch32-256)`** search engine (`siglip2-patch32-256-w8a8`, `engine_index = 9`, Apache-2.0): SmoothQuant static W8A8 build (`~396 MB`, `768`-d, `supports_video: true`) from `raonigabriel/siglip2-base-patch32-256-static-w8a8` with fixed `256×256` bilinear CHW preprocessing — ~21× faster than `NaFlex` on mobile CPUs (`190 ms` vs `4,061 ms` on Snapdragon 680) and stronger retrieval on both English and multilingual queries.
- Ignored smoke tests: `smoke_pplx_late_gguf_parity` (`lumen-ml-llama`) and `smoke_siglip2_patch32_w8a8` (`lumen-ml-ort`).

### Changed
- Renamed existing `siglip2-naflex-base-int8` card to **`SigLIP 2 (NaFlex)`** with clearer descriptions distinguishing it (optional and slow, aspect-preserving) from **`SigLIP 2 Fast (patch32-256)`** (modern, better CLIP alternative).
- Pointed the onboarding `SigLIP 2` chip to `siglip2-patch32-256-w8a8`.
- Hid the Android `WebGPU (Experimental)` chip for `pplx-embed-v2-late-0.6b` alongside other GGUF engines.

## [0.4.1] - 2026-12-28

### Added
- Native single-pass multi-frame video embedding for **EmbeddingGemma 2 (GGUF / Vulkan)** via `libmtmd` (`lumen_llama_embed_images_rgb`), encoding all extracted frames jointly with cross-frame attention (`<bos> (<|image> <frame> <image|>)+ <eos>`), uniform-shape `mtmd_batch_encode` vision batching with sequential fallback, and automatic multi-window splitting when frame counts exceed `n_ubatch`.

### Changed
- Set `EmbeddingGemma 2 (GGUF / Vulkan)` context to `n_ctx = n_batch = n_ubatch = 4096` (default `280` tokens/frame) across all platforms so 12-frame videos fit in a single non-causal decode pass (`3,386` tokens).
- Prebuilt `llama.cpp` inside both CI/Release containers (`Containerfile.appimage` and `Containerfile.android`) with a `LLAMA_CPP_PREBUILT_DIR` fast path in `build.rs` and `commit.txt`/`target.txt` safety guards; moved `ci.yml`'s `android-build` job onto `Containerfile.android`.

### Fixed
- Fixed Release CI (`release.yml`): added `submodules: recursive` to both `appimage` and `apk` checkout steps, installed `libvulkan-dev` and `glslc` in `Containerfile.android`, copied `libllama*.so`/`libmtmd*.so`/`libggml*.so`/`libc++_shared.so` into `jniLibs` in `scripts/build-apk.sh`, aligned `ci.yml` container tag hash length to 12 chars, and added a fast-fail `CMakeLists.txt` check in `build.rs`.

## [0.4.0] - 2026-12-28

### Added
- **`llama.cpp` backend (`crates/lumen-ml-llama`)** with dynamic Vulkan and multi-variant CPU backends (`BUILD_SHARED_LIBS`, `GGML_BACKEND_DL`, `GGML_CPU_ALL_VARIANTS`, `GGML_VULKAN`, `GGML_NATIVE=OFF`) for Linux and Android, supporting:
  - **EmbeddingGemma 2 (GGUF / Vulkan)** (`UD-Q5_K_XL` + `mmproj-Q8_0`, default revision `eg2-gguf-v2`).
  - **ColQwen3.5 4.5B (GGUF / Vulkan)** (`q4_k_m-headbf16` + `mmproj-q8_0`) with Flash Attention and selectable image token budget (`256` / `384` / `512` / `768` / `1024`, default `384`).
  - **d1-Omni-2B Search Verifier (GGUF / Vulkan)** (`Q4_K_M` + `mmproj-Q8_0`) with calibrated `noul` scoring.
- Pure-Rust lossless GGUF audio-encoder stripping on download and import for vision-only `mmproj` files (`crates/lumen-ml-ort/src/gguf_strip.rs`), removing unused audio tensors to shrink `EmbeddingGemma 2` and `d1-Omni-2B` installs substantially.
- **Clear Embeddings** option under **Settings → Smart Search** (with indexed count readout and confirmation dialog) to clear stored search vectors and auto category scores for either the current model or all models without affecting photos, albums, favorites, faces, OCR text, manual categories, or exclusions.

### Changed
- Soft-deprecated the desktop ONNX builds (`colqwen3.5-4.5b-v3` and `d1-2b-verifier`) in favor of their GGUF / Vulkan replacements: hidden in Settings unless installed or active, and tagged with a **Deprecated** badge when visible. `EmbeddingGemma 2 (ONNX)` remains supported for Android and older CPUs.
- Displayed actual on-disk installed bytes for model size labels in Settings (reflecting post-strip sizes) and pruned stale model artifacts automatically after downloads/imports.
- Unified `colqwen_engine` and `verifier` caches in `LumenService`, updated Linux CMake bundling to deduplicate `llama.cpp`/`ggml` symlinks, and added `glslc`/`libvulkan-dev`/`libc++_shared.so` support to CI and `Containerfile.appimage`.

### Fixed
- Fixed a 1-character SHA-256 typo for `colqwen3.5-4.5B-v3-q4_k_m-headbf16.gguf` in `models-manifest.json`.
- Pinned CPU-only `llama.cpp` loads to CPU devices, added automatic GPU→CPU fallback for both model and `mmproj` (e.g. on GPUs lacking `VK_KHR_16bit_storage` such as Adreno 610), reported actual fallback EP via `lumen_llama_used_gpu`, added Android direct soname backend loading fallback, and routed `WARN`/`ERROR` logs to Android logcat (`LumenLlama`) without `GGML_LOG_LEVEL_CONT` progress-dot spam.
- Hidden the `WebGPU (Experimental)` chip on Android when a GGUF search engine is selected.

## [0.3.3] - 2026-12-28

### Added
- Search **"Load more"** / **"Show less relevant"** button backed by a session-cached ranked result pool, allowing instant pagination past the initial cutoff and `default_threshold` (or into the next `Verify (d1)` candidate batch) without re-embedding queries.
- Offset-based timeline pagination so large libraries load incrementally as you scroll instead of eagerly fetching up to 100,000 rows in the background.
- Modular desktop platform layer across Rust (`desktop_platform/{mod,linux,macos,windows}.rs`) and Flutter (`services/platform/`), plus shared Dart constants (`config/constants.dart`) and optional `intra_op_threads` config override.

### Changed
- Pinned ReFra OCR model URLs to an immutable commit hash and moved `is_desktop_heavy`, `unrolled_pad_len`, and `decoder_file` metadata into `models-manifest.json`.
- Added HTTP `Range` resume with retries and timeouts to model downloads, timeouts to handover HTTP calls, and wall-clock timeouts with pipe-drain threads to external `ffmpeg`/`ffprobe` and image decode subprocesses.
- Switched ColQwen3.5 indexing to cursor-paginated batches (`256`) and wired adaptive `plan_ocr_tiles` (overview + up to 4 fine tiles with IoU/text deduplication) into OCR scanning.
- Enforced `default_threshold` when `Verify (d1)` is off, routed ColQwen3.5 through unified `fuse_hybrid_rrf`, computed dHash thumbnails on demand for near-duplicate checks, and updated CI to hash-resolve the AppImage container with `:latest` fallback and globbed NDK `llvm-nm`.

### Fixed
- Escaped SQL `LIKE` wildcards in metadata/camera search and pre-filtered semantic candidates before truncation so selective filters preserve matching results.
- Narrowed `is_fatal_inference_error` to avoid aborting scans on transient backend error strings.
- Prevented `remove_watched_dir` from deleting database rows if an active scan fails to stop within the timeout.
- Improved proportional OCR word splitting for narrow/wide Latin, combining marks, and space-less CJK/Thai/Lao/Khmer scripts; skipped English prompt templates for non-ASCII custom category terms.
- Added video poster frame fallback for `d1` verification and thumbnail `errorBuilder` handling in Search list view.

## [0.3.2] - 2026-12-28

### Changed
- Load a single ColQwen3.5 backbone session on the configured execution provider instead of duplicate CPU and GPU copies, cutting memory usage by ~2.08 GB, speeding up model load, and avoiding forcing ColQwen queries onto CPU.
- Run SigLIP 2 in hybrid mode by default, executing the text encoder on WebGPU while keeping the vision encoder on CPU (which uses antialiased resize not supported by ONNX Runtime WebGPU).
- Size ONNX Runtime CPU threads by physical core count rather than logical threads, avoiding Hyper-Threading oversubscription on CPUs such as 6c/12t.

### Fixed
- Probe WebGPU `shader-f16` support automatically and fall back gracefully on GPUs without `f16` shaders: `d1-2B` runs its vision encoder on CPU with the decoder on GPU, and ColQwen3.5 falls back to CPU instead of crashing.

### Performance
- Batch PP-OCRv6 line orientation classification and width-grouped text recognition instead of running one line crop at a time.

### Known Limitations
- Prebuilt Linux `ort-sys` (`1.31.0+webgpu`) binaries require BMI2 / Haswell+ CPUs (`mulx`) and will not launch on older CPUs such as Ivy Bridge-E.

## [0.3.1] - 2026-12-28

### Performance
- Use the unrolled-13 ColQwen3.5 backbone graph on WebGPU when available, eliminating `Scan` loop host-GPU synchronization overhead during image indexing.

## [0.3.0] - 2026-12-28

### Added
- Opt-in ColQwen3.5 late-interaction visual search with match heatmaps in the viewer.
- Opt-in streaming `d1-2B` search verifier with a toggleable `Verify (d1)` chip in Smart Search.

### Changed
- Improved ColQwen3.5 match heatmap rendering and persisted category anchor caches across sessions.
- Simplified and updated the README.

### Fixed
- Support importing local model bundles whose ONNX files live inside a nested `onnx/` subdirectory (fixes `d1-2B` offline import).
- Cleaned up the `Verify (d1)` filter chip styling in Smart Search.

## [0.2.6] - 2026-12-26

### Added
- Calibrated bank-subtracted scoring for smart categories to improve relevance and reduce false matches.

### Fixed
- Use the correct fixed 640×640 YuNet detector input size for the High Accuracy face tier (recognition accuracy still comes from the FP32 SFace embedder).

## [0.2.5] - 2026-12-26

### Fixed
- Eliminated near-duplicate false positives using model-calibrated similarity thresholds and 64-bit thumbnail dHash verification.
- Fixed near-duplicate caching, missing thumbnail previews, and missing image dimension metadata.

## [0.2.4] - 2026-12-26

### Changed
- Sort Categories by date.
- Upgraded the Library Smart Index tile and Stop button presentation.

### Fixed
- Reset the Timeline filter when navigating back.

## [0.2.3] - 2026-12-26

### Added
- AppImage zsync update metadata for automatic updates via Gear Lever.

## [0.2.2] - 2026-12-26

### Added
- Undo support after merging face groups.
- Copy video files directly to the clipboard from the viewer and multi-selection bar.

### Changed
- Tightened face clustering thresholds to reduce incorrect groupings.
- Removed the pause delay when canceling background indexing.

## [0.2.1] - 2026-12-26

### Fixed
- Fixed video replay, Linux animated GIF playback, viewer keyboard focus handling, and `libmpv` playback switching.

## [0.2.0] - 2026-12-26

### Added
- Timeline column zoom control and multi-selection with a batch action bar.
- ReFra-style face group merging and a possible duplicate people review flow.
- Expanded regression tests across Flutter widgets and Rust crates.

### Changed
- Updated Rust dependencies, Flutter packages, and codegen dev tooling.

### Fixed
- Resolved code review and audit issues across face clustering, OCR word splitting, thumbnail handling, file operations, and Android/desktop platform integration.
- Improved model-not-installed messages, search result thumbnails, and cleanup of stale deleted items.

## [0.1.5] - 2026-12-26

### Changed
- Adjusted mobile grid density presets to 5 / 4 / 3 columns.
- Raised the consecutive indexing failure limit to 20 so occasional unreadable files do not stop a scan early.

### Fixed
- Fixed Timeline header layout and grid densities on narrow desktop windows.
- Fixed an infinite loop when encountering unreadable videos and capped CLIP video frame extraction to 1 frame.

## [0.1.4] - 2026-12-26

### Changed
- Exposed the Android WebGPU execution provider selector in Settings.
- Switched CI Linux builds and Rust tests to a prebuilt GHCR container and removed slow Android SDK caching.

## [0.1.3] - 2026-12-26

### Added
- Opt-in experimental WebGPU execution provider on Android (default remains Auto/XNNPACK).

### Changed
- Store Android ML models in `no_backup/models` instead of `cacheDir` so the OS does not evict downloaded models.

### Fixed
- Serialized SQLite WAL migration and added busy-error retries when opening the database concurrently.

## [0.1.2] - 2026-12-26

### Fixed
- Disabled WebGPU on Android by default for stability.
- Fixed the Android "Grant Media Access" permission flow.

## [0.1.1] - 2026-12-25

### Fixed
- Fixed a fresh-install SQLite initialization race, initial Albums refresh, and face cover cache collisions.

### Changed
- Updated README screenshots with Timeline and Smart Search previews.

## [0.1.0] - 2026-12-25

### Added
- Initial public release of Lumen, a local-first AI photo and video gallery for **Linux (`x86_64` AppImage)** and **Android (`arm64-v8a` APK)** built with Rust (ONNX Runtime) and Flutter (Material 3).
- Full-library Timeline with fast metadata discovery, viewport-prioritized thumbnails, and adaptive grid density controls.
- On-device semantic Smart Search (**EmbeddingGemma 2**, **SigLIP 2**, and **CLIP ViT-B/32 INT8**) fused with local **PP-OCRv6** text search via SQLite FTS5 and Reciprocal Rank Fusion.
- Directory-based **Albums**, smart and custom prompt **Categories** (with exclude support), and **People** face detection/grouping (YuNet + SFace) with high-resolution face covers and rename support.
- Background exact (SHA-256) and near-duplicate (cosine similarity) detection.
- Smart startup scanning with toggleable `Embeddings`, `Faces`, and `OCR` pipelines, plus optional ReFra Handover sync.
- Immersive media viewer with full-screen chrome toggle, focal double-tap and one-handed drag zoom, pinch/pan, pull-down dismiss, 90° rotation, Copy Image, Share, Move to Trash, and live QR/barcode scanning.
- Native video playback via direct **`libmpv` (VAAPI)** on Linux and **Media3 ExoPlayer** on Android, plus animated GIF/WebP playback with grid badges.
- First-setup welcome guide, adaptive Material 3 theming (System / Dark / Light / AMOLED and Android 12+ dynamic colors), offline model import, and Settings GitHub support link.
- Headless `lumen` CLI covering scanning, search, duplicates, model management, indexing, albums, people, categories, QR scanning, favorites, stats, watching, handover testing, and benchmarks.
- Linux AppImage bundling minimal `libmpv` + `FFmpeg` plus `libjpeg`, `libbz2`, and `liblcms2` for Fedora/Arch compatibility.
- Pruning of removed folders, deleted MediaStore assets, and orphan face entries.

[Unreleased]: https://github.com/jacky2060/Lumen/compare/v0.3.2...HEAD
[0.3.2]: https://github.com/jacky2060/Lumen/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/jacky2060/Lumen/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/jacky2060/Lumen/compare/v0.2.6...v0.3.0
[0.2.6]: https://github.com/jacky2060/Lumen/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/jacky2060/Lumen/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/jacky2060/Lumen/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/jacky2060/Lumen/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/jacky2060/Lumen/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/jacky2060/Lumen/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/jacky2060/Lumen/compare/v0.1.5...v0.2.0
[0.1.5]: https://github.com/jacky2060/Lumen/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/jacky2060/Lumen/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/jacky2060/Lumen/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/jacky2060/Lumen/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/jacky2060/Lumen/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/jacky2060/Lumen/releases/tag/v0.1.0
