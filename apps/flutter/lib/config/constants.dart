/// Shared Dart-side constants kept aligned with the Rust backend.
const String kRepoUrl = 'https://github.com/jacky2060/Lumen';

const int kGridThumbEdge = 256;
const int kTimelinePageSize = 600;

// Search engine indices (matches crates/lumen-service/src/helpers.rs:engine_to_idx)
const int kEngineEmbeddingGemma2 = 2;
const int kEngineClipVitB32 = 3;
const int kEngineSiglip2Naflex = 4;
const int kEngineColQwen35 = 5;
const int kEngineEmbeddingGemma2Gguf = 6;
const int kEngineColQwen35Gguf = 7;
const int kEnginePplxEmbedV2LateGguf = 8;
const int kEngineSiglip2Patch32W8A8 = 9;

// Late-interaction GGUF --image-max-tokens selector options (ColQwen3.5 & pplx-embed-v2-late)
const List<int> kColQwenTokenOptions = [256, 384, 512, 768, 1024];

// Execution preference indices (matches crates/lumen-service/src/helpers.rs:ep_to_idx)
const int kEpAutoOrGpu = 0;
const int kEpCpuOnly = 1;
const int kEpAndroidWebGpu = 2;

// d1-2B verifier threshold bounds (matches crates/lumen-service/src/lib.rs)
const double kD1ThresholdMin = 0.05;
const double kD1ThresholdMax = 0.95;
const int kD1ThresholdDivisions = 18;
