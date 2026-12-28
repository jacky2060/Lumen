#ifndef LUMEN_LLAMA_SHIM_H
#define LUMEN_LLAMA_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lumen_llama_engine lumen_llama_engine;

typedef struct {
    const char * model_path;
    const char * mmproj_path;      /* nullable for text-only */
    int32_t n_gpu_layers;          /* 99 for Vulkan/Metal, 0 for CPU */
    int32_t n_ctx;                 /* e.g. 2048 or 4096 */
    int32_t n_batch;               /* e.g. 2048 */
    int32_t n_ubatch;              /* e.g. 2048 */
    int32_t n_threads;             /* physical core count */
    int32_t flash_attn;            /* 1 = on, 0 = off, -1 = auto */
    int32_t embeddings;            /* 1 for EG2 / ColQwen3.5, 0 for d1-Omni-2B */
    int32_t pooling_type;          /* 0 = NONE, 1 = MEAN, -1 = model default */
    int32_t image_max_tokens;      /* e.g. 384 / 768 (0 = model default) */
    int32_t image_min_tokens;      /* 0 = model default */
    int32_t mmproj_use_gpu;        /* 1 = GPU, 0 = CPU */
} lumen_llama_params;

typedef struct {
    float * data;                  /* caller frees via lumen_llama_free_emb */
    int32_t n_tokens;              /* 1 for MEAN-pooled, seq_len for NONE */
    int32_t n_embd_out;            /* 768 (EG2) or 320 (ColQwen3.5) */
    int32_t vis_start;             /* index of first image token (-1 if text-only) */
    int32_t vis_count;             /* number of image tokens (0 if text-only) */
    int32_t grid_w;                /* exact patch grid width from mtmd (0 if text-only) */
    int32_t grid_h;                /* exact patch grid height from mtmd (0 if text-only) */
} lumen_llama_emb_result;

typedef struct {
    float p_noul;                  /* calibrated P(true) in [0, 1] */
    float logit_yes;
    float logit_no;
    float temperature;
} lumen_llama_d1_result;

void lumen_llama_backend_init(void);
int32_t lumen_llama_has_gpu(void);

lumen_llama_engine * lumen_llama_load(
    const lumen_llama_params * params,
    char * err,
    size_t err_len);

void lumen_llama_free(lumen_llama_engine * eng);

typedef struct {
    const uint8_t * rgb;
    uint32_t width;
    uint32_t height;
} lumen_llama_rgb_image;

int32_t lumen_llama_embd_out(const lumen_llama_engine * eng);
int32_t lumen_llama_pooling_type(const lumen_llama_engine * eng);
int32_t lumen_llama_used_gpu(const lumen_llama_engine * eng);
int32_t lumen_llama_n_ubatch(const lumen_llama_engine * eng);

/* Embeds text (returns 0 on success, non-zero on error). */
int32_t lumen_llama_embed_text(
    lumen_llama_engine * eng,
    const char * text,
    lumen_llama_emb_result * out,
    char * err,
    size_t err_len);

/* Embeds a single RGB image wrapped in `prefix + "<__media__>" + suffix` using a single-pass
   llama_batch_ext decode (preserving bidirectional attention across prefix/image/suffix). */
int32_t lumen_llama_embed_image_rgb(
    lumen_llama_engine * eng,
    const char * prefix,
    const char * suffix,
    const uint8_t * rgb,
    uint32_t width,
    uint32_t height,
    lumen_llama_emb_result * out,
    char * err,
    size_t err_len);

/* Embeds one or more RGB images/video frames in a single multimodal sequence wrapped in
   `prefix + ("<__media__>" * n_images) + suffix` (no text timestamps).
   Returns 0 on success, -10 if total_tokens exceeds n_ctx/n_batch/n_ubatch (caller can split
   into smaller windows), or another non-zero code on error. */
int32_t lumen_llama_embed_images_rgb(
    lumen_llama_engine * eng,
    const char * prefix,
    const char * suffix,
    const lumen_llama_rgb_image * images,
    size_t n_images,
    int32_t is_video,
    lumen_llama_emb_result * out,
    char * err,
    size_t err_len);

/* Verifies a candidate RGB image against a search query using lfm3-d1-omni's calibrated
   systemone noul prompt and temperature metadata. */
int32_t lumen_llama_verify_lfm3_d1_rgb(
    lumen_llama_engine * eng,
    const char * query,
    const uint8_t * rgb,
    uint32_t width,
    uint32_t height,
    lumen_llama_d1_result * out,
    char * err,
    size_t err_len);

void lumen_llama_free_emb(lumen_llama_emb_result * out);

#ifdef __cplusplus
}
#endif

#endif /* LUMEN_LLAMA_SHIM_H */
