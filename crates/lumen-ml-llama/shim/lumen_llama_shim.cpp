#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#endif
#if defined(__ANDROID__)
#include <android/log.h>
#endif

#include "lumen_llama_shim.h"

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

static const char * LUMEN_MEDIA_MARKER = "<__media__>";

void set_err(char * err, size_t err_len, const char * fmt, ...) {
    if (!err || err_len == 0) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(err, err_len, fmt, args);
    va_end(args);
    err[err_len - 1] = '\0';
}

std::string meta_str(const llama_model * model, const char * key) {
    char buf[256];
    const int32_t n = llama_model_meta_val_str(model, key, buf, sizeof(buf));
    return n < 0 ? std::string() : std::string(buf);
}

std::vector<llama_token> tokenize_str(
    const llama_vocab * vocab,
    const std::string & text,
    bool add_special,
    bool parse_special) {
    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    if (cap < 32) cap = 32;
    std::vector<llama_token> out(cap);
    int32_t n = llama_tokenize(
        vocab,
        text.data(),
        static_cast<int32_t>(text.size()),
        out.data(),
        cap,
        add_special,
        parse_special);
    if (n < 0) {
        out.resize(-n);
        n = llama_tokenize(
            vocab,
            text.data(),
            static_cast<int32_t>(text.size()),
            out.data(),
            static_cast<int32_t>(out.size()),
            add_special,
            parse_special);
    }
    if (n < 0) {
        return {};
    }
    out.resize(n);
    return out;
}

std::vector<llama_token> collect_single_tokens(
    const llama_vocab * vocab,
    std::initializer_list<const char *> forms) {
    std::vector<llama_token> out;
    for (const char * form : forms) {
        auto toks = tokenize_str(vocab, form, false, false);
        if (toks.size() == 1 && std::find(out.begin(), out.end(), toks[0]) == out.end()) {
            out.push_back(toks[0]);
        }
    }
    return out;
}

thread_local std::string g_last_error;

void clear_last_error() {
    g_last_error.clear();
}

void quiet_log_cb(enum ggml_log_level level, const char * text, void *) {
    if (!text) return;
#if defined(__ANDROID__)
    if (level == GGML_LOG_LEVEL_ERROR) {
        __android_log_write(ANDROID_LOG_ERROR, "LumenLlama", text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        __android_log_write(ANDROID_LOG_WARN, "LumenLlama", text);
    }
#endif
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
        if (g_last_error.size() < 384) {
            if (!g_last_error.empty() && g_last_error.back() != ' ' && g_last_error.back() != '\n') {
                g_last_error.push_back(' ');
            }
            g_last_error.append(text);
            while (!g_last_error.empty() && (g_last_error.back() == '\n' || g_last_error.back() == '\r')) {
                g_last_error.pop_back();
            }
        }
    }
}

struct scoped_chunks {
    mtmd_input_chunks * ptr = nullptr;
    ~scoped_chunks() {
        if (ptr) mtmd_input_chunks_free(ptr);
    }
};

struct scoped_bitmap {
    mtmd_bitmap * ptr = nullptr;
    ~scoped_bitmap() {
        if (ptr) mtmd_bitmap_free(ptr);
    }
};

struct scoped_batch_ext {
    llama_batch_ext * ptr = nullptr;
    ~scoped_batch_ext() {
        if (ptr) llama_batch_ext_free(ptr);
    }
};

struct scoped_mtmd_batch {
    mtmd_batch * ptr = nullptr;
    ~scoped_mtmd_batch() {
        if (ptr) mtmd_batch_free(ptr);
    }
};

} // namespace

struct lumen_llama_engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    mtmd_context * mtmd = nullptr;
    int32_t n_embd_inp = 0;
    int32_t n_embd_out = 0;
    int32_t pooling = 0;
    bool embeddings = false;
    bool use_mrope = false;
    bool used_gpu = false;
    float d1_temp_noul = 3.3829832077026367f;
    std::vector<llama_token> d1_yes_tokens;
    std::vector<llama_token> d1_no_tokens;
};

static bool encode_single_image_chunk(
    lumen_llama_engine * eng,
    const mtmd_input_chunk * chunk,
    std::vector<float> & dst,
    char * err,
    size_t err_len) {
    const int32_t enc_rc = mtmd_encode_chunk(eng->mtmd, chunk);
    if (enc_rc != 0) {
        set_err(err, err_len, "mtmd_encode_chunk failed (code %d)", enc_rc);
        return false;
    }
    const mtmd_image_tokens * img_toks = mtmd_input_chunk_get_tokens_image(chunk);
    if (!img_toks) {
        set_err(err, err_len, "mtmd_input_chunk_get_tokens_image returned null");
        return false;
    }
    const size_t n_img = mtmd_image_tokens_get_n_tokens(img_toks);
    const float * raw = mtmd_get_output_embd(eng->mtmd);
    if (!raw || n_img == 0) {
        set_err(err, err_len, "mtmd_get_output_embd returned empty data");
        return false;
    }
    const size_t n_floats = n_img * static_cast<size_t>(eng->n_embd_inp);
    dst.assign(raw, raw + n_floats);
    return true;
}

static bool flush_mtmd_batch(
    lumen_llama_engine * eng,
    mtmd_batch * mbatch,
    std::vector<std::pair<size_t, const mtmd_input_chunk *>> & pending,
    std::vector<std::vector<float>> & encoded_storage,
    char * err,
    size_t err_len) {
    if (pending.empty()) {
        return true;
    }
    const int32_t brc = mtmd_batch_encode(mbatch);
    if (brc == 0) {
        bool ok = true;
        for (const auto & item : pending) {
            const mtmd_image_tokens * img_toks = mtmd_input_chunk_get_tokens_image(item.second);
            const size_t n_img = img_toks ? mtmd_image_tokens_get_n_tokens(img_toks) : 0;
            const float * raw = mtmd_batch_get_output_embd(mbatch, item.second);
            if (!raw || n_img == 0) {
                ok = false;
                break;
            }
            const size_t n_floats = n_img * static_cast<size_t>(eng->n_embd_inp);
            encoded_storage[item.first].assign(raw, raw + n_floats);
        }
        mtmd_batch_clear(mbatch);
        if (ok) {
            pending.clear();
            return true;
        }
    } else {
        mtmd_batch_clear(mbatch);
    }

    // Fallback to sequential encode if batch encode fails for any reason.
    for (const auto & item : pending) {
        if (!encode_single_image_chunk(eng, item.second, encoded_storage[item.first], err, err_len)) {
            return false;
        }
    }
    pending.clear();
    return true;
}

// Returns 0 on success, -10 if total_tokens exceeds n_ctx/n_batch/n_ubatch, or negative on error.
static int32_t build_and_decode_multimodal(
    lumen_llama_engine * eng,
    const std::string & prompt,
    bool add_special,
    const lumen_llama_rgb_image * images,
    size_t n_images,
    bool is_video,
    bool output_all_embd,
    bool output_last_logits,
    int32_t & out_n_tokens,
    int32_t & out_vis_start,
    int32_t & out_vis_count,
    int32_t & out_grid_w,
    int32_t & out_grid_h,
    char * err,
    size_t err_len) {
    if (!eng->mtmd) {
        set_err(err, err_len, "multimodal projector (mmproj) is not loaded");
        return -1;
    }
    if (!images || n_images == 0) {
        set_err(err, err_len, "no images provided to build_and_decode_multimodal");
        return -1;
    }

    std::vector<scoped_bitmap> owned_bmps(n_images);
    std::vector<const mtmd_bitmap *> bmps(n_images, nullptr);
    for (size_t i = 0; i < n_images; ++i) {
        if (!images[i].rgb || images[i].width == 0 || images[i].height == 0) {
            set_err(err, err_len, "invalid image %zu (%ux%u)", i, images[i].width, images[i].height);
            return -1;
        }
        owned_bmps[i].ptr = mtmd_bitmap_init(images[i].width, images[i].height, images[i].rgb);
        if (!owned_bmps[i].ptr) {
            set_err(err, err_len, "mtmd_bitmap_init failed for image %zu (%ux%u)", i, images[i].width, images[i].height);
            return -1;
        }
        if (is_video) {
            mtmd_bitmap_set_is_video(owned_bmps[i].ptr, true);
        }
        bmps[i] = owned_bmps[i].ptr;
    }

    mtmd_input_text inp_text{};
    inp_text.text = prompt.c_str();
    inp_text.text_len = prompt.size();
    inp_text.add_special = add_special;
    inp_text.parse_special = true;

    scoped_chunks chunks;
    chunks.ptr = mtmd_input_chunks_init();
    const int32_t tok_rc = mtmd_tokenize(eng->mtmd, chunks.ptr, &inp_text, bmps.data(), bmps.size());
    if (tok_rc != 0) {
        set_err(err, err_len, "mtmd_tokenize failed (code %d)", tok_rc);
        return -2;
    }

    const size_t n_chunks = mtmd_input_chunks_size(chunks.ptr);
    const llama_pos n_ctx = static_cast<llama_pos>(llama_n_ctx(eng->ctx));
    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(eng->ctx));
    const int32_t n_ubatch = static_cast<int32_t>(llama_n_ubatch(eng->ctx));

    // Pre-check sequence length before running vision encoders.
    int32_t planned_tokens = 0;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.ptr, ci);
        const auto ctype = mtmd_input_chunk_get_type(chunk);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            (void) mtmd_input_chunk_get_tokens_text(chunk, &nt);
            planned_tokens += static_cast<int32_t>(nt);
        } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            planned_tokens += static_cast<int32_t>(mtmd_input_chunk_get_n_tokens(chunk));
        } else {
            set_err(err, err_len, "unsupported mtmd chunk type %d", static_cast<int>(ctype));
            return -2;
        }
    }
    if (planned_tokens <= 0) {
        set_err(err, err_len, "multimodal prompt produced zero tokens");
        return -2;
    }
    // Non-causal embedding models require n_ubatch >= total_tokens in llama.cpp.
    const int32_t max_tokens = eng->embeddings
        ? std::min(static_cast<int32_t>(n_ctx), std::min(n_batch, n_ubatch))
        : std::min(static_cast<int32_t>(n_ctx), n_batch);
    if (planned_tokens > max_tokens) {
        set_err(
            err, err_len,
            "prompt too long (%d tokens; n_ctx=%d, n_batch=%d, n_ubatch=%d)",
            planned_tokens, static_cast<int>(n_ctx), n_batch, n_ubatch);
        return -10;
    }

    // Encode all image chunks (batched for multi-frame inputs, sequential fallback on rc != 0).
    std::vector<std::vector<float>> encoded_storage(n_chunks);
    if (n_images > 1) {
        scoped_mtmd_batch mbatch;
        mbatch.ptr = mtmd_batch_init(eng->mtmd);
        std::vector<std::pair<size_t, const mtmd_input_chunk *>> pending;
        pending.reserve(n_images);
        for (size_t ci = 0; ci < n_chunks; ++ci) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.ptr, ci);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                continue;
            }
            if (!mbatch.ptr) {
                if (!encode_single_image_chunk(eng, chunk, encoded_storage[ci], err, err_len)) {
                    return -2;
                }
                continue;
            }
            const int32_t add_rc = mtmd_batch_add_chunk(mbatch.ptr, chunk);
            if (add_rc == 0) {
                pending.emplace_back(ci, chunk);
            } else if (add_rc == 2) {
                // Batch full — flush pending, then start a new batch with this chunk.
                if (!flush_mtmd_batch(eng, mbatch.ptr, pending, encoded_storage, err, err_len)) {
                    return -2;
                }
                const int32_t retry_rc = mtmd_batch_add_chunk(mbatch.ptr, chunk);
                if (retry_rc == 0) {
                    pending.emplace_back(ci, chunk);
                } else if (!encode_single_image_chunk(eng, chunk, encoded_storage[ci], err, err_len)) {
                    return -2;
                }
            } else {
                // Cannot batch (e.g. differing shape or unsupported encoder) — encode sequentially.
                if (!encode_single_image_chunk(eng, chunk, encoded_storage[ci], err, err_len)) {
                    return -2;
                }
            }
        }
        if (mbatch.ptr && !flush_mtmd_batch(eng, mbatch.ptr, pending, encoded_storage, err, err_len)) {
            return -2;
        }
    } else {
        for (size_t ci = 0; ci < n_chunks; ++ci) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.ptr, ci);
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                if (!encode_single_image_chunk(eng, chunk, encoded_storage[ci], err, err_len)) {
                    return -2;
                }
            }
        }
    }

    llama_memory_clear(llama_get_memory(eng->ctx), true);

    scoped_batch_ext batch;
    batch.ptr = llama_batch_ext_init(eng->ctx);
    if (!batch.ptr) {
        set_err(err, err_len, "llama_batch_ext_init failed");
        return -2;
    }

    const bool mrope = eng->use_mrope;
    llama_pos cur_pos = 0;
    int32_t total_tokens = 0;
    int32_t vis_start = -1;
    int32_t vis_count = 0;
    uint32_t max_x = 0;
    uint32_t max_y = 0;
    bool saw_image = false;

    for (size_t ci = 0; ci < n_chunks; ++ci) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.ptr, ci);
        const auto ctype = mtmd_input_chunk_get_type(chunk);

        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(chunk, &nt);
            for (size_t j = 0; j < nt; ++j) {
                const int32_t idx = llama_batch_ext_add_token(batch.ptr, 0, toks[j]);
                if (idx < 0) {
                    set_err(err, err_len, "llama_batch_ext_add_token failed (%d, total=%d, n_batch=%d)", idx, total_tokens, n_batch);
                    return -2;
                }
                llama_pos p[4] = { cur_pos, cur_pos, cur_pos, cur_pos };
                llama_batch_ext_set_pos(batch.ptr, idx, p);
                cur_pos += 1;
                total_tokens += 1;
            }
        } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            const mtmd_image_tokens * img_toks = mtmd_input_chunk_get_tokens_image(chunk);
            const size_t n_img = img_toks ? mtmd_image_tokens_get_n_tokens(img_toks) : 0;
            const float * stored = encoded_storage[ci].data();
            if (!stored || n_img == 0) {
                set_err(err, err_len, "missing encoded embeddings for image chunk %zu", ci);
                return -2;
            }

            if (vis_start < 0) {
                vis_start = total_tokens;
            }
            vis_count += static_cast<int32_t>(n_img);
            saw_image = true;

            for (size_t r = 0; r < n_img; ++r) {
                const llama_embd embd = { stored + r * static_cast<size_t>(eng->n_embd_inp), 1, static_cast<size_t>(eng->n_embd_inp) };
                const int32_t idx = llama_batch_ext_add_embd(batch.ptr, 0, embd);
                if (idx < 0) {
                    set_err(err, err_len, "llama_batch_ext_add_embd failed (%d, r=%zu, n_img=%zu, n_batch=%d)", idx, r, n_img, n_batch);
                    return -2;
                }
                llama_pos p[4] = { cur_pos + static_cast<llama_pos>(r), cur_pos + static_cast<llama_pos>(r), cur_pos + static_cast<llama_pos>(r), cur_pos + static_cast<llama_pos>(r) };
                if (mrope) {
                    const mtmd_decoder_pos v = mtmd_image_tokens_get_decoder_pos(img_toks, cur_pos, r);
                    p[0] = static_cast<llama_pos>(v.t);
                    p[1] = static_cast<llama_pos>(v.y);
                    p[2] = static_cast<llama_pos>(v.x);
                    p[3] = static_cast<llama_pos>(v.z);

                    const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(img_toks, 0, r);
                    if (rel.x > max_x) max_x = rel.x;
                    if (rel.y > max_y) max_y = rel.y;
                }
                llama_batch_ext_set_pos(batch.ptr, idx, p);
            }
            cur_pos += mtmd_input_chunk_get_n_pos(chunk);
            total_tokens += static_cast<int32_t>(n_img);
        }
    }

    if (output_all_embd) {
        for (int32_t i = 0; i < total_tokens; ++i) {
            llama_batch_ext_set_output_embd(batch.ptr, i, true);
        }
    } else if (output_last_logits) {
        llama_batch_ext_set_output_logits(batch.ptr, total_tokens - 1, true);
    } else {
        llama_batch_ext_set_output_embd(batch.ptr, total_tokens - 1, true);
    }

    const int32_t rc = llama_process(eng->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.ptr);
    if (rc != 0) {
        set_err(err, err_len, "llama_process(DECODE) failed with code %d (n_tokens=%d)", rc, total_tokens);
        return -2;
    }

    out_n_tokens = total_tokens;
    out_vis_start = vis_start;
    out_vis_count = vis_count;
    if (saw_image && mrope) {
        out_grid_w = static_cast<int32_t>(max_x + 1);
        out_grid_h = static_cast<int32_t>(max_y + 1);
    } else {
        out_grid_w = 0;
        out_grid_h = 0;
    }
    return 0;
}

extern "C" {

void lumen_llama_backend_init(void) {
    static bool initialized = false;
    if (!initialized) {
        llama_log_set(quiet_log_cb, nullptr);
        mtmd_log_set(quiet_log_cb, nullptr);
#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
        Dl_info dl_info{};
        std::string resolved_fname;
        if (dladdr(reinterpret_cast<const void *>(&lumen_llama_backend_init), &dl_info) && dl_info.dli_fname) {
            resolved_fname = dl_info.dli_fname;
            const auto slash = resolved_fname.rfind('/');
            if (slash != std::string::npos) {
                std::string dir = resolved_fname.substr(0, slash);
                for (int depth = 0; depth < 6 && ggml_backend_dev_count() == 0; ++depth) {
                    ggml_backend_load_all_from_path(dir.c_str());
                    if (ggml_backend_dev_count() == 0) {
                        const std::string sub = dir + "/lib";
                        ggml_backend_load_all_from_path(sub.c_str());
                    }
                    const auto pslash = dir.rfind('/');
                    if (pslash == std::string::npos || pslash == 0) break;
                    dir = dir.substr(0, pslash);
                }
            }
        }
        if (ggml_backend_dev_count() == 0) {
            ggml_backend_load_all();
        }
#if defined(__ANDROID__)
        // Fallback when APK native libs are unextracted or dladdr returns a non-filesystem path.
        if (ggml_backend_dev_count() == 0) {
            ggml_backend_load("libggml-vulkan.so");
            ggml_backend_load("libggml-cpu-android_armv8.0_1.so");
        }
        __android_log_print(ANDROID_LOG_INFO, "LumenLlama",
            "backend_init done: dli_fname=%s n_devs=%zu",
            resolved_fname.c_str(), ggml_backend_dev_count());
#endif
#else
        ggml_backend_load_all();
#endif
        llama_backend_init();
        initialized = true;
    }
}

int32_t lumen_llama_has_gpu(void) {
    lumen_llama_backend_init();
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return 1;
        }
    }
    return 0;
}

lumen_llama_engine * lumen_llama_load(
    const lumen_llama_params * params,
    char * err,
    size_t err_len) {
    if (!params || !params->model_path || params->model_path[0] == '\0') {
        set_err(err, err_len, "model_path is required");
        return nullptr;
    }

    try {
        clear_last_error();
        lumen_llama_backend_init();

        const size_t n_devs = ggml_backend_dev_count();
        std::vector<ggml_backend_dev_t> cpu_devs;
        for (size_t i = 0; i < n_devs; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                cpu_devs.push_back(dev);
            }
        }
        cpu_devs.push_back(nullptr);

        bool actual_use_gpu = (params->n_gpu_layers != 0);
        llama_model * model = nullptr;

        auto try_load_model = [&](bool use_gpu) -> llama_model * {
            clear_last_error();
            auto mparams = llama_model_default_params();
            mparams.n_gpu_layers = use_gpu ? params->n_gpu_layers : 0;
            // Pin CPU-only loads to CPU devices so broken/unsupported Vulkan GPUs
            // (e.g. Adreno 610 lacking VK_KHR_16bit_storage) are never probed.
            if (!use_gpu && cpu_devs.size() > 1) {
                mparams.devices = cpu_devs.data();
            }
            return llama_model_load_from_file(params->model_path, mparams);
        };

        model = try_load_model(actual_use_gpu);
        if (!model && actual_use_gpu) {
#if defined(__ANDROID__)
            __android_log_print(ANDROID_LOG_WARN, "LumenLlama",
                "GPU model load failed (%s); falling back to CPU", g_last_error.c_str());
#endif
            actual_use_gpu = false;
            model = try_load_model(false);
        }
        if (!model) {
            if (!g_last_error.empty()) {
                set_err(err, err_len, "failed to load GGUF model (devs=%zu): %s [%s]",
                    n_devs, params->model_path, g_last_error.c_str());
            } else {
                set_err(err, err_len, "failed to load GGUF model (devs=%zu): %s",
                    n_devs, params->model_path);
            }
            return nullptr;
        }

        auto cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(params->n_ctx > 0 ? params->n_ctx : 4096);
        cparams.n_batch = static_cast<uint32_t>(params->n_batch > 0 ? params->n_batch : 2048);
        cparams.n_ubatch = static_cast<uint32_t>(params->n_ubatch > 0 ? params->n_ubatch : cparams.n_batch);
        cparams.n_outputs_max = 0;
        const int32_t n_threads = params->n_threads > 0 ? params->n_threads : 4;
        cparams.n_threads = n_threads;
        cparams.n_threads_batch = n_threads;
        cparams.embeddings = (params->embeddings != 0);
        cparams.pooling_type = params->pooling_type >= 0
            ? static_cast<enum llama_pooling_type>(params->pooling_type)
            : LLAMA_POOLING_TYPE_UNSPECIFIED;
        cparams.flash_attn_type = params->flash_attn == 1
            ? LLAMA_FLASH_ATTN_TYPE_ENABLED
            : params->flash_attn == 0
                ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                : LLAMA_FLASH_ATTN_TYPE_AUTO;

        llama_context * ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            llama_model_free(model);
            if (!g_last_error.empty()) {
                set_err(err, err_len, "failed to create llama_context for %s [%s]",
                    params->model_path, g_last_error.c_str());
            } else {
                set_err(err, err_len, "failed to create llama_context for %s", params->model_path);
            }
            return nullptr;
        }

        mtmd_context * mtmd = nullptr;
        if (params->mmproj_path && params->mmproj_path[0] != '\0') {
            bool actual_mmproj_gpu = actual_use_gpu && (params->mmproj_use_gpu != 0);
            auto try_load_mtmd = [&](bool use_gpu) -> mtmd_context * {
                clear_last_error();
                auto mp = mtmd_context_params_default();
                mp.use_gpu = use_gpu;
                mp.n_threads = n_threads;
                mp.media_marker = LUMEN_MEDIA_MARKER;
                mp.print_timings = false;
                mp.flash_attn_type = cparams.flash_attn_type;
                if (params->image_max_tokens > 0) {
                    mp.image_max_tokens = params->image_max_tokens;
                }
                if (params->image_min_tokens > 0) {
                    mp.image_min_tokens = params->image_min_tokens;
                }
                return mtmd_init_from_file(params->mmproj_path, model, mp);
            };
            mtmd = try_load_mtmd(actual_mmproj_gpu);
            if (!mtmd && actual_mmproj_gpu) {
#if defined(__ANDROID__)
                __android_log_print(ANDROID_LOG_WARN, "LumenLlama",
                    "GPU mmproj load failed (%s); falling back to CPU", g_last_error.c_str());
#endif
                actual_mmproj_gpu = false;
                mtmd = try_load_mtmd(false);
            }
            if (!mtmd) {
                llama_free(ctx);
                llama_model_free(model);
                if (!g_last_error.empty()) {
                    set_err(err, err_len, "failed to load mmproj: %s [%s]",
                        params->mmproj_path, g_last_error.c_str());
                } else {
                    set_err(err, err_len, "failed to load mmproj: %s", params->mmproj_path);
                }
                return nullptr;
            }
        }

        auto * eng = new lumen_llama_engine();
        eng->model = model;
        eng->ctx = ctx;
        eng->mtmd = mtmd;
        eng->n_embd_inp = llama_model_n_embd_inp(model);
        const int32_t n_out = llama_model_n_embd_out(model);
        eng->n_embd_out = n_out > 0 ? n_out : eng->n_embd_inp;
        eng->pooling = static_cast<int32_t>(llama_pooling_type(ctx));
        eng->embeddings = (params->embeddings != 0);
        eng->use_mrope = mtmd ? mtmd_decode_use_mrope(mtmd) : false;
        eng->used_gpu = actual_use_gpu;

        // Read optional lfm3-d1-omni decision temperature metadata & label tokens.
        const std::string arch = meta_str(model, "general.architecture");
        if (!arch.empty()) {
            std::string t_str = meta_str(model, (arch + ".decision.temperature.image").c_str());
            if (t_str.empty()) {
                t_str = meta_str(model, (arch + ".decision.temperature.noul").c_str());
            }
            if (!t_str.empty()) {
                const float parsed = std::strtof(t_str.c_str(), nullptr);
                if (std::isfinite(parsed) && parsed > 0.0f) {
                    eng->d1_temp_noul = parsed;
                }
            }
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        eng->d1_yes_tokens = collect_single_tokens(vocab, { "yes", "Yes", "YES" });
        eng->d1_no_tokens = collect_single_tokens(vocab, { "no", "No", "NO" });

        return eng;
    } catch (const std::exception & e) {
        set_err(err, err_len, "exception in lumen_llama_load: %s", e.what());
        return nullptr;
    } catch (...) {
        set_err(err, err_len, "unknown exception in lumen_llama_load");
        return nullptr;
    }
}

void lumen_llama_free(lumen_llama_engine * eng) {
    if (!eng) return;
    if (eng->mtmd) mtmd_free(eng->mtmd);
    if (eng->ctx) llama_free(eng->ctx);
    if (eng->model) llama_model_free(eng->model);
    delete eng;
}

int32_t lumen_llama_embd_out(const lumen_llama_engine * eng) {
    return eng ? eng->n_embd_out : 0;
}

int32_t lumen_llama_pooling_type(const lumen_llama_engine * eng) {
    return eng ? eng->pooling : -1;
}

int32_t lumen_llama_used_gpu(const lumen_llama_engine * eng) {
    return eng && eng->used_gpu ? 1 : 0;
}

int32_t lumen_llama_n_ubatch(const lumen_llama_engine * eng) {
    return (eng && eng->ctx) ? static_cast<int32_t>(llama_n_ubatch(eng->ctx)) : 0;
}

int32_t lumen_llama_embed_text(
    lumen_llama_engine * eng,
    const char * text,
    lumen_llama_emb_result * out,
    char * err,
    size_t err_len) {
    if (!eng || !text || !out) {
        set_err(err, err_len, "invalid argument to lumen_llama_embed_text");
        return -1;
    }
    std::memset(out, 0, sizeof(*out));
    out->vis_start = -1;

    try {
        const llama_vocab * vocab = llama_model_get_vocab(eng->model);
        const std::vector<llama_token> tokens = tokenize_str(vocab, text, true, true);
        if (tokens.empty()) {
            set_err(err, err_len, "tokenization produced zero tokens");
            return -2;
        }
        const int32_t n_tokens = static_cast<int32_t>(tokens.size());
        const int32_t n_batch = static_cast<int32_t>(llama_n_batch(eng->ctx));
        if (n_tokens > n_batch) {
            set_err(err, err_len, "text too long (%d tokens > n_batch=%d)", n_tokens, n_batch);
            return -3;
        }

        llama_memory_clear(llama_get_memory(eng->ctx), true);

        scoped_batch_ext batch;
        batch.ptr = llama_batch_ext_init(eng->ctx);
        if (!batch.ptr) {
            set_err(err, err_len, "llama_batch_ext_init failed");
            return -4;
        }

        const bool unpooled = (eng->pooling == LLAMA_POOLING_TYPE_NONE);
        for (int32_t i = 0; i < n_tokens; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch.ptr, 0, tokens[i]);
            if (idx < 0) {
                set_err(err, err_len, "llama_batch_ext_add_token failed (%d)", idx);
                return -5;
            }
            llama_pos p[4] = { i, i, i, i };
            llama_batch_ext_set_pos(batch.ptr, idx, p);
            if (unpooled) {
                llama_batch_ext_set_output_embd(batch.ptr, idx, true);
            }
        }
        if (!unpooled) {
            llama_batch_ext_set_output_embd(batch.ptr, n_tokens - 1, true);
        }

        const int32_t rc = llama_process(eng->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.ptr);
        if (rc != 0) {
            set_err(err, err_len, "llama_process(DECODE) failed with code %d", rc);
            return -6;
        }

        const int32_t dim = eng->n_embd_out;
        if (unpooled) {
            const size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(dim);
            float * buf = static_cast<float *>(std::malloc(total * sizeof(float)));
            if (!buf) {
                set_err(err, err_len, "malloc failed");
                return -7;
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                const float * row = llama_get_embeddings_ith(eng->ctx, i);
                if (!row) {
                    std::free(buf);
                    set_err(err, err_len, "llama_get_embeddings_ith(%d) returned null", i);
                    return -8;
                }
                std::memcpy(buf + static_cast<size_t>(i) * dim, row, static_cast<size_t>(dim) * sizeof(float));
            }
            out->data = buf;
            out->n_tokens = n_tokens;
            out->n_embd_out = dim;
        } else {
            const float * row = llama_get_embeddings_seq(eng->ctx, 0);
            if (!row) {
                row = llama_get_embeddings_ith(eng->ctx, n_tokens - 1);
            }
            if (!row) {
                set_err(err, err_len, "llama_get_embeddings_seq(0) returned null");
                return -8;
            }
            float * buf = static_cast<float *>(std::malloc(static_cast<size_t>(dim) * sizeof(float)));
            if (!buf) {
                set_err(err, err_len, "malloc failed");
                return -7;
            }
            std::memcpy(buf, row, static_cast<size_t>(dim) * sizeof(float));
            out->data = buf;
            out->n_tokens = 1;
            out->n_embd_out = dim;
        }
        return 0;
    } catch (const std::exception & e) {
        set_err(err, err_len, "exception in lumen_llama_embed_text: %s", e.what());
        return -99;
    } catch (...) {
        set_err(err, err_len, "unknown exception in lumen_llama_embed_text");
        return -99;
    }
}

int32_t lumen_llama_embed_images_rgb(
    lumen_llama_engine * eng,
    const char * prefix,
    const char * suffix,
    const lumen_llama_rgb_image * images,
    size_t n_images,
    int32_t is_video,
    lumen_llama_emb_result * out,
    char * err,
    size_t err_len) {
    if (!eng || !images || n_images == 0 || !out) {
        set_err(err, err_len, "invalid argument to lumen_llama_embed_images_rgb");
        return -1;
    }
    std::memset(out, 0, sizeof(*out));
    out->vis_start = -1;

    try {
        std::string prompt;
        if (prefix) prompt.append(prefix);
        for (size_t i = 0; i < n_images; ++i) {
            prompt.append(LUMEN_MEDIA_MARKER);
        }
        if (suffix) prompt.append(suffix);

        const bool unpooled = (eng->pooling == LLAMA_POOLING_TYPE_NONE);
        int32_t n_tokens = 0, vis_start = -1, vis_count = 0, grid_w = 0, grid_h = 0;
        const int32_t dec_rc = build_and_decode_multimodal(
                eng, prompt, true, images, n_images, is_video != 0, unpooled, false,
                n_tokens, vis_start, vis_count, grid_w, grid_h, err, err_len);
        if (dec_rc != 0) {
            return dec_rc;
        }

        const int32_t dim = eng->n_embd_out;
        if (unpooled) {
            const size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(dim);
            float * buf = static_cast<float *>(std::malloc(total * sizeof(float)));
            if (!buf) {
                set_err(err, err_len, "malloc failed");
                return -3;
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                const float * row = llama_get_embeddings_ith(eng->ctx, i);
                if (!row) {
                    std::free(buf);
                    set_err(err, err_len, "llama_get_embeddings_ith(%d) returned null", i);
                    return -4;
                }
                std::memcpy(buf + static_cast<size_t>(i) * dim, row, static_cast<size_t>(dim) * sizeof(float));
            }
            out->data = buf;
            out->n_tokens = n_tokens;
            out->n_embd_out = dim;
            out->vis_start = vis_start;
            out->vis_count = vis_count;
            out->grid_w = grid_w;
            out->grid_h = grid_h;
        } else {
            const float * row = llama_get_embeddings_seq(eng->ctx, 0);
            if (!row) {
                row = llama_get_embeddings_ith(eng->ctx, n_tokens - 1);
            }
            if (!row) {
                set_err(err, err_len, "llama_get_embeddings_seq(0) returned null");
                return -4;
            }
            float * buf = static_cast<float *>(std::malloc(static_cast<size_t>(dim) * sizeof(float)));
            if (!buf) {
                set_err(err, err_len, "malloc failed");
                return -3;
            }
            std::memcpy(buf, row, static_cast<size_t>(dim) * sizeof(float));
            out->data = buf;
            out->n_tokens = 1;
            out->n_embd_out = dim;
            out->vis_start = vis_start;
            out->vis_count = vis_count;
            out->grid_w = grid_w;
            out->grid_h = grid_h;
        }
        return 0;
    } catch (const std::exception & e) {
        set_err(err, err_len, "exception in lumen_llama_embed_images_rgb: %s", e.what());
        return -99;
    } catch (...) {
        set_err(err, err_len, "unknown exception in lumen_llama_embed_images_rgb");
        return -99;
    }
}

int32_t lumen_llama_embed_image_rgb(
    lumen_llama_engine * eng,
    const char * prefix,
    const char * suffix,
    const uint8_t * rgb,
    uint32_t width,
    uint32_t height,
    lumen_llama_emb_result * out,
    char * err,
    size_t err_len) {
    if (!rgb || width == 0 || height == 0) {
        set_err(err, err_len, "invalid argument to lumen_llama_embed_image_rgb");
        return -1;
    }
    const lumen_llama_rgb_image img = { rgb, width, height };
    return lumen_llama_embed_images_rgb(eng, prefix, suffix, &img, 1, 0, out, err, err_len);
}

int32_t lumen_llama_verify_lfm3_d1_rgb(
    lumen_llama_engine * eng,
    const char * query,
    const uint8_t * rgb,
    uint32_t width,
    uint32_t height,
    lumen_llama_d1_result * out,
    char * err,
    size_t err_len) {
    if (!eng || !query || !rgb || !out || width == 0 || height == 0) {
        set_err(err, err_len, "invalid argument to lumen_llama_verify_lfm3_d1_rgb");
        return -1;
    }
    std::memset(out, 0, sizeof(*out));

    if (eng->d1_yes_tokens.empty() || eng->d1_no_tokens.empty()) {
        set_err(err, err_len, "d1 yes/no label tokens not found in vocab");
        return -2;
    }

    try {
        std::string prompt =
            "<|startoftext|><|im_start|>user\n<__media__>"
            "Would a user searching their photo gallery for '";
        prompt.append(query);
        prompt.append(
            "' expect to see this image?\n\nReply with yes or no only."
            "<|im_end|>\n<|im_start|>assistant\n<think></think>");

        const lumen_llama_rgb_image single_img = { rgb, width, height };
        int32_t n_tokens = 0, vis_start = -1, vis_count = 0, grid_w = 0, grid_h = 0;
        if (build_and_decode_multimodal(
                eng, prompt, false, &single_img, 1, false, false, true,
                n_tokens, vis_start, vis_count, grid_w, grid_h, err, err_len) != 0) {
            return -3;
        }

        const float * logits = llama_get_logits_ith(eng->ctx, n_tokens - 1);
        if (!logits) {
            set_err(err, err_len, "llama_get_logits_ith returned null");
            return -4;
        }

        const llama_vocab * vocab = llama_model_get_vocab(eng->model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        float max_yes = -std::numeric_limits<float>::infinity();
        for (llama_token tok : eng->d1_yes_tokens) {
            if (tok >= 0 && tok < n_vocab) {
                max_yes = std::max(max_yes, logits[tok]);
            }
        }
        float max_no = -std::numeric_limits<float>::infinity();
        for (llama_token tok : eng->d1_no_tokens) {
            if (tok >= 0 && tok < n_vocab) {
                max_no = std::max(max_no, logits[tok]);
            }
        }

        const float temp = eng->d1_temp_noul > 0.0f ? eng->d1_temp_noul : 1.0f;
        const double diff = (static_cast<double>(max_yes) - static_cast<double>(max_no)) / static_cast<double>(temp);
        const double p_yes = diff >= 0.0
            ? 1.0 / (1.0 + std::exp(-diff))
            : std::exp(diff) / (1.0 + std::exp(diff));

        out->p_noul = static_cast<float>(p_yes);
        out->logit_yes = max_yes;
        out->logit_no = max_no;
        out->temperature = temp;
        return 0;
    } catch (const std::exception & e) {
        set_err(err, err_len, "exception in lumen_llama_verify_lfm3_d1_rgb: %s", e.what());
        return -99;
    } catch (...) {
        set_err(err, err_len, "unknown exception in lumen_llama_verify_lfm3_d1_rgb");
        return -99;
    }
}

void lumen_llama_free_emb(lumen_llama_emb_result * out) {
    if (!out) return;
    if (out->data) {
        std::free(out->data);
        out->data = nullptr;
    }
    out->n_tokens = 0;
    out->n_embd_out = 0;
    out->vis_start = -1;
    out->vis_count = 0;
    out->grid_w = 0;
    out->grid_h = 0;
}

} /* extern "C" */
