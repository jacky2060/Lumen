#include "mpv_player_plugin.h"

#include <epoxy/egl.h>
#include <epoxy/gl.h>
#include <gdk/gdkwayland.h>
#include <gdk/gdkx.h>
#include <gtk/gtk.h>
#include <mpv/client.h>
#include <mpv/render_gl.h>

#include <atomic>
#include <clocale>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

G_BEGIN_DECLS
#define LUMEN_TYPE_MPV_TEXTURE (lumen_mpv_texture_get_type())
G_DECLARE_FINAL_TYPE(LumenMpvTexture,
                     lumen_mpv_texture,
                     LUMEN,
                     MPV_TEXTURE,
                     FlTextureGL)
G_END_DECLS

struct MpvPlayerState;

// Custom FlTextureGL backed by an isolated EGL context + EGLImageKHR shared with Flutter.
struct _LumenMpvTexture {
  FlTextureGL parent_instance;
  std::shared_ptr<MpvPlayerState>* state_ref;
  guint32 flutter_tex;
  guint32 mpv_fbo;
  guint32 mpv_tex;
  EGLImageKHR egl_image;
  gint32 width;
  gint32 height;
};

G_DEFINE_TYPE(LumenMpvTexture, lumen_mpv_texture, fl_texture_gl_get_type())

namespace {

constexpr const char* kMethodChannel = "io.github.jacky2060.lumen/video";
constexpr const char* kEventChannel = "io.github.jacky2060.lumen/video_events";

PFNEGLCREATEIMAGEKHRPROC g_egl_create_image = nullptr;
PFNEGLDESTROYIMAGEKHRPROC g_egl_destroy_image = nullptr;
PFNGLEGLIMAGETARGETTEXTURE2DOESPROC g_gl_egl_image_target = nullptr;

void EnsureEglExtensions() {
  static std::once_flag once;
  std::call_once(once, []() {
    g_egl_create_image = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(
        eglGetProcAddress("eglCreateImageKHR"));
    g_egl_destroy_image = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(
        eglGetProcAddress("eglDestroyImageKHR"));
    g_gl_egl_image_target = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(
        eglGetProcAddress("glEGLImageTargetTexture2DOES"));
  });
}

}  // namespace

struct MpvPlayerState {
  FlTextureRegistrar* registrar = nullptr;
  FlEventChannel* event_channel = nullptr;
  LumenMpvTexture* texture = nullptr;
  mpv_handle* mpv = nullptr;
  mpv_render_context* render_ctx = nullptr;
  EGLDisplay egl_display = EGL_NO_DISPLAY;
  EGLContext egl_context = EGL_NO_CONTEXT;
  std::mutex render_mutex;
  std::atomic<bool> destroyed{false};
  std::atomic<bool> stopped{true};
  std::atomic<bool> paused{true};
  std::atomic<bool> eof_reached{false};
  std::atomic<uint64_t> generation{0};
  std::atomic<bool> event_sink_active{false};
  std::atomic<bool> first_frame_emitted{false};
  std::atomic<bool> has_w{false};
  std::atomic<bool> has_h{false};
  std::atomic<gint32> video_w{1};
  std::atomic<gint32> video_h{1};
  std::thread event_thread;
};

namespace {

void EmitEvent(const std::shared_ptr<MpvPlayerState>& s,
               const char* type,
               FlValue* value) {
  if (!s || s->destroyed.load() || s->stopped.load() || !s->event_sink_active.load()) {
    fl_value_unref(value);
    return;
  }
  struct Payload {
    std::shared_ptr<MpvPlayerState> state;
    uint64_t gen;
    FlEventChannel* channel;
    FlValue* map;
  };
  FlValue* map = fl_value_new_map();
  fl_value_set_string_take(map, "type", fl_value_new_string(type));
  fl_value_set_string_take(map, "value", value);
  auto* p = new Payload{
      s,
      s->generation.load(),
      FL_EVENT_CHANNEL(g_object_ref(s->event_channel)),
      map,
  };
  g_idle_add(
      [](gpointer data) -> gboolean {
        auto* p = static_cast<Payload*>(data);
        if (!p->state->destroyed.load() &&
            !p->state->stopped.load() &&
            p->gen == p->state->generation.load() &&
            p->state->event_sink_active.load()) {
          fl_event_channel_send(p->channel, p->map, nullptr, nullptr);
        }
        fl_value_unref(p->map);
        g_object_unref(p->channel);
        delete p;
        return G_SOURCE_REMOVE;
      },
      p);
}

}  // namespace

static void lumen_mpv_texture_dispose(GObject* object) {
  auto* self = LUMEN_MPV_TEXTURE(object);
  EGLDisplay cur_dpy = eglGetCurrentDisplay();
  EGLContext cur_ctx = eglGetCurrentContext();
  EGLSurface cur_draw = eglGetCurrentSurface(EGL_DRAW);
  EGLSurface cur_read = eglGetCurrentSurface(EGL_READ);

  if (self->flutter_tex != 0 && cur_ctx != EGL_NO_CONTEXT &&
      cur_dpy != EGL_NO_DISPLAY) {
    glDeleteTextures(1, &self->flutter_tex);
    self->flutter_tex = 0;
  } else {
    self->flutter_tex = 0;
  }

  if (self->state_ref && *self->state_ref) {
    std::shared_ptr<MpvPlayerState> s = *self->state_ref;
    if (s->egl_display != EGL_NO_DISPLAY && s->egl_context != EGL_NO_CONTEXT) {
      if (self->egl_image != EGL_NO_IMAGE_KHR && g_egl_destroy_image) {
        g_egl_destroy_image(s->egl_display, self->egl_image);
        self->egl_image = EGL_NO_IMAGE_KHR;
      }
      eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                     s->egl_context);
      if (self->mpv_tex != 0) {
        glDeleteTextures(1, &self->mpv_tex);
        self->mpv_tex = 0;
      }
      if (self->mpv_fbo != 0) {
        glDeleteFramebuffers(1, &self->mpv_fbo);
        self->mpv_fbo = 0;
      }
      if (cur_ctx != EGL_NO_CONTEXT && cur_dpy != EGL_NO_DISPLAY) {
        eglMakeCurrent(cur_dpy, cur_draw, cur_read, cur_ctx);
      } else {
        eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                       EGL_NO_CONTEXT);
      }
    }
  }
  delete self->state_ref;
  self->state_ref = nullptr;
  G_OBJECT_CLASS(lumen_mpv_texture_parent_class)->dispose(object);
}

static gboolean lumen_mpv_texture_populate(FlTextureGL* texture,
                                           guint32* target,
                                           guint32* name,
                                           guint32* width,
                                           guint32* height,
                                           GError** error) {
  auto* self = LUMEN_MPV_TEXTURE(texture);
  if (!self->state_ref || !*self->state_ref) return FALSE;
  std::shared_ptr<MpvPlayerState> s = *self->state_ref;
  std::lock_guard<std::mutex> lock(s->render_mutex);
  if (s->destroyed.load() || !s->render_ctx ||
      s->egl_display == EGL_NO_DISPLAY || s->egl_context == EGL_NO_CONTEXT) {
    return FALSE;
  }

  gint32 vid_w = s->video_w.load();
  gint32 vid_h = s->video_h.load();
  bool ready_to_render = !s->stopped.load() && s->has_w.load() &&
                         s->has_h.load() && vid_w > 1 && vid_h > 1;

  // Never return FALSE to Flutter's raster thread while waiting for the new
  // clip's dwidth/dheight — return the existing valid texture without drawing
  // so Flutter never dereferences a null texture and the poster stays visible.
  if (!ready_to_render && self->flutter_tex != 0) {
    *target = GL_TEXTURE_2D;
    *name = self->flutter_tex;
    *width = static_cast<guint32>(self->width);
    *height = static_cast<guint32>(self->height);
    return TRUE;
  }

  gint32 req_w = ready_to_render ? vid_w : 1;
  gint32 req_h = ready_to_render ? vid_h : 1;

  EnsureEglExtensions();
  EGLDisplay cur_dpy = eglGetCurrentDisplay();
  EGLContext cur_ctx = eglGetCurrentContext();
  EGLSurface cur_draw = eglGetCurrentSurface(EGL_DRAW);
  EGLSurface cur_read = eglGetCurrentSurface(EGL_READ);

  bool need_alloc = (self->flutter_tex == 0 || self->mpv_fbo == 0 ||
                     self->mpv_tex == 0 || self->width != req_w ||
                     self->height != req_h);

  if (need_alloc && g_egl_create_image && g_gl_egl_image_target) {
    eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                   s->egl_context);
    if (self->egl_image != EGL_NO_IMAGE_KHR && g_egl_destroy_image) {
      g_egl_destroy_image(s->egl_display, self->egl_image);
      self->egl_image = EGL_NO_IMAGE_KHR;
    }
    if (self->mpv_tex != 0) glDeleteTextures(1, &self->mpv_tex);
    if (self->mpv_fbo != 0) glDeleteFramebuffers(1, &self->mpv_fbo);

    glGenFramebuffers(1, &self->mpv_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, self->mpv_fbo);
    glGenTextures(1, &self->mpv_tex);
    glBindTexture(GL_TEXTURE_2D, self->mpv_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, req_w, req_h, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, nullptr);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           self->mpv_tex, 0);
    EGLint attribs[] = {EGL_NONE};
    self->egl_image = g_egl_create_image(
        s->egl_display, s->egl_context, EGL_GL_TEXTURE_2D_KHR,
        reinterpret_cast<EGLClientBuffer>(static_cast<guintptr>(self->mpv_tex)),
        attribs);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glFlush();

    if (cur_dpy != EGL_NO_DISPLAY && cur_ctx != EGL_NO_CONTEXT) {
      eglMakeCurrent(cur_dpy, cur_draw, cur_read, cur_ctx);
    } else {
      eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                     EGL_NO_CONTEXT);
    }

    if (self->egl_image == EGL_NO_IMAGE_KHR) {
      glDeleteTextures(1, &self->mpv_tex);
      glDeleteFramebuffers(1, &self->mpv_fbo);
      self->mpv_tex = 0;
      self->mpv_fbo = 0;
      return FALSE;
    }

    if (self->flutter_tex != 0) {
      glDeleteTextures(1, &self->flutter_tex);
    }
    glGenTextures(1, &self->flutter_tex);
    glBindTexture(GL_TEXTURE_2D, self->flutter_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    g_gl_egl_image_target(GL_TEXTURE_2D, self->egl_image);
    glBindTexture(GL_TEXTURE_2D, 0);
    self->width = req_w;
    self->height = req_h;
  }

  // Render the latest mpv frame into mpv's isolated FBO only once the new
  // clip's exact dimensions are known (keeps poster visible, avoids stretch).
  if (ready_to_render && self->mpv_fbo != 0) {
    eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                   s->egl_context);
    glBindFramebuffer(GL_FRAMEBUFFER, self->mpv_fbo);
    mpv_opengl_fbo fbo{static_cast<int>(self->mpv_fbo), req_w, req_h, 0};
    int flip_y = 0;
    mpv_render_param params[] = {
        {MPV_RENDER_PARAM_OPENGL_FBO, &fbo},
        {MPV_RENDER_PARAM_FLIP_Y, &flip_y},
        {MPV_RENDER_PARAM_INVALID, nullptr},
    };
    mpv_render_context_render(s->render_ctx, params);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glFlush();
    if (cur_dpy != EGL_NO_DISPLAY && cur_ctx != EGL_NO_CONTEXT) {
      eglMakeCurrent(cur_dpy, cur_draw, cur_read, cur_ctx);
    } else {
      eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                     EGL_NO_CONTEXT);
    }
    if (req_w > 1 && req_h > 1 && !s->first_frame_emitted.exchange(true)) {
      EmitEvent(s, "firstFrame", fl_value_new_bool(true));
    }
  }

  *target = GL_TEXTURE_2D;
  *name = self->flutter_tex;
  *width = static_cast<guint32>(self->width);
  *height = static_cast<guint32>(self->height);
  return self->flutter_tex != 0;
}

static void lumen_mpv_texture_init(LumenMpvTexture* self) {
  self->state_ref = nullptr;
  self->flutter_tex = 0;
  self->mpv_fbo = 0;
  self->mpv_tex = 0;
  self->egl_image = EGL_NO_IMAGE_KHR;
  self->width = 1;
  self->height = 1;
}

static void lumen_mpv_texture_class_init(LumenMpvTextureClass* klass) {
  FL_TEXTURE_GL_CLASS(klass)->populate = lumen_mpv_texture_populate;
  G_OBJECT_CLASS(klass)->dispose = lumen_mpv_texture_dispose;
}

namespace {

EGLDisplay ObtainGdkEglDisplay(EGLConfig* out_config) {
  GdkDisplay* gdk_display = gdk_display_get_default();
  EGLDisplay dpy = EGL_NO_DISPLAY;
  auto get_ext = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
      eglGetProcAddress("eglGetPlatformDisplayEXT"));

  if (GDK_IS_WAYLAND_DISPLAY(gdk_display)) {
    auto* wl = gdk_wayland_display_get_wl_display(gdk_display);
    if (get_ext) dpy = get_ext(EGL_PLATFORM_WAYLAND_KHR, wl, nullptr);
    if (dpy == EGL_NO_DISPLAY) {
      dpy = eglGetDisplay(reinterpret_cast<EGLNativeDisplayType>(wl));
    }
  } else if (GDK_IS_X11_DISPLAY(gdk_display)) {
    auto* x11 = gdk_x11_display_get_xdisplay(gdk_display);
    if (get_ext) dpy = get_ext(EGL_PLATFORM_X11_KHR, x11, nullptr);
    if (dpy == EGL_NO_DISPLAY) {
      dpy = eglGetDisplay(reinterpret_cast<EGLNativeDisplayType>(x11));
    }
  }
  if (dpy == EGL_NO_DISPLAY) dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (dpy == EGL_NO_DISPLAY) return EGL_NO_DISPLAY;

  EGLint major = 0, minor = 0;
  if (!eglInitialize(dpy, &major, &minor)) return EGL_NO_DISPLAY;
  eglBindAPI(EGL_OPENGL_ES_API);

  EGLint num = 0;
  EGLint attribs[] = {
      EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
      EGL_RED_SIZE, 8,
      EGL_GREEN_SIZE, 8,
      EGL_BLUE_SIZE, 8,
      EGL_ALPHA_SIZE, 8,
      EGL_NONE,
  };
  if (!eglChooseConfig(dpy, attribs, out_config, 1, &num) || num == 0) {
    return EGL_NO_DISPLAY;
  }
  return dpy;
}

void DestroyPlayer(const std::shared_ptr<MpvPlayerState>& s) {
  if (!s) return;
  s->destroyed.store(true);
  s->stopped.store(true);
  s->generation.fetch_add(1);
  if (s->mpv) mpv_wakeup(s->mpv);
  if (s->event_thread.joinable()) s->event_thread.join();

  // Clear update callback WITHOUT holding render_mutex so any in-flight callback
  // calling mark_texture_frame_available can finish without AB-BA deadlock.
  mpv_render_context* ctx_to_free = nullptr;
  {
    std::lock_guard<std::mutex> lock(s->render_mutex);
    ctx_to_free = s->render_ctx;
  }
  if (ctx_to_free) {
    mpv_render_context_set_update_callback(ctx_to_free, nullptr, nullptr);
  }

  LumenMpvTexture* tex_to_release = nullptr;
  {
    std::lock_guard<std::mutex> lock(s->render_mutex);
    if (s->texture) {
      fl_texture_registrar_unregister_texture(s->registrar,
                                              FL_TEXTURE(s->texture));
      tex_to_release = s->texture;
      s->texture = nullptr;
    }
  }
  g_clear_object(&tex_to_release);

  std::lock_guard<std::mutex> lock(s->render_mutex);
  if (s->render_ctx) {
    if (s->egl_display != EGL_NO_DISPLAY && s->egl_context != EGL_NO_CONTEXT) {
      eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                     s->egl_context);
    }
    mpv_render_context_free(s->render_ctx);
    s->render_ctx = nullptr;
    if (s->egl_display != EGL_NO_DISPLAY) {
      eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                     EGL_NO_CONTEXT);
    }
  }
  if (s->egl_display != EGL_NO_DISPLAY && s->egl_context != EGL_NO_CONTEXT) {
    eglDestroyContext(s->egl_display, s->egl_context);
    s->egl_context = EGL_NO_CONTEXT;
  }
  if (s->mpv) {
    mpv_terminate_destroy(s->mpv);
    s->mpv = nullptr;
  }
}

void RunEventLoop(std::shared_ptr<MpvPlayerState> s) {
  while (!s->destroyed.load()) {
    mpv_event* ev = mpv_wait_event(s->mpv, 0.25);
    if (!ev || ev->event_id == MPV_EVENT_NONE) continue;
    if (ev->event_id == MPV_EVENT_SHUTDOWN) break;
    if (s->stopped.load()) continue;
    if (ev->event_id == MPV_EVENT_PROPERTY_CHANGE) {
      auto* prop = static_cast<mpv_event_property*>(ev->data);
      if (!prop || !prop->data) continue;
      if (std::strcmp(prop->name, "pause") == 0 &&
          prop->format == MPV_FORMAT_FLAG) {
        int paused = *static_cast<int*>(prop->data);
        s->paused.store(paused != 0);
        EmitEvent(s, "playing", fl_value_new_bool(paused == 0));
      } else if (std::strcmp(prop->name, "eof-reached") == 0 &&
                 prop->format == MPV_FORMAT_FLAG) {
        int eof = *static_cast<int*>(prop->data);
        s->eof_reached.store(eof != 0);
        if (eof != 0) {
          s->paused.store(true);
          EmitEvent(s, "playing", fl_value_new_bool(false));
        }
      } else if (std::strcmp(prop->name, "time-pos") == 0 &&
                 prop->format == MPV_FORMAT_DOUBLE) {
        double secs = *static_cast<double*>(prop->data);
        EmitEvent(s, "position",
                  fl_value_new_int(static_cast<int64_t>(std::llround(secs * 1000.0))));
      } else if (std::strcmp(prop->name, "duration") == 0 &&
                 prop->format == MPV_FORMAT_DOUBLE) {
        double secs = *static_cast<double*>(prop->data);
        EmitEvent(s, "duration",
                  fl_value_new_int(static_cast<int64_t>(std::llround(secs * 1000.0))));
      } else if (std::strcmp(prop->name, "volume") == 0 &&
                 prop->format == MPV_FORMAT_DOUBLE) {
        double vol = *static_cast<double*>(prop->data);
        EmitEvent(s, "volume", fl_value_new_float(vol));
      } else if (std::strcmp(prop->name, "dwidth") == 0 &&
                 prop->format == MPV_FORMAT_INT64) {
        int64_t w = *static_cast<int64_t*>(prop->data);
        if (w > 0) {
          s->video_w.store(static_cast<gint32>(w));
          s->has_w.store(true);
          if (s->has_h.load()) {
            FlValue* sz = fl_value_new_map();
            fl_value_set_string_take(sz, "w", fl_value_new_int(w));
            fl_value_set_string_take(sz, "h", fl_value_new_int(s->video_h.load()));
            EmitEvent(s, "size", sz);
          }
        }
      } else if (std::strcmp(prop->name, "dheight") == 0 &&
                 prop->format == MPV_FORMAT_INT64) {
        int64_t h = *static_cast<int64_t*>(prop->data);
        if (h > 0) {
          s->video_h.store(static_cast<gint32>(h));
          s->has_h.store(true);
          if (s->has_w.load()) {
            FlValue* sz = fl_value_new_map();
            fl_value_set_string_take(sz, "w", fl_value_new_int(s->video_w.load()));
            fl_value_set_string_take(sz, "h", fl_value_new_int(h));
            EmitEvent(s, "size", sz);
          }
        }
      }
    } else if (ev->event_id == MPV_EVENT_FILE_LOADED ||
               ev->event_id == MPV_EVENT_PLAYBACK_RESTART) {
      if (!s->has_w.load() || !s->has_h.load()) {
        int64_t w = 0, h = 0;
        mpv_get_property(s->mpv, "dwidth", MPV_FORMAT_INT64, &w);
        mpv_get_property(s->mpv, "dheight", MPV_FORMAT_INT64, &h);
        if (w > 0 && h > 0) {
          s->video_w.store(static_cast<gint32>(w));
          s->video_h.store(static_cast<gint32>(h));
          s->has_w.store(true);
          s->has_h.store(true);
          FlValue* sz = fl_value_new_map();
          fl_value_set_string_take(sz, "w", fl_value_new_int(w));
          fl_value_set_string_take(sz, "h", fl_value_new_int(h));
          EmitEvent(s, "size", sz);
        }
      }
    } else if (ev->event_id == MPV_EVENT_END_FILE) {
      auto* ef = static_cast<mpv_event_end_file*>(ev->data);
      if (ef && ef->reason == MPV_END_FILE_REASON_ERROR) {
        EmitEvent(s, "error", fl_value_new_string(mpv_error_string(ef->error)));
      }
    }
  }
}

struct PluginContext {
  FlTextureRegistrar* registrar = nullptr;
  FlEventChannel* event_channel = nullptr;
  std::shared_ptr<MpvPlayerState> active;
  bool event_sink_active = false;
};

static FlMethodErrorResponse* OnListen(FlEventChannel* channel,
                                       FlValue* args,
                                       gpointer user_data) {
  auto* ctx = static_cast<PluginContext*>(user_data);
  ctx->event_sink_active = true;
  if (ctx->active) ctx->active->event_sink_active.store(true);
  return nullptr;
}

static FlMethodErrorResponse* OnCancel(FlEventChannel* channel,
                                       FlValue* args,
                                       gpointer user_data) {
  auto* ctx = static_cast<PluginContext*>(user_data);
  ctx->event_sink_active = false;
  if (ctx->active) ctx->active->event_sink_active.store(false);
  return nullptr;
}

static void HandleMethodCall(FlMethodChannel* channel,
                             FlMethodCall* call,
                             gpointer user_data) {
  auto* ctx = static_cast<PluginContext*>(user_data);
  const gchar* name = fl_method_call_get_name(call);
  FlValue* args = fl_method_call_get_args(call);

  if (g_strcmp0(name, "create") == 0) {
    // Reuse the single mpv instance, EGLContext, render context, and FlTextureGL
    // across swipes to avoid blocking GTK with teardown/VAAPI re-allocation.
    if (ctx->active && !ctx->active->destroyed.load() && ctx->active->mpv &&
        ctx->active->texture) {
      auto& s = ctx->active;
      s->generation.fetch_add(1);
      s->stopped.store(false);
      s->first_frame_emitted.store(false);
      s->has_w.store(false);
      s->has_h.store(false);
      s->eof_reached.store(false);
      s->paused.store(true);
      s->event_sink_active.store(ctx->event_sink_active);
      double vol = 100.0;
      mpv_set_property_async(s->mpv, 0, "volume", MPV_FORMAT_DOUBLE, &vol);
      int64_t tex_id = fl_texture_get_id(FL_TEXTURE(s->texture));
      fl_method_call_respond_success(call, fl_value_new_int(tex_id), nullptr);
      return;
    }

    auto s = std::make_shared<MpvPlayerState>();
    s->registrar = ctx->registrar;
    s->event_channel = ctx->event_channel;
    s->event_sink_active.store(ctx->event_sink_active);

    std::setlocale(LC_NUMERIC, "C");
    s->mpv = mpv_create();
    if (!s->mpv) {
      fl_method_call_respond_error(call, "MPV", "mpv_create failed", nullptr, nullptr);
      return;
    }
    // Configure BEFORE mpv_initialize so LuaJIT/ytdl/OSC never start.
    mpv_set_option_string(s->mpv, "load-scripts", "no");
    mpv_set_option_string(s->mpv, "ytdl", "no");
    mpv_set_option_string(s->mpv, "osc", "no");
    mpv_set_option_string(s->mpv, "osd-level", "0");
    mpv_set_option_string(s->mpv, "idle", "yes");
    mpv_set_option_string(s->mpv, "keep-open", "yes");
    mpv_set_option_string(s->mpv, "vid", "auto");
    mpv_set_option_string(s->mpv, "vo", "libmpv");
    mpv_set_option_string(s->mpv, "hwdec", "vaapi,vaapi-copy,auto-copy");
    mpv_set_option_string(s->mpv, "video-sync", "audio");

    if (mpv_initialize(s->mpv) < 0) {
      DestroyPlayer(s);
      fl_method_call_respond_error(call, "MPV", "mpv_initialize failed", nullptr, nullptr);
      return;
    }

    EGLConfig config = nullptr;
    s->egl_display = ObtainGdkEglDisplay(&config);
    if (s->egl_display == EGL_NO_DISPLAY || !config) {
      DestroyPlayer(s);
      fl_method_call_respond_error(call, "EGL", "Could not initialize GDK EGL display", nullptr, nullptr);
      return;
    }

    EGLint ctx_attribs[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
    s->egl_context = eglCreateContext(s->egl_display, config, EGL_NO_CONTEXT, ctx_attribs);
    if (s->egl_context == EGL_NO_CONTEXT ||
        !eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE, s->egl_context)) {
      DestroyPlayer(s);
      fl_method_call_respond_error(call, "EGL", "Could not create isolated EGL context", nullptr, nullptr);
      return;
    }

    mpv_opengl_init_params gl_init{
        [](void*, const char* sym) -> void* {
          return reinterpret_cast<void*>(eglGetProcAddress(sym));
        },
        nullptr,
    };
    mpv_render_param rparams[] = {
        {MPV_RENDER_PARAM_API_TYPE, const_cast<char*>(MPV_RENDER_API_TYPE_OPENGL)},
        {MPV_RENDER_PARAM_OPENGL_INIT_PARAMS, &gl_init},
        {MPV_RENDER_PARAM_INVALID, nullptr},
        {MPV_RENDER_PARAM_INVALID, nullptr},
    };
    GdkDisplay* gdk_display = gdk_display_get_default();
    if (GDK_IS_WAYLAND_DISPLAY(gdk_display)) {
      rparams[2].type = MPV_RENDER_PARAM_WL_DISPLAY;
      rparams[2].data = gdk_wayland_display_get_wl_display(gdk_display);
    } else if (GDK_IS_X11_DISPLAY(gdk_display)) {
      rparams[2].type = MPV_RENDER_PARAM_X11_DISPLAY;
      rparams[2].data = gdk_x11_display_get_xdisplay(gdk_display);
    }

    if (mpv_render_context_create(&s->render_ctx, s->mpv, rparams) < 0) {
      eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
      DestroyPlayer(s);
      fl_method_call_respond_error(call, "MPV", "mpv_render_context_create failed", nullptr, nullptr);
      return;
    }
    eglMakeCurrent(s->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);

    s->texture = LUMEN_MPV_TEXTURE(
        g_object_new(lumen_mpv_texture_get_type(), nullptr));
    s->texture->state_ref = new std::shared_ptr<MpvPlayerState>(s);
    fl_texture_registrar_register_texture(ctx->registrar, FL_TEXTURE(s->texture));

    mpv_render_context_set_update_callback(
        s->render_ctx,
        [](void* data) {
          auto* s = static_cast<MpvPlayerState*>(data);
          FlTextureRegistrar* reg = nullptr;
          FlTexture* tex = nullptr;
          {
            std::lock_guard<std::mutex> lock(s->render_mutex);
            if (s->destroyed.load() || s->stopped.load() || !s->texture ||
                !s->registrar) {
              return;
            }
            reg = FL_TEXTURE_REGISTRAR(g_object_ref(s->registrar));
            tex = FL_TEXTURE(g_object_ref(s->texture));
          }
          // Invoke OUTSIDE render_mutex to avoid AB-BA deadlock with GTK main thread.
          fl_texture_registrar_mark_texture_frame_available(reg, tex);
          g_object_unref(tex);
          g_object_unref(reg);
        },
        s.get());

    mpv_observe_property(s->mpv, 1, "pause", MPV_FORMAT_FLAG);
    mpv_observe_property(s->mpv, 2, "time-pos", MPV_FORMAT_DOUBLE);
    mpv_observe_property(s->mpv, 3, "duration", MPV_FORMAT_DOUBLE);
    mpv_observe_property(s->mpv, 4, "volume", MPV_FORMAT_DOUBLE);
    mpv_observe_property(s->mpv, 5, "dwidth", MPV_FORMAT_INT64);
    mpv_observe_property(s->mpv, 6, "dheight", MPV_FORMAT_INT64);
    mpv_observe_property(s->mpv, 7, "eof-reached", MPV_FORMAT_FLAG);

    s->event_thread = std::thread(RunEventLoop, s);
    ctx->active = s;

    int64_t tex_id = fl_texture_get_id(FL_TEXTURE(s->texture));
    fl_method_call_respond_success(call, fl_value_new_int(tex_id), nullptr);
    return;
  }

  if (g_strcmp0(name, "open") == 0) {
    if (!ctx->active || !ctx->active->mpv) {
      fl_method_call_respond_error(call, "MPV", "No active player", nullptr, nullptr);
      return;
    }
    FlValue* path_val = args ? fl_value_lookup_string(args, "path") : nullptr;
    if (!path_val || fl_value_get_type(path_val) != FL_VALUE_TYPE_STRING) {
      fl_method_call_respond_error(call, "MPV", "Missing path", nullptr, nullptr);
      return;
    }
    const gchar* path = fl_value_get_string(path_val);
    FlValue* play_val = fl_value_lookup_string(args, "play");
    const bool play = (play_val && fl_value_get_type(play_val) == FL_VALUE_TYPE_BOOL)
                          ? fl_value_get_bool(play_val)
                          : true;
    ctx->active->stopped.store(false);
    ctx->active->first_frame_emitted.store(false);
    ctx->active->has_w.store(false);
    ctx->active->has_h.store(false);
    ctx->active->eof_reached.store(false);
    ctx->active->paused.store(!play);
    int pause_flag = play ? 0 : 1;
    mpv_set_property_async(ctx->active->mpv, 0, "pause", MPV_FORMAT_FLAG,
                           &pause_flag);
    const char* cmd[] = {"loadfile", path, "replace", nullptr};
    mpv_command_async(ctx->active->mpv, 0, cmd);
    EmitEvent(ctx->active, "playing", fl_value_new_bool(play));
    fl_method_call_respond_success(call, nullptr, nullptr);
    return;
  }

  if (g_strcmp0(name, "playOrPause") == 0) {
    if (ctx->active && ctx->active->mpv && !ctx->active->stopped.load()) {
      if (ctx->active->eof_reached.load()) {
        int unpause = 0;
        ctx->active->eof_reached.store(false);
        ctx->active->paused.store(false);
        const char* seek_cmd[] = {"seek", "0", "absolute", nullptr};
        mpv_command_async(ctx->active->mpv, 0, seek_cmd);
        mpv_set_property_async(ctx->active->mpv, 0, "pause", MPV_FORMAT_FLAG,
                               &unpause);
        EmitEvent(ctx->active, "position", fl_value_new_int(0));
        EmitEvent(ctx->active, "playing", fl_value_new_bool(true));
      } else {
        int next_paused = ctx->active->paused.load() ? 0 : 1;
        ctx->active->paused.store(next_paused != 0);
        mpv_set_property_async(ctx->active->mpv, 0, "pause", MPV_FORMAT_FLAG,
                               &next_paused);
      }
    }
    fl_method_call_respond_success(call, nullptr, nullptr);
    return;
  }

  if (g_strcmp0(name, "seek") == 0) {
    if (ctx->active && ctx->active->mpv) {
      FlValue* ms_val = args ? fl_value_lookup_string(args, "ms") : nullptr;
      int64_t ms = (ms_val && fl_value_get_type(ms_val) == FL_VALUE_TYPE_INT)
                       ? fl_value_get_int(ms_val)
                       : 0;
      double secs = static_cast<double>(ms) / 1000.0;
      char buf[G_ASCII_DTOSTR_BUF_SIZE];
      g_ascii_formatd(buf, sizeof(buf), "%.3f", secs);
      const char* cmd[] = {"seek", buf, "absolute", nullptr};
      mpv_command_async(ctx->active->mpv, 0, cmd);
    }
    fl_method_call_respond_success(call, nullptr, nullptr);
    return;
  }

  if (g_strcmp0(name, "setVolume") == 0) {
    if (ctx->active && ctx->active->mpv) {
      FlValue* vol_val = args ? fl_value_lookup_string(args, "volume") : nullptr;
      double vol = 100.0;
      if (vol_val && fl_value_get_type(vol_val) == FL_VALUE_TYPE_FLOAT) {
        vol = fl_value_get_float(vol_val);
      } else if (vol_val && fl_value_get_type(vol_val) == FL_VALUE_TYPE_INT) {
        vol = static_cast<double>(fl_value_get_int(vol_val));
      }
      mpv_set_property_async(ctx->active->mpv, 0, "volume", MPV_FORMAT_DOUBLE, &vol);
    }
    fl_method_call_respond_success(call, nullptr, nullptr);
    return;
  }

  if (g_strcmp0(name, "dispose") == 0) {
    if (ctx->active && ctx->active->mpv) {
      // Stop asynchronously and keep the reused mpv instance alive until plugin shutdown.
      ctx->active->stopped.store(true);
      ctx->active->generation.fetch_add(1);
      ctx->active->paused.store(true);
      ctx->active->eof_reached.store(false);
      ctx->active->first_frame_emitted.store(false);
      ctx->active->has_w.store(false);
      ctx->active->has_h.store(false);
      int pause_flag = 1;
      mpv_set_property_async(ctx->active->mpv, 0, "pause", MPV_FORMAT_FLAG,
                             &pause_flag);
      const char* stop_cmd[] = {"stop", nullptr};
      mpv_command_async(ctx->active->mpv, 0, stop_cmd);
    }
    fl_method_call_respond_success(call, nullptr, nullptr);
    return;
  }

  fl_method_call_respond_not_implemented(call, nullptr);
}

void FreePluginContext(gpointer data) {
  auto* ctx = static_cast<PluginContext*>(data);
  if (ctx->event_channel) {
    fl_event_channel_set_stream_handlers(ctx->event_channel, nullptr, nullptr,
                                         nullptr, nullptr);
  }
  if (ctx->active) {
    DestroyPlayer(ctx->active);
    ctx->active.reset();
  }
  g_clear_object(&ctx->event_channel);
  g_clear_object(&ctx->registrar);
  delete ctx;
}

}  // namespace

void mpv_player_plugin_register_with_registrar(FlPluginRegistrar* registrar) {
  auto* ctx = new PluginContext();
  ctx->registrar =
      FL_TEXTURE_REGISTRAR(g_object_ref(fl_plugin_registrar_get_texture_registrar(registrar)));
  FlBinaryMessenger* messenger = fl_plugin_registrar_get_messenger(registrar);

  g_autoptr(FlStandardMethodCodec) codec = fl_standard_method_codec_new();
  ctx->event_channel = fl_event_channel_new(messenger, kEventChannel, FL_METHOD_CODEC(codec));
  fl_event_channel_set_stream_handlers(ctx->event_channel, OnListen, OnCancel, ctx, nullptr);

  g_autoptr(FlMethodChannel) method_channel =
      fl_method_channel_new(messenger, kMethodChannel, FL_METHOD_CODEC(codec));
  fl_method_channel_set_method_call_handler(method_channel, HandleMethodCall, ctx, FreePluginContext);
}
