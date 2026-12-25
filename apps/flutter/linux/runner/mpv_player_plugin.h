#ifndef RUNNER_MPV_PLAYER_PLUGIN_H_
#define RUNNER_MPV_PLAYER_PLUGIN_H_

#include <flutter_linux/flutter_linux.h>

G_BEGIN_DECLS

void mpv_player_plugin_register_with_registrar(FlPluginRegistrar* registrar);

G_END_DECLS

#endif  // RUNNER_MPV_PLAYER_PLUGIN_H_
