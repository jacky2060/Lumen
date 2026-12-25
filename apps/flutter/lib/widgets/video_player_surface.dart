import 'dart:async';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:media_kit/media_kit.dart';
import 'package:media_kit_video/media_kit_video.dart';

String formatDuration(Duration d) {
  final totalSecs = d.inSeconds.clamp(0, 359999);
  final hours = totalSecs ~/ 3600;
  final mins = (totalSecs % 3600) ~/ 60;
  final secs = totalSecs % 60;
  String two(int n) => n.toString().padLeft(2, '0');
  if (hours > 0) return '$hours:${two(mins)}:${two(secs)}';
  return '${two(mins)}:${two(secs)}';
}

class _PlaybackState {
  const _PlaybackState({
    this.playing = false,
    this.muted = false,
    this.position = Duration.zero,
    this.duration = Duration.zero,
  });

  final bool playing;
  final bool muted;
  final Duration position;
  final Duration duration;

  _PlaybackState copyWith({
    bool? playing,
    bool? muted,
    Duration? position,
    Duration? duration,
  }) =>
      _PlaybackState(
        playing: playing ?? this.playing,
        muted: muted ?? this.muted,
        position: position ?? this.position,
        duration: duration ?? this.duration,
      );
}

class VideoPlayerSurface extends StatefulWidget {
  const VideoPlayerSurface({
    super.key,
    required this.path,
    required this.fallbackThumbPath,
    required this.isActive,
    required this.onOpenExternal,
    this.onControlsReady,
  });

  final String path;
  final String fallbackThumbPath;
  final bool isActive;
  final VoidCallback onOpenExternal;
  final void Function(VoidCallback togglePlay, VoidCallback toggleMute)? onControlsReady;

  @override
  State<VideoPlayerSurface> createState() => _VideoPlayerSurfaceState();
}

class _VideoPlayerSurfaceState extends State<VideoPlayerSurface> {
  Player? _player;
  VideoController? _controller;
  final List<StreamSubscription> _subs = [];
  // Isolate high-frequency playback updates so the Video widget itself never rebuilds per frame.
  final ValueNotifier<_PlaybackState> _state = ValueNotifier(const _PlaybackState());
  String? _error;

  @override
  void initState() {
    super.initState();
    if (widget.isActive) {
      _initPlayer();
    }
  }

  @override
  void didUpdateWidget(covariant VideoPlayerSurface oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.isActive && !oldWidget.isActive) {
      _initPlayer();
    } else if (!widget.isActive && oldWidget.isActive) {
      _disposePlayer();
    } else if (widget.isActive && widget.path != oldWidget.path) {
      _disposePlayer();
      _initPlayer();
    }
  }

  void _initPlayer() {
    final player = Player(
      configuration: const PlayerConfiguration(
        osc: false,
      ),
    );
    // Disable unused mpv Lua/ytdl hooks for local gallery media.
    final platform = player.platform;
    if (platform is NativePlayer) {
      unawaited(platform.setProperty('ytdl', 'no'));
      unawaited(platform.setProperty('load-scripts', 'no'));
    }
    final controller = VideoController(
      player,
      configuration: VideoControllerConfiguration(
        // Use VAAPI copy-back (Intel/AMD Mesa) before fallback; avoids slow pure-CPU decode & VDPAU probe.
        hwdec: Platform.isLinux ? 'vaapi-copy,auto-copy' : null,
      ),
    );
    _player = player;
    _controller = controller;
    _error = null;
    _state.value = const _PlaybackState();

    _subs.addAll([
      player.stream.playing.listen((v) {
        _state.value = _state.value.copyWith(playing: v);
      }),
      player.stream.position.listen((v) {
        _state.value = _state.value.copyWith(position: v);
      }),
      player.stream.duration.listen((v) {
        _state.value = _state.value.copyWith(duration: v);
      }),
      player.stream.volume.listen((v) {
        _state.value = _state.value.copyWith(muted: v <= 0.01);
      }),
      player.stream.error.listen((err) {
        if (mounted && err.isNotEmpty) {
          setState(() => _error = err);
        }
      }),
    ]);

    unawaited(player.open(Media(widget.path), play: true));
    widget.onControlsReady?.call(togglePlay, toggleMute);
  }

  void _disposePlayer() {
    for (final s in _subs) {
      unawaited(s.cancel());
    }
    _subs.clear();
    final p = _player;
    _player = null;
    _controller = null;
    _state.value = const _PlaybackState();
    if (p != null) {
      unawaited(p.dispose());
    }
  }

  void togglePlay() {
    final p = _player;
    if (p != null) unawaited(p.playOrPause());
  }

  void toggleMute() {
    final p = _player;
    if (p != null) unawaited(p.setVolume(_state.value.muted ? 100.0 : 0.0));
  }

  @override
  void dispose() {
    _disposePlayer();
    _state.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_error != null) {
      return Stack(
        alignment: Alignment.center,
        children: [
          if (widget.fallbackThumbPath.isNotEmpty)
            Opacity(
              opacity: 0.65,
              child: Image.file(File(widget.fallbackThumbPath), fit: BoxFit.contain),
            ),
          Container(
            padding: const EdgeInsets.all(18),
            constraints: const BoxConstraints(maxWidth: 340),
            decoration: BoxDecoration(
              color: const Color(0xD91B1D24),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(color: Colors.white24),
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Text(
                  'Could not play video in-app',
                  style: TextStyle(color: Color(0xFFF0F1F6), fontWeight: FontWeight.w600),
                ),
                const SizedBox(height: 6),
                Text(
                  _error!,
                  maxLines: 3,
                  overflow: TextOverflow.ellipsis,
                  textAlign: TextAlign.center,
                  style: const TextStyle(color: Colors.white70, fontSize: 11),
                ),
                const SizedBox(height: 12),
                FilledButton(
                  onPressed: widget.onOpenExternal,
                  child: const Text('Open externally'),
                ),
              ],
            ),
          ),
        ],
      );
    }

    final controller = _controller;
    if (!widget.isActive || controller == null) {
      return Center(
        child: widget.fallbackThumbPath.isNotEmpty
            ? Image.file(File(widget.fallbackThumbPath), fit: BoxFit.contain)
            : const Icon(Icons.play_circle_outline_rounded, size: 64, color: Colors.white54),
      );
    }

    return Stack(
      children: [
        Positioned.fill(
          child: GestureDetector(
            onTap: togglePlay,
            child: Center(
              child: Video(
                controller: controller,
                controls: NoVideoControls,
              ),
            ),
          ),
        ),
        Positioned(
          left: 16,
          right: 16,
          bottom: 84,
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 560),
              child: ValueListenableBuilder<_PlaybackState>(
                valueListenable: _state,
                builder: (context, st, _) {
                  final maxMs = st.duration.inMilliseconds.toDouble();
                  final curMs = st.position.inMilliseconds.toDouble().clamp(0.0, maxMs > 0 ? maxMs : 1.0);
                  return Container(
                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                    decoration: BoxDecoration(
                      color: const Color(0xD91B1D24),
                      borderRadius: BorderRadius.circular(999),
                      border: Border.all(color: Colors.white12),
                    ),
                    child: Row(
                      children: [
                        IconButton(
                          visualDensity: VisualDensity.compact,
                          tooltip: st.playing ? 'Pause (Space)' : 'Play (Space)',
                          icon: Icon(
                            st.playing ? Icons.pause_rounded : Icons.play_arrow_rounded,
                            color: const Color(0xFFF0F1F6),
                          ),
                          onPressed: togglePlay,
                        ),
                        Text(
                          formatDuration(st.position),
                          style: const TextStyle(color: Colors.white70, fontSize: 11),
                        ),
                        Expanded(
                          child: SliderTheme(
                            data: SliderTheme.of(context).copyWith(
                              trackHeight: 3,
                              thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 6),
                            ),
                            child: Slider(
                              value: maxMs > 0 ? curMs : 0.0,
                              max: maxMs > 0 ? maxMs : 1.0,
                              onChanged: maxMs > 0
                                  ? (v) => unawaited(
                                        _player?.seek(Duration(milliseconds: v.round())),
                                      )
                                  : null,
                            ),
                          ),
                        ),
                        Text(
                          formatDuration(st.duration),
                          style: const TextStyle(color: Colors.white70, fontSize: 11),
                        ),
                        IconButton(
                          visualDensity: VisualDensity.compact,
                          tooltip: st.muted ? 'Unmute (M)' : 'Mute (M)',
                          icon: Icon(
                            st.muted ? Icons.volume_off_rounded : Icons.volume_up_rounded,
                            color: const Color(0xFFF0F1F6),
                            size: 20,
                          ),
                          onPressed: toggleMute,
                        ),
                      ],
                    ),
                  );
                },
              ),
            ),
          ),
        ),
      ],
    );
  }
}
