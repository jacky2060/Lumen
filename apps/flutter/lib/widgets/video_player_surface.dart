import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

String formatDuration(Duration d) {
  final totalSecs = d.inSeconds.clamp(0, 359999);
  final hours = totalSecs ~/ 3600;
  final mins = (totalSecs % 3600) ~/ 60;
  final secs = totalSecs % 60;
  String two(int n) => n.toString().padLeft(2, '0');
  if (hours > 0) return '$hours:${two(mins)}:${two(secs)}';
  return '${two(mins)}:${two(secs)}';
}

class VideoPlaybackState {
  const VideoPlaybackState({
    this.playing = false,
    this.muted = false,
    this.position = Duration.zero,
    this.duration = Duration.zero,
    this.aspectRatio = 16 / 9,
  });

  final bool playing;
  final bool muted;
  final Duration position;
  final Duration duration;
  final double aspectRatio;

  VideoPlaybackState copyWith({
    bool? playing,
    bool? muted,
    Duration? position,
    Duration? duration,
    double? aspectRatio,
  }) =>
      VideoPlaybackState(
        playing: playing ?? this.playing,
        muted: muted ?? this.muted,
        position: position ?? this.position,
        duration: duration ?? this.duration,
        aspectRatio: aspectRatio ?? this.aspectRatio,
      );
}

class VideoTransport {
  const VideoTransport({
    required this.state,
    required this.togglePlay,
    required this.toggleMute,
    required this.seekTo,
  });

  final ValueListenable<VideoPlaybackState> state;
  final VoidCallback togglePlay;
  final VoidCallback toggleMute;
  final ValueChanged<Duration> seekTo;
}

/// Unified native video surface backed by direct libmpv (Linux FlTextureGL)
/// and Media3 ExoPlayer (Android SurfaceTexture) over a shared channel.
class VideoPlayerSurface extends StatefulWidget {
  const VideoPlayerSurface({
    super.key,
    required this.path,
    required this.fallbackThumbPath,
    required this.isActive,
    required this.onOpenExternal,
    this.initialAspectRatio,
    this.controlsVisible = true,
    this.controlsFadeDuration = const Duration(milliseconds: 180),
    this.onTapVideo,
    this.onControlsReady,
    this.showBuiltinControls = true,
    this.onTransportReady,
    this.onTransportDisposed,
  });

  final String path;
  final String fallbackThumbPath;
  final bool isActive;
  final VoidCallback onOpenExternal;
  final double? initialAspectRatio;
  final bool controlsVisible;
  final Duration controlsFadeDuration;
  final VoidCallback? onTapVideo;
  final void Function(VoidCallback togglePlay, VoidCallback toggleMute)? onControlsReady;
  final bool showBuiltinControls;
  final ValueChanged<VideoTransport>? onTransportReady;
  final VoidCallback? onTransportDisposed;

  @override
  State<VideoPlayerSurface> createState() => _VideoPlayerSurfaceState();
}

class _VideoPlayerSurfaceState extends State<VideoPlayerSurface> {
  static const MethodChannel _method = MethodChannel('io.github.jacky2060.lumen/video');
  static const EventChannel _events = EventChannel('io.github.jacky2060.lumen/video_events');

  static int _globalGen = 0;
  static Future<void> _opQueue = Future.value();

  static Future<T> _enqueue<T>(Future<T> Function() fn) {
    final completer = Completer<T>();
    _opQueue = _opQueue.then((_) async {
      try {
        completer.complete(await fn());
      } catch (e, st) {
        completer.completeError(e, st);
      }
    });
    return completer.future;
  }

  int? _textureId;
  int _myGen = 0;
  bool _hasFirstFrame = false;
  Timer? _activateTimer;
  StreamSubscription? _eventSub;
  late final ValueNotifier<VideoPlaybackState> _state;
  String? _error;

  double get _initialAspect =>
      (widget.initialAspectRatio != null && widget.initialAspectRatio! > 0)
          ? widget.initialAspectRatio!
          : 16 / 9;

  @override
  void initState() {
    super.initState();
    _state = ValueNotifier(VideoPlaybackState(aspectRatio: _initialAspect));
    if (widget.isActive) {
      _scheduleInit();
    }
  }

  @override
  void didUpdateWidget(covariant VideoPlayerSurface oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.isActive && !oldWidget.isActive) {
      _scheduleInit();
    } else if (!widget.isActive && oldWidget.isActive) {
      _disposePlayer(releaseNative: true);
    } else if (widget.isActive && widget.path != oldWidget.path) {
      _disposePlayer(releaseNative: false);
      _scheduleInit();
    }
  }

  void _scheduleInit() {
    _activateTimer?.cancel();
    // Brief debounce so swiping quickly past videos doesn't stall decoding every intermediate clip.
    _activateTimer = Timer(const Duration(milliseconds: 120), () {
      if (mounted && widget.isActive) {
        unawaited(_initPlayer());
      }
    });
  }

  Future<void> _initPlayer() async {
    _disposePlayer(releaseNative: false);
    final gen = ++_globalGen;
    _myGen = gen;
    _hasFirstFrame = false;
    if (mounted) {
      setState(() => _error = null);
    } else {
      _error = null;
    }
    _state.value = VideoPlaybackState(aspectRatio: _initialAspect);
    _eventSub = _events.receiveBroadcastStream().listen((raw) {
      if (_myGen == gen && _globalGen == gen) _onEvent(raw);
    }, onError: (Object err) {
      if (mounted && _myGen == gen && _globalGen == gen) {
        setState(() => _error = err.toString());
      }
    });
    try {
      final texId = await _enqueue(() async {
        if (!mounted || !widget.isActive || _myGen != gen || _globalGen != gen) {
          return null;
        }
        final id = await _method.invokeMethod<int>('create');
        if (!mounted || !widget.isActive || _myGen != gen || _globalGen != gen) {
          return null;
        }
        await _method.invokeMethod('open', {'path': widget.path, 'play': true});
        return id;
      });
      if (!mounted || !widget.isActive || _myGen != gen || _globalGen != gen || texId == null) {
        return;
      }
      setState(() => _textureId = texId);
      widget.onControlsReady?.call(togglePlay, toggleMute);
      widget.onTransportReady?.call(
        VideoTransport(
          state: _state,
          togglePlay: togglePlay,
          toggleMute: toggleMute,
          seekTo: seekTo,
        ),
      );
    } catch (e) {
      if (mounted && _myGen == gen && _globalGen == gen) {
        setState(() => _error = e.toString());
      }
    }
  }

  void _onEvent(dynamic raw) {
    if (raw is! Map) return;
    final type = raw['type'] as String?;
    final value = raw['value'];
    final cur = _state.value;
    switch (type) {
      case 'playing':
        if (value is bool) _state.value = cur.copyWith(playing: value);
      case 'position':
        if (value is num) {
          _state.value = cur.copyWith(position: Duration(milliseconds: value.toInt()));
        }
      case 'duration':
        if (value is num) {
          _state.value = cur.copyWith(duration: Duration(milliseconds: value.toInt()));
        }
      case 'volume':
        if (value is num) _state.value = cur.copyWith(muted: value <= 0.01);
      case 'firstFrame':
        if (mounted && !_hasFirstFrame) {
          setState(() => _hasFirstFrame = true);
        }
      case 'size':
        if (value is Map) {
          final w = (value['w'] as num?)?.toDouble() ?? 0;
          final h = (value['h'] as num?)?.toDouble() ?? 0;
          if (w > 0 && h > 0) {
            _state.value = cur.copyWith(aspectRatio: w / h);
          }
        }
      case 'error':
        if (mounted && value != null) {
          setState(() => _error = value.toString());
        }
    }
  }

  void _disposePlayer({required bool releaseNative}) {
    _activateTimer?.cancel();
    _activateTimer = null;
    unawaited(_eventSub?.cancel());
    _eventSub = null;
    final wasOwner = _myGen != 0 && _myGen == _globalGen;
    _myGen = 0;
    _hasFirstFrame = false;
    _textureId = null;
    if (releaseNative && wasOwner) {
      final expectedGen = _globalGen;
      unawaited(
        _enqueue(() async {
          if (_globalGen == expectedGen) {
            await _method.invokeMethod('dispose').catchError((_) {});
          }
        }),
      );
    }
    _state.value = VideoPlaybackState(aspectRatio: _initialAspect);
    widget.onTransportDisposed?.call();
  }

  void togglePlay() {
    if (_textureId != null) {
      unawaited(_method.invokeMethod('playOrPause').catchError((_) {}));
    }
  }

  void toggleMute() {
    if (_textureId != null) {
      final nextVol = _state.value.muted ? 100.0 : 0.0;
      unawaited(_method.invokeMethod('setVolume', {'volume': nextVol}).catchError((_) {}));
    }
  }

  void seekTo(Duration position) {
    if (_textureId != null) {
      unawaited(
        _method.invokeMethod('seek', {'ms': position.inMilliseconds}).catchError((_) {}),
      );
    }
  }

  @override
  void dispose() {
    _disposePlayer(releaseNative: true);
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
            Positioned.fill(
              child: Opacity(
                opacity: 0.65,
                child: Image.file(File(widget.fallbackThumbPath), fit: BoxFit.contain),
              ),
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
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  alignment: WrapAlignment.center,
                  children: [
                    OutlinedButton(
                      onPressed: () => unawaited(_initPlayer()),
                      child: const Text('Retry'),
                    ),
                    FilledButton(
                      onPressed: widget.onOpenExternal,
                      child: const Text('Open externally'),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
      );
    }

    final texId = _textureId;
    final showVideo = widget.isActive && texId != null;

    return Stack(
      children: [
        if (showVideo)
          Positioned.fill(
            child: GestureDetector(
              behavior: HitTestBehavior.opaque,
              onTap: widget.onTapVideo ?? togglePlay,
              child: Center(
                child: ValueListenableBuilder<VideoPlaybackState>(
                  valueListenable: _state,
                  builder: (context, st, _) => AspectRatio(
                    aspectRatio: st.aspectRatio,
                    child: ClipRect(child: Texture(textureId: texId)),
                  ),
                ),
              ),
            ),
          ),
        // Keep the crisp poster on an opaque black backdrop until the first video
        // frame actually renders so the reused native texture never peeks through
        // the letterbox bars on aspect-ratio changes.
        if (!showVideo || !_hasFirstFrame)
          Positioned.fill(
            child: IgnorePointer(
              child: ColoredBox(
                color: Colors.black,
                child: Stack(
                  alignment: Alignment.center,
                  children: [
                    if (widget.fallbackThumbPath.isNotEmpty)
                      Positioned.fill(
                        child: Image.file(File(widget.fallbackThumbPath), fit: BoxFit.contain),
                      )
                    else
                      const Icon(Icons.play_circle_outline_rounded, size: 64, color: Colors.white54),
                    if (widget.isActive && !showVideo)
                      const CircularProgressIndicator(strokeWidth: 2.5),
                  ],
                ),
              ),
            ),
          ),
        if (showVideo && widget.showBuiltinControls)
          Positioned(
            left: 0,
            right: 0,
            bottom: 56 + MediaQuery.paddingOf(context).bottom,
            child: AnimatedOpacity(
              duration: widget.controlsFadeDuration,
              opacity: widget.controlsVisible ? 1.0 : 0.0,
              child: IgnorePointer(
                ignoring: !widget.controlsVisible,
                child: ValueListenableBuilder<VideoPlaybackState>(
                  valueListenable: _state,
                  builder: (context, st, _) {
                    final maxMs = st.duration.inMilliseconds.toDouble();
                    final curMs = st.position.inMilliseconds.toDouble().clamp(0.0, maxMs > 0 ? maxMs : 1.0);
                    return Container(
                      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 2),
                      decoration: const BoxDecoration(
                        color: Color(0xCC101116),
                        border: Border(top: BorderSide(color: Colors.white10)),
                      ),
                      child: Center(
                        child: ConstrainedBox(
                          constraints: const BoxConstraints(maxWidth: 720),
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
                                          _method
                                              .invokeMethod('seek', {'ms': v.round()})
                                              .catchError((_) {}),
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
                        ),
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
