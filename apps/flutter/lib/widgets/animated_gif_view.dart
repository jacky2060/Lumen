import 'dart:async';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:material_ui/material_ui.dart';

/// Matches browser GIF timing behavior: degenerate delays (< 20 ms) fall back to 100 ms.
Duration normalizeGifFrameDuration(Duration raw) {
  if (raw.inMilliseconds < 20) {
    return const Duration(milliseconds: 100);
  }
  return raw;
}

/// Renders an animated GIF directly via `ui.instantiateImageCodec` + `Timer` + `RawImage`
/// so multi-frame playback works deterministically on Linux desktop while preserving
/// ViewerOverlay's zoom, pan, rotate, and copy gestures.
class AnimatedGifView extends StatefulWidget {
  const AnimatedGifView({
    super.key,
    required this.path,
    this.fallbackThumbPath = '',
    this.fit = BoxFit.contain,
    this.errorBuilder,
  });

  final String path;
  final String fallbackThumbPath;
  final BoxFit fit;
  final Widget Function(BuildContext context, Object error)? errorBuilder;

  @override
  State<AnimatedGifView> createState() => _AnimatedGifViewState();
}

class _AnimatedGifViewState extends State<AnimatedGifView> {
  ui.Codec? _codec;
  ui.Image? _frame;
  Timer? _timer;
  Object? _error;
  int _gen = 0;
  int _framesEmitted = 0;

  @override
  void initState() {
    super.initState();
    unawaited(_load());
  }

  @override
  void didUpdateWidget(covariant AnimatedGifView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.path != widget.path) {
      unawaited(_load());
    }
  }

  @override
  void dispose() {
    _gen++;
    _resetResources();
    super.dispose();
  }

  void _resetResources() {
    _timer?.cancel();
    _timer = null;
    _codec?.dispose();
    _codec = null;
    _frame?.dispose();
    _frame = null;
    _framesEmitted = 0;
  }

  Future<void> _load() async {
    final gen = ++_gen;
    _resetResources();
    if (mounted) {
      setState(() => _error = null);
    }

    try {
      final bytes = await File(widget.path).readAsBytes();
      if (!mounted || gen != _gen) return;
      final codec = await ui.instantiateImageCodec(bytes);
      if (!mounted || gen != _gen) {
        codec.dispose();
        return;
      }
      _codec = codec;
      await _advanceFrame(gen);
    } catch (e) {
      if (!mounted || gen != _gen) return;
      setState(() => _error = e);
    }
  }

  Future<void> _advanceFrame(int gen) async {
    final codec = _codec;
    if (!mounted || gen != _gen || codec == null) return;

    try {
      final frameInfo = await codec.getNextFrame();
      if (!mounted || gen != _gen) {
        frameInfo.image.dispose();
        return;
      }

      final previous = _frame;
      setState(() {
        _frame = frameInfo.image;
        _framesEmitted++;
      });
      if (previous != null) {
        WidgetsBinding.instance.addPostFrameCallback((_) {
          previous.dispose();
        });
      }

      if (codec.frameCount <= 1) {
        return;
      }
      final completedCycles = _framesEmitted ~/ codec.frameCount;
      final shouldContinue =
          codec.repetitionCount < 0 || completedCycles <= codec.repetitionCount;
      if (!shouldContinue) {
        return;
      }

      final delay = normalizeGifFrameDuration(frameInfo.duration);
      _timer?.cancel();
      _timer = Timer(delay, () => unawaited(_advanceFrame(gen)));
    } catch (e) {
      if (!mounted || gen != _gen) return;
      setState(() => _error = e);
    }
  }

  @override
  Widget build(BuildContext context) {
    final err = _error;
    if (err != null) {
      return widget.errorBuilder?.call(context, err) ?? const SizedBox.shrink();
    }
    final frame = _frame;
    if (frame != null) {
      return RawImage(
        image: frame,
        fit: widget.fit,
        filterQuality: FilterQuality.medium,
      );
    }
    if (widget.fallbackThumbPath.isNotEmpty) {
      return Image.file(
        File(widget.fallbackThumbPath),
        fit: widget.fit,
        gaplessPlayback: true,
        errorBuilder: (_, _, _) => const SizedBox.shrink(),
      );
    }
    return const SizedBox.shrink();
  }
}
