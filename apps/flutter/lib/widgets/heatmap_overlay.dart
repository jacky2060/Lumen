import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:material_ui/material_ui.dart';

/// Smooth bilinear-upsampled thermal heatmap overlay rendered over an image
/// using a `ui.Image` built from `(gridW x gridH)` normalized `[0, 1]` patch scores.
class HeatmapOverlay extends StatefulWidget {
  const HeatmapOverlay({
    super.key,
    required this.gridW,
    required this.gridH,
    required this.values,
    this.opacity = 0.55,
  });

  final int gridW;
  final int gridH;
  final List<double> values;
  final double opacity;

  @override
  State<HeatmapOverlay> createState() => _HeatmapOverlayState();
}

class _HeatmapOverlayState extends State<HeatmapOverlay> {
  ui.Image? _image;
  int _buildGen = 0;

  @override
  void initState() {
    super.initState();
    unawaited(_rebuildImage());
  }

  @override
  void didUpdateWidget(covariant HeatmapOverlay oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.gridW != widget.gridW ||
        oldWidget.gridH != widget.gridH ||
        oldWidget.values != widget.values) {
      unawaited(_rebuildImage());
    }
  }

  @override
  void dispose() {
    _image?.dispose();
    super.dispose();
  }

  Future<void> _rebuildImage() async {
    final gen = ++_buildGen;
    final w = widget.gridW;
    final h = widget.gridH;
    final vals = widget.values;
    if (w <= 0 || h <= 0 || vals.length < w * h) {
      if (mounted) {
        _image?.dispose();
        setState(() => _image = null);
      }
      return;
    }

    // Flutter's `decodeImageFromPixels(PixelFormat.rgba8888)` composites using
    // **premultiplied alpha**. Without premultiplying, transparent pixels with
    // non-zero RGB (e.g. `(0, 210, 240, 0)`) add their color onto the image!
    const floor = 0.40;
    final rgba = Uint8List(w * h * 4);
    for (var i = 0; i < w * h; i++) {
      final t = vals[i].clamp(0.0, 1.0);
      final off = i * 4;
      if (t <= floor) {
        // Explicit transparent black (0, 0, 0, 0).
        continue;
      }
      final normA = (t - floor) / (1.0 - floor);
      final a = (math.pow(normA, 1.4) * 255).round().clamp(0, 255);
      final (r, g, b) = _heatColor(t);
      rgba[off] = (r * a) ~/ 255;
      rgba[off + 1] = (g * a) ~/ 255;
      rgba[off + 2] = (b * a) ~/ 255;
      rgba[off + 3] = a;
    }

    final completer = Completer<ui.Image>();
    ui.decodeImageFromPixels(
      rgba,
      w,
      h,
      ui.PixelFormat.rgba8888,
      (img) => completer.complete(img),
    );
    final img = await completer.future;
    if (!mounted || gen != _buildGen) {
      img.dispose();
      return;
    }
    _image?.dispose();
    setState(() => _image = img);
  }

  static (int, int, int) _heatColor(double t) {
    final k = ((t - 0.40) / 0.60).clamp(0.0, 1.0);
    if (k < 0.45) {
      final s = k / 0.45;
      return ((s * 255).round(), (210 + s * 35).round(), ((1 - s) * 240).round());
    }
    final s = (k - 0.45) / 0.55;
    return (255, ((1 - s) * 245).round(), 0);
  }

  @override
  Widget build(BuildContext context) {
    final img = _image;
    if (img == null) return const SizedBox.shrink();
    return IgnorePointer(
      child: Opacity(
        opacity: widget.opacity.clamp(0.0, 1.0),
        child: RawImage(
          image: img,
          fit: BoxFit.fill,
          filterQuality: FilterQuality.medium,
        ),
      ),
    );
  }
}
