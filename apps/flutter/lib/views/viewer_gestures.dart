import 'dart:math' as math;

const double kDismissDistancePx = 140.0;
const double kDismissVelocityPxPerSec = 700.0;

/// Returns the nearest multiple of `π/2` radians relative to [totalRad]
/// so snapping always travels the shortest angular path.
double nearestQuarterTurnRad(double totalRad) {
  const halfPi = math.pi / 2;
  return (totalRad / halfPi).round() * halfPi;
}

/// Normalizes a radian angle to the discrete quarter-turn index `0..3`.
int normalizeQuarterTurns(double totalRad) {
  const halfPi = math.pi / 2;
  return (totalRad / halfPi).round() % 4;
}

/// Returns true when a vertical pull-down drag should close the viewer.
bool shouldDismissOnRelease({
  required double offsetY,
  required double velocityY,
  double distanceThreshold = kDismissDistancePx,
  double velocityThreshold = kDismissVelocityPxPerSec,
}) {
  return offsetY > distanceThreshold || velocityY > velocityThreshold;
}

/// Maps downward drag distance to `[0.0, 1.0]` progress for backdrop fade and scale.
double dismissProgress(double offsetY) => (offsetY / 360.0).clamp(0.0, 1.0);

/// Computes the smooth, continuous scale factor so an image of natural size
/// ([imageW], [imageH]) rotated by [angleRad] always fits cleanly inside
/// ([viewW], [viewH]) without jumping at 45° or zooming into a square.
double rotationFitScale({
  required double viewW,
  required double viewH,
  required double imageW,
  required double imageH,
  required double angleRad,
}) {
  if (viewW <= 0 || viewH <= 0 || imageW <= 0 || imageH <= 0) return 1.0;
  final baseScale = math.min(viewW / imageW, viewH / imageH);
  final fitW = imageW * baseScale;
  final fitH = imageH * baseScale;
  final c = math.cos(angleRad).abs();
  final s = math.sin(angleRad).abs();
  final rotW = fitW * c + fitH * s;
  final rotH = fitW * s + fitH * c;
  return math.min(viewW / rotW, viewH / rotH);
}

/// Computes clamped scale + translation so the scene point currently under
/// ([focalX], [focalY]) stays anchored under the finger/cursor inside a
/// ([viewW], [viewH]) viewport without pulling image edges inward to expose
/// empty margins.
({double scale, double tx, double ty}) computeFocalZoom({
  required double focalX,
  required double focalY,
  required double viewW,
  required double viewH,
  required double targetScale,
  double startScale = 1.0,
  double startTx = 0.0,
  double startTy = 0.0,
  double minScale = 1.0,
  double maxScale = 8.0,
}) {
  final s = targetScale.clamp(minScale, maxScale);
  final safeStartScale = startScale > 0.0 ? startScale : 1.0;
  final sceneX = (focalX - startTx) / safeStartScale;
  final sceneY = (focalY - startTy) / safeStartScale;
  final minTx = -(viewW * (s - 1.0)).clamp(0.0, double.infinity);
  final minTy = -(viewH * (s - 1.0)).clamp(0.0, double.infinity);
  final tx = (focalX - sceneX * s).clamp(minTx, 0.0);
  final ty = (focalY - sceneY * s).clamp(minTy, 0.0);
  return (scale: s, tx: tx, ty: ty);
}

/// Maps vertical drag delta from double-tap-and-drag quick zoom to an
/// exponential zoom scale (drag down = zoom in, drag up = zoom out).
double quickZoomScale({
  required double startScale,
  required double deltaY,
  double pixelsPerE = 220.0,
  double minScale = 1.0,
  double maxScale = 8.0,
}) {
  return (startScale * math.exp(deltaY / pixelsPerE)).clamp(minScale, maxScale);
}
