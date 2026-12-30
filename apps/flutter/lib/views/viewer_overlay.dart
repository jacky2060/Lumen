import 'dart:async';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/rust/api.dart' as rust;
import '../state/lumen_state.dart';
import '../widgets/animated_gif_view.dart';
import '../widgets/asset_grid.dart';
import '../widgets/heatmap_overlay.dart';
import '../widgets/video_player_surface.dart';
import 'viewer_gestures.dart';

class ViewerOverlay extends StatefulWidget {
  const ViewerOverlay({super.key});

  @override
  State<ViewerOverlay> createState() => _ViewerOverlayState();
}

class _ViewerOverlayState extends State<ViewerOverlay>
    with TickerProviderStateMixin {
  late PageController _pageCtrl;
  late final AnimationController _snapCtrl;
  late final AnimationController _dismissCtrl;
  late final AnimationController _zoomCtrl;
  Animation<double>? _snapAnim;
  Animation<double>? _dismissAnim;
  Animation<Matrix4>? _zoomAnim;

  bool _showInfo = false;
  bool _showHeatmap = false;
  double _heatmapOpacity = 0.60;
  final Map<String, rust.FrbHeatmap?> _heatmapCache = {};
  String? _heatmapLoadingKey;
  bool _chromeVisible = true;
  double _quarterTurns = 0;
  double? _displayAngleRad;
  bool _isMultiTouchGesture = false;
  bool _isQuickZooming = false;
  final Set<int> _activePointerIds = <int>{};

  // Single-tap / double-tap / quick-zoom (double-tap-and-drag) tracking
  DateTime? _tapDownTime;
  Offset _tapDownPos = Offset.zero;
  bool _tapMoved = false;
  bool _hadMultiTouchInGesture = false;
  DateTime? _lastTapUpTime;
  Offset _lastTapUpPos = Offset.zero;
  Timer? _pendingSingleTapTimer;
  bool _secondTapActive = false;
  Offset _quickZoomFocal = Offset.zero;
  Offset _quickZoomStartPos = Offset.zero;
  double _quickZoomStartScale = 1.0;
  Offset _quickZoomStartTranslation = Offset.zero;

  final TransformationController _txCtrl = TransformationController();
  final FocusNode _viewerFocusNode = FocusNode(debugLabel: 'ViewerOverlay');
  double _currentScale = 1.0;
  double _dismissOffsetY = 0.0;
  double _snapTargetRad = 0.0;

  final Map<int, (VoidCallback play, VoidCallback mute)> _videoControls = {};
  final Map<int, VideoTransport> _videoTransports = {};
  DateTime? _lastKeyStepAt;

  double get _currentAngleRad =>
      _displayAngleRad ?? (_quarterTurns * math.pi / 2);

  bool get _shouldLockPager =>
      _currentScale > 1.01 ||
      _activePointerIds.length >= 2 ||
      _isMultiTouchGesture ||
      _secondTapActive ||
      _isQuickZooming ||
      _dismissOffsetY > 0.0;

  bool get _canDragToDismiss =>
      _currentScale <= 1.02 &&
      _activePointerIds.length <= 1 &&
      !_isMultiTouchGesture &&
      !_secondTapActive &&
      !_isQuickZooming;

  @override
  void initState() {
    super.initState();
    final s = context.read<LumenState>();
    _pageCtrl = PageController(initialPage: s.viewerIndex);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && ModalRoute.of(context)?.isCurrent == true) {
        _viewerFocusNode.requestFocus();
      }
    });

    _snapCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 220),
    )
      ..addListener(() {
        final anim = _snapAnim;
        if (anim != null && mounted) {
          setState(() => _displayAngleRad = anim.value);
        }
      })
      ..addStatusListener((status) {
        if (status == AnimationStatus.completed && mounted) {
          setState(() {
            _quarterTurns = normalizeQuarterTurns(_snapTargetRad).toDouble();
            _displayAngleRad = null;
          });
        }
      });

    _dismissCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 220),
    )..addListener(() {
        final anim = _dismissAnim;
        if (anim != null && mounted) {
          setState(() => _dismissOffsetY = anim.value);
        }
      });

    _zoomCtrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 220),
    )..addListener(() {
        final anim = _zoomAnim;
        if (anim != null && mounted) {
          _txCtrl.value = anim.value;
          final nextScale = _txCtrl.value.getMaxScaleOnAxis();
          if ((nextScale > 1.01) != (_currentScale > 1.01) ||
              (nextScale - _currentScale).abs() > 0.01) {
            setState(() => _currentScale = nextScale);
          } else {
            _currentScale = nextScale;
          }
        }
      });
  }

  void _applySystemUi() {
    if (!Platform.isAndroid) return;
    if (_chromeVisible) {
      unawaited(SystemChrome.setEnabledSystemUIMode(SystemUiMode.edgeToEdge));
    } else {
      unawaited(SystemChrome.setEnabledSystemUIMode(SystemUiMode.immersiveSticky));
    }
  }

  @override
  void dispose() {
    if (Platform.isAndroid) {
      unawaited(SystemChrome.setEnabledSystemUIMode(SystemUiMode.edgeToEdge));
    }
    _pendingSingleTapTimer?.cancel();
    _viewerFocusNode.dispose();
    _zoomCtrl.dispose();
    _snapCtrl.dispose();
    _dismissCtrl.dispose();
    _pageCtrl.dispose();
    _txCtrl.dispose();
    super.dispose();
  }

  void _cancelTapState() {
    _pendingSingleTapTimer?.cancel();
    _pendingSingleTapTimer = null;
    _tapDownTime = null;
    _lastTapUpTime = null;
    if (_secondTapActive || _isQuickZooming) {
      if (mounted) {
        setState(() {
          _secondTapActive = false;
          _isQuickZooming = false;
        });
      } else {
        _secondTapActive = false;
        _isQuickZooming = false;
      }
    }
  }

  void _animateMatrixTo(Matrix4 target) {
    _zoomCtrl.stop();
    _zoomAnim = Matrix4Tween(begin: _txCtrl.value.clone(), end: target).animate(
      CurvedAnimation(parent: _zoomCtrl, curve: Curves.easeOutCubic),
    );
    _zoomCtrl.forward(from: 0.0);
  }

  void _resetTransform() {
    _zoomCtrl.stop();
    _snapCtrl.stop();
    _dismissCtrl.stop();
    _pendingSingleTapTimer?.cancel();
    _pendingSingleTapTimer = null;
    setState(() {
      _quarterTurns = 0;
      _displayAngleRad = null;
      _isMultiTouchGesture = false;
      _isQuickZooming = false;
      _secondTapActive = false;
      _lastTapUpTime = null;
      _activePointerIds.clear();
      _hadMultiTouchInGesture = false;
      _currentScale = 1.0;
      _dismissOffsetY = 0.0;
      _txCtrl.value = Matrix4.identity();
    });
  }

  void _ensureHeatmapLoaded(LumenState s, rust.FrbAsset asset) {
    if (!_showHeatmap || asset.isVideo || !s.isColQwenSearchHit(asset.id)) return;
    final key = '${asset.id}:${s.searchQuery}';
    if (_heatmapCache.containsKey(key) || _heatmapLoadingKey == key) return;
    setState(() => _heatmapLoadingKey = key);
    unawaited(
      s.fetchSearchHeatmap(asset.id).then((hm) {
        if (!mounted) return;
        setState(() {
          _heatmapCache[key] = hm;
          if (_heatmapLoadingKey == key) {
            _heatmapLoadingKey = null;
          }
        });
      }),
    );
  }

  void _toggleChrome() {
    if (!mounted) return;
    setState(() => _chromeVisible = !_chromeVisible);
    _applySystemUi();
  }

  void _animateRotationTo(double fromRad, double targetRad) {
    _snapCtrl.stop();
    _snapTargetRad = targetRad;
    _snapAnim = Tween<double>(begin: fromRad, end: targetRad).animate(
      CurvedAnimation(parent: _snapCtrl, curve: Curves.easeOutCubic),
    );
    _displayAngleRad = fromRad;
    _snapCtrl.forward(from: 0.0);
  }

  void _rotate90() {
    final fromRad = _currentAngleRad;
    final targetRad = nearestQuarterTurnRad(fromRad) + (math.pi / 2);
    setState(() {
      _currentScale = 1.0;
      _txCtrl.value = Matrix4.identity();
    });
    _animateRotationTo(fromRad, targetRad);
  }

  void _springDismissBack() {
    _dismissCtrl.stop();
    if (_dismissOffsetY <= 0.0) return;
    _dismissAnim = Tween<double>(begin: _dismissOffsetY, end: 0.0).animate(
      CurvedAnimation(parent: _dismissCtrl, curve: Curves.easeOutCubic),
    );
    _dismissCtrl.forward(from: 0.0);
  }

  void _stepByKey(int delta, int currentIndex, int total) {
    final target = (currentIndex + delta).clamp(0, total - 1);
    if (target == currentIndex || !_pageCtrl.hasClients) return;
    final now = DateTime.now();
    final rapid = _lastKeyStepAt != null &&
        now.difference(_lastKeyStepAt!).inMilliseconds < 180;
    _lastKeyStepAt = now;
    if (rapid) {
      _pageCtrl.jumpToPage(target);
    } else {
      unawaited(
        _pageCtrl.animateToPage(
          target,
          duration: const Duration(milliseconds: 180),
          curve: Curves.easeOut,
        ),
      );
    }
  }

  Future<void> _confirmTrash(BuildContext context, LumenState s, rust.FrbAsset asset) async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Move to Trash?'),
        content: Text("Move '${asset.filename}' to Trash and remove it from Lumen?"),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
          FilledButton(
            style: FilledButton.styleFrom(backgroundColor: Theme.of(ctx).colorScheme.error),
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('Move to Trash'),
          ),
        ],
      ),
    );
    if (ok == true) {
      await s.trashAsset(asset);
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    if (!s.viewerOpen || s.viewerList.isEmpty) {
      _videoControls.clear();
      _videoTransports.clear();
      return const SizedBox.shrink();
    }
    final activeIds = s.viewerList.map((a) => a.id).toSet();
    _videoControls.removeWhere((id, _) => !activeIds.contains(id));
    _videoTransports.removeWhere((id, _) => !activeIds.contains(id));

    final asset = s.viewerList[s.viewerIndex.clamp(0, s.viewerList.length - 1)];
    final detail = s.viewerDetail;
    final inCategory = s.activeTab == LumenTab.categories &&
        s.categoriesMode == CategoriesMode.collectionDetail &&
        !s.collectionIsAlbum;
    final canPrev = s.viewerIndex > 0;
    final canNext = s.viewerIndex + 1 < s.viewerList.length;

    final progress = dismissProgress(_dismissOffsetY);
    final scrimAlpha = (0xFF * (1.0 - progress * 0.85)).round().clamp(0, 0xFF);
    final chromeOpacity = _chromeVisible ? (1.0 - progress * 2.2).clamp(0.0, 1.0) : 0.0;
    final chromeFadeDuration = _dismissOffsetY > 0.0
        ? Duration.zero
        : const Duration(milliseconds: 180);
    final mediaScale = 1.0 - progress * 0.14;

    return CallbackShortcuts(
      bindings: {
        const SingleActivator(LogicalKeyboardKey.escape): s.closeViewer,
        const SingleActivator(LogicalKeyboardKey.arrowLeft): () {
          if (canPrev) _stepByKey(-1, s.viewerIndex, s.viewerList.length);
        },
        const SingleActivator(LogicalKeyboardKey.arrowRight): () {
          if (canNext) _stepByKey(1, s.viewerIndex, s.viewerList.length);
        },
        const SingleActivator(LogicalKeyboardKey.keyF): () => s.toggleFavorite(asset.id),
        const SingleActivator(LogicalKeyboardKey.keyI): () {
          setState(() {
            _showInfo = !_showInfo;
            if (_showInfo) _chromeVisible = true;
          });
          _applySystemUi();
        },
        const SingleActivator(LogicalKeyboardKey.keyR): _rotate90,
        const SingleActivator(LogicalKeyboardKey.digit0): _resetTransform,
        const SingleActivator(LogicalKeyboardKey.space): () {
          if (asset.isVideo) _videoControls[asset.id]?.$1();
        },
        const SingleActivator(LogicalKeyboardKey.keyM): () {
          if (asset.isVideo) _videoControls[asset.id]?.$2();
        },
        const SingleActivator(LogicalKeyboardKey.delete): () => _confirmTrash(context, s, asset),
        const SingleActivator(LogicalKeyboardKey.keyC, control: true): () {
          if (!asset.isCorrupt) s.copyImage(asset.path, isVideo: asset.isVideo);
        },
      },
      child: Focus(
        focusNode: _viewerFocusNode,
        autofocus: true,
        child: Material(
          color: Color.fromARGB(scrimAlpha, 0x00, 0x00, 0x00),
          child: Stack(
            children: [
              // Horizontal swipe pager (true edge-to-edge full screen) + multi-touch lock + pull-down-to-dismiss
                Listener(
                  onPointerDown: (e) {
                    final wasLocked = _shouldLockPager;
                    _activePointerIds.add(e.pointer);
                    if (_activePointerIds.length >= 2) {
                      _hadMultiTouchInGesture = true;
                      _cancelTapState();
                    }
                    if (!wasLocked && _shouldLockPager && mounted) {
                      setState(() {});
                    }
                  },
                  onPointerUp: (e) {
                    final wasLocked = _shouldLockPager;
                    _activePointerIds.remove(e.pointer);
                    if (_activePointerIds.isEmpty) {
                      _hadMultiTouchInGesture = false;
                    }
                    if (wasLocked != _shouldLockPager && mounted) {
                      setState(() {});
                    }
                  },
                  onPointerCancel: (e) {
                    final wasLocked = _shouldLockPager;
                    _activePointerIds.remove(e.pointer);
                    if (_activePointerIds.isEmpty) {
                      _hadMultiTouchInGesture = false;
                    }
                    if (wasLocked != _shouldLockPager && mounted) {
                      setState(() {});
                    }
                  },
                  child: GestureDetector(
                    behavior: HitTestBehavior.translucent,
                    onVerticalDragStart: _canDragToDismiss
                        ? (_) => _dismissCtrl.stop()
                        : null,
                    onVerticalDragUpdate: _canDragToDismiss
                        ? (details) {
                            if (_dismissOffsetY <= 0.0 && details.delta.dy <= 0.0) return;
                            setState(() {
                              _dismissOffsetY =
                                  (_dismissOffsetY + details.delta.dy).clamp(0.0, double.infinity);
                            });
                          }
                        : null,
                    onVerticalDragEnd: _canDragToDismiss
                        ? (details) {
                            final velocityY = details.primaryVelocity ?? 0.0;
                            if (shouldDismissOnRelease(
                              offsetY: _dismissOffsetY,
                              velocityY: velocityY,
                            )) {
                              setState(() => _dismissOffsetY = 0.0);
                              s.closeViewer();
                            } else {
                              _springDismissBack();
                            }
                          }
                        : null,
                    onVerticalDragCancel: _canDragToDismiss ? _springDismissBack : null,
                    child: Transform.translate(
                      offset: Offset(0, _dismissOffsetY),
                      child: Transform.scale(
                        scale: mediaScale,
                        child: PageView.builder(
                          controller: _pageCtrl,
                          physics: _shouldLockPager
                              ? const NeverScrollableScrollPhysics()
                              : const BouncingScrollPhysics(),
                          itemCount: s.viewerList.length,
                          onPageChanged: (idx) {
                            _resetTransform();
                            s.stepViewerTo(idx);
                            if (idx >= 0 && idx < s.viewerList.length) {
                              _ensureHeatmapLoaded(s, s.viewerList[idx]);
                            }
                          },
                          itemBuilder: (context, idx) {
                            final item = s.viewerList[idx];
                            final isCurrent = idx == s.viewerIndex;
                            final imgPath = (isCurrent && detail != null)
                                ? detail.previewPath
                                : (item.isVideo || item.isCorrupt ? item.thumbPath : item.path);

                            if (item.isVideo) {
                              final rawW = (item.width ?? 0).toDouble();
                              final rawH = (item.height ?? 0).toDouble();
                              final swap = item.orientation == 5 ||
                                  item.orientation == 6 ||
                                  item.orientation == 7 ||
                                  item.orientation == 8;
                              final dispW = swap ? rawH : rawW;
                              final dispH = swap ? rawW : rawH;
                              final initAspect = (dispW > 0 && dispH > 0) ? dispW / dispH : null;
                              return VideoPlayerSurface(
                                key: ValueKey('video_${item.id}'),
                                path: item.path,
                                fallbackThumbPath: item.thumbPath,
                                initialAspectRatio: initAspect,
                                isActive: isCurrent,
                                controlsVisible: chromeOpacity > 0.1,
                                controlsFadeDuration: chromeFadeDuration,
                                showBuiltinControls: false,
                                onTapVideo: _toggleChrome,
                                onOpenExternal: () => s.openExternal(item.path),
                                onControlsReady: (play, mute) {
                                  _videoControls[item.id] = (play, mute);
                                },
                                onTransportReady: (transport) {
                                  if (!mounted) return;
                                  setState(() => _videoTransports[item.id] = transport);
                                },
                                onTransportDisposed: () {
                                  if (!mounted) return;
                                  if (_videoTransports.remove(item.id) != null) {
                                    WidgetsBinding.instance.addPostFrameCallback((_) {
                                      if (mounted) setState(() {});
                                    });
                                  }
                                },
                              );
                            }
                            if (item.isCorrupt) {
                              return _FallbackMedia(
                                thumbPath: imgPath,
                                isVideo: false,
                                isCorrupt: true,
                                onOpenExternal: () => s.openExternal(item.path),
                              );
                            }
                            // For off-screen GIF/WebP pages, render the static thumb so they don't burn CPU.
                            final displayPath = (!isCurrent && isGifAsset(item) && item.thumbPath.isNotEmpty)
                                ? item.thumbPath
                                : imgPath;

                            final angleRad = isCurrent ? _currentAngleRad : 0.0;
                            final metaAsset =
                                (isCurrent && detail != null && detail.asset.id == item.id)
                                    ? detail.asset
                                    : item;
                            final rawW = (metaAsset.width ?? 0).toDouble();
                            final rawH = (metaAsset.height ?? 0).toDouble();
                            final swap = metaAsset.orientation == 5 ||
                                metaAsset.orientation == 6 ||
                                metaAsset.orientation == 7 ||
                                metaAsset.orientation == 8;
                            final imgW = swap ? rawH : rawW;
                            final imgH = swap ? rawW : rawH;
                            return LayoutBuilder(
                              builder: (context, box) {
                                final fitScale = isCurrent
                                    ? rotationFitScale(
                                        viewW: box.maxWidth,
                                        viewH: box.maxHeight,
                                        imageW: imgW > 0 ? imgW : box.maxWidth,
                                        imageH: imgH > 0 ? imgH : box.maxHeight,
                                        angleRad: angleRad,
                                      )
                                    : 1.0;
                                final blockInteractiveViewer =
                                    isCurrent && (_secondTapActive || _isQuickZooming);
                                final content = InteractiveViewer(
                                  transformationController: isCurrent ? _txCtrl : null,
                                  minScale: 1.0,
                                  maxScale: 8.0,
                                  panEnabled: !blockInteractiveViewer,
                                  scaleEnabled: !blockInteractiveViewer,
                                  onInteractionStart: (d) {
                                    if (!isCurrent) return;
                                    _zoomCtrl.stop();
                                    if (d.pointerCount >= 2) {
                                      _hadMultiTouchInGesture = true;
                                      _cancelTapState();
                                      setState(() => _isMultiTouchGesture = true);
                                    }
                                  },
                                  onInteractionUpdate: (d) {
                                    if (!isCurrent || _isQuickZooming) return;
                                    final nextScale = _txCtrl.value.getMaxScaleOnAxis();
                                    final nextMulti = _isMultiTouchGesture ||
                                        d.pointerCount >= 2 ||
                                        d.scale != 1.0;
                                    if (nextScale != _currentScale ||
                                        nextMulti != _isMultiTouchGesture) {
                                      setState(() {
                                        _currentScale = nextScale;
                                        _isMultiTouchGesture = nextMulti;
                                      });
                                    }
                                  },
                                  onInteractionEnd: (_) {
                                    if (!isCurrent) return;
                                    setState(() {
                                      _currentScale = _txCtrl.value.getMaxScaleOnAxis();
                                      _isMultiTouchGesture = false;
                                    });
                                  },
                                  child: Center(
                                    child: Transform.scale(
                                      scale: fitScale,
                                      child: Transform.rotate(
                                        angle: angleRad,
                                        child: SizedBox(
                                          width: box.maxWidth,
                                          height: box.maxHeight,
                                          child: Stack(
                                            fit: StackFit.expand,
                                            children: [
                                              (isCurrent && isGifAsset(item))
                                                  ? AnimatedGifView(
                                                      key: ValueKey('gif_${item.id}'),
                                                      path: displayPath,
                                                      fallbackThumbPath: item.thumbPath,
                                                      fit: BoxFit.contain,
                                                      errorBuilder: (_, _) => _FallbackMedia(
                                                        thumbPath: item.thumbPath,
                                                        isVideo: false,
                                                        isCorrupt: true,
                                                        onOpenExternal: () => s.openExternal(item.path),
                                                      ),
                                                    )
                                                  : Image.file(
                                                      File(displayPath),
                                                      fit: BoxFit.contain,
                                                      gaplessPlayback: true,
                                                      errorBuilder: (_, _, _) => _FallbackMedia(
                                                        thumbPath: item.thumbPath,
                                                        isVideo: false,
                                                        isCorrupt: true,
                                                        onOpenExternal: () => s.openExternal(item.path),
                                                      ),
                                                    ),
                                              if (isCurrent &&
                                                  _showHeatmap &&
                                                  s.isColQwenSearchHit(item.id))
                                                Builder(
                                                  builder: (context) {
                                                    final key = '${item.id}:${s.searchQuery}';
                                                    final hm = _heatmapCache[key];
                                                    if (hm == null) {
                                                      return const SizedBox.shrink();
                                                    }
                                                    final ovW = imgW > 0 ? imgW : hm.gridW.toDouble();
                                                    final ovH = imgH > 0 ? imgH : hm.gridH.toDouble();
                                                    return FittedBox(
                                                      fit: BoxFit.contain,
                                                      child: SizedBox(
                                                        width: ovW,
                                                        height: ovH,
                                                        child: HeatmapOverlay(
                                                          gridW: hm.gridW,
                                                          gridH: hm.gridH,
                                                          values: hm.values,
                                                          opacity: _heatmapOpacity,
                                                        ),
                                                      ),
                                                    );
                                                  },
                                                ),
                                            ],
                                          ),
                                        ),
                                      ),
                                    ),
                                  ),
                                );
                                return Listener(
                                  onPointerDown: (e) {
                                    if (!isCurrent) return;
                                    if (_activePointerIds.length >= 2 || _hadMultiTouchInGesture) {
                                      _hadMultiTouchInGesture = true;
                                      _cancelTapState();
                                      return;
                                    }
                                    final now = DateTime.now();
                                    _tapDownTime = now;
                                    _tapDownPos = e.localPosition;
                                    _tapMoved = false;
                                    final prevTime = _lastTapUpTime;
                                    if (prevTime != null &&
                                        now.difference(prevTime).inMilliseconds <= 300 &&
                                        (e.localPosition - _lastTapUpPos).distance <= 40.0) {
                                      _pendingSingleTapTimer?.cancel();
                                      _pendingSingleTapTimer = null;
                                      final m = _txCtrl.value;
                                      final t = m.getTranslation();
                                      setState(() {
                                        _secondTapActive = true;
                                        _quickZoomFocal = e.localPosition;
                                        _quickZoomStartPos = e.localPosition;
                                        _quickZoomStartScale = m.getMaxScaleOnAxis();
                                        _quickZoomStartTranslation = Offset(t.x, t.y);
                                        _isQuickZooming = false;
                                      });
                                    }
                                  },
                                  onPointerMove: (e) {
                                    if (!isCurrent) return;
                                    if (_activePointerIds.length >= 2 || _hadMultiTouchInGesture) {
                                      _hadMultiTouchInGesture = true;
                                      _cancelTapState();
                                      return;
                                    }
                                    if ((e.localPosition - _tapDownPos).distance >= 10.0) {
                                      _tapMoved = true;
                                    }
                                    if (!_secondTapActive) return;
                                    final dy = e.localPosition.dy - _quickZoomStartPos.dy;
                                    if (!_isQuickZooming && dy.abs() >= 10.0) {
                                      _zoomCtrl.stop();
                                      setState(() => _isQuickZooming = true);
                                    }
                                    if (_isQuickZooming) {
                                      final nextScale = quickZoomScale(
                                        startScale: _quickZoomStartScale,
                                        deltaY: dy,
                                      );
                                      final z = computeFocalZoom(
                                        focalX: _quickZoomFocal.dx,
                                        focalY: _quickZoomFocal.dy,
                                        viewW: box.maxWidth,
                                        viewH: box.maxHeight,
                                        targetScale: nextScale,
                                        startScale: _quickZoomStartScale,
                                        startTx: _quickZoomStartTranslation.dx,
                                        startTy: _quickZoomStartTranslation.dy,
                                      );
                                      _txCtrl.value = Matrix4.diagonal3Values(
                                        z.scale,
                                        z.scale,
                                        1.0,
                                      )..setTranslationRaw(z.tx, z.ty, 0.0);
                                      _currentScale = z.scale;
                                    }
                                  },
                                  onPointerUp: (e) {
                                    if (!isCurrent) return;
                                    if (_hadMultiTouchInGesture || _activePointerIds.length >= 2) {
                                      _cancelTapState();
                                      return;
                                    }
                                    if (_secondTapActive) {
                                      final wasQuick = _isQuickZooming;
                                      setState(() {
                                        _secondTapActive = false;
                                        _isQuickZooming = false;
                                        _lastTapUpTime = null;
                                        if (wasQuick) {
                                          _currentScale = _txCtrl.value.getMaxScaleOnAxis();
                                        }
                                      });
                                      if (!wasQuick) {
                                        if (_currentScale > 1.2) {
                                          _animateMatrixTo(Matrix4.identity());
                                        } else {
                                          final z = computeFocalZoom(
                                            focalX: _quickZoomFocal.dx,
                                            focalY: _quickZoomFocal.dy,
                                            viewW: box.maxWidth,
                                            viewH: box.maxHeight,
                                            targetScale: 2.5,
                                            startScale: _quickZoomStartScale,
                                            startTx: _quickZoomStartTranslation.dx,
                                            startTy: _quickZoomStartTranslation.dy,
                                          );
                                          final target = Matrix4.diagonal3Values(
                                            z.scale,
                                            z.scale,
                                            1.0,
                                          )..setTranslationRaw(z.tx, z.ty, 0.0);
                                          _animateMatrixTo(target);
                                        }
                                      }
                                      return;
                                    }
                                    final down = _tapDownTime;
                                    if (!_tapMoved &&
                                        down != null &&
                                        DateTime.now().difference(down).inMilliseconds < 300) {
                                      _lastTapUpTime = DateTime.now();
                                      _lastTapUpPos = e.localPosition;
                                      _pendingSingleTapTimer?.cancel();
                                      _pendingSingleTapTimer = Timer(
                                        const Duration(milliseconds: 240),
                                        () {
                                          _pendingSingleTapTimer = null;
                                          _toggleChrome();
                                        },
                                      );
                                    }
                                  },
                                  onPointerCancel: (_) => _cancelTapState(),
                                  child: content,
                                );
                              },
                            );
                          },
                        ),
                      ),
                    ),
                  ),
                ),

                // Flat edge-to-edge viewer chrome with SafeArea inside each bar so dark
                // backgrounds bleed cleanly behind system status and gesture bars.
                Positioned(
                  left: 0,
                  right: 0,
                  top: 0,
                  child: AnimatedOpacity(
                    duration: chromeFadeDuration,
                    opacity: chromeOpacity,
                    child: IgnorePointer(
                      ignoring: chromeOpacity < 0.1,
                      child: Container(
                        decoration: const BoxDecoration(
                          color: Color(0xCC101116),
                          border: Border(bottom: BorderSide(color: Colors.white10)),
                        ),
                        child: SafeArea(
                          bottom: false,
                          child: SizedBox(
                            height: 52,
                            child: Padding(
                              padding: const EdgeInsets.symmetric(horizontal: 4),
                              child: Row(
                                children: [
                                  IconButton(
                                    tooltip: 'Close (Esc)',
                                    icon: const Icon(Icons.arrow_back_rounded, color: Color(0xFFF0F1F6)),
                                    onPressed: s.closeViewer,
                                  ),
                                  const SizedBox(width: 4),
                                  Expanded(
                                    child: Text(
                                      asset.filename,
                                      textAlign: TextAlign.start,
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(
                                        color: Color(0xFFF0F1F6),
                                        fontWeight: FontWeight.w500,
                                      ),
                                    ),
                                  ),
                                  if (inCategory)
                                    TextButton(
                                      onPressed: () => s.excludeFromCurrentCategory(asset.id),
                                      child: const Text('Exclude'),
                                    ),
                                  if (!asset.isVideo) ...[
                                    if (s.isColQwenSearchHit(asset.id))
                                      Builder(
                                        builder: (context) {
                                          final hmKey = '${asset.id}:${s.searchQuery}';
                                          final loading = _heatmapLoadingKey == hmKey;
                                          return IconButton(
                                            tooltip: _showHeatmap
                                                ? 'Hide match heatmap'
                                                : 'Show match heatmap',
                                            icon: Icon(
                                              loading
                                                  ? Icons.hourglass_top_rounded
                                                  : Icons.gradient_rounded,
                                              color: _showHeatmap
                                                  ? Theme.of(context).colorScheme.primary
                                                  : const Color(0xFFF0F1F6),
                                            ),
                                            onPressed: () {
                                              final next = !_showHeatmap;
                                              setState(() => _showHeatmap = next);
                                              if (next) {
                                                _ensureHeatmapLoaded(s, asset);
                                              }
                                            },
                                          );
                                        },
                                      ),
                                    IconButton(
                                      tooltip: 'Rotate 90° (R)',
                                      icon: const Icon(Icons.rotate_right_rounded, color: Color(0xFFF0F1F6)),
                                      onPressed: _rotate90,
                                    ),
                                    IconButton(
                                      tooltip: 'Reset (0)',
                                      icon: const Icon(Icons.refresh_rounded, color: Color(0xFFF0F1F6)),
                                      onPressed: _resetTransform,
                                    ),
                                  ],
                                  IconButton(
                                    tooltip: 'Info (I)',
                                    icon: Icon(
                                      Icons.info_outline_rounded,
                                      color: _showInfo
                                          ? Theme.of(context).colorScheme.primary
                                          : const Color(0xFFF0F1F6),
                                    ),
                                    onPressed: () {
                                      setState(() {
                                        _showInfo = !_showInfo;
                                        if (_showInfo) _chromeVisible = true;
                                      });
                                      _applySystemUi();
                                    },
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),

                // Barcode chips + info card + heatmap slider + feedback
                Positioned(
                  left: 12,
                  right: 12,
                  bottom: MediaQuery.paddingOf(context).bottom + (asset.isVideo ? 114 : 66),
                  child: AnimatedOpacity(
                    duration: chromeFadeDuration,
                    opacity: chromeOpacity,
                    child: IgnorePointer(
                      ignoring: chromeOpacity < 0.1,
                      child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      if (detail != null && detail.barcodes.isNotEmpty)
                        SingleChildScrollView(
                          scrollDirection: Axis.horizontal,
                          child: Row(
                            children: [
                              for (final bc in detail.barcodes)
                                Padding(
                                  padding: const EdgeInsets.symmetric(horizontal: 3),
                                  child: ActionChip(
                                    label: Text('[${bc.format}] ${bc.payload}'),
                                    onPressed: () {
                                      Clipboard.setData(ClipboardData(text: bc.payload));
                                      s.showViewerFeedback('Copied barcode text');
                                    },
                                  ),
                                ),
                            ],
                          ),
                        ),
                      if (_showInfo && detail != null) ...[
                        const SizedBox(height: 6),
                        Container(
                          padding: const EdgeInsets.all(12),
                          constraints: const BoxConstraints(maxWidth: 620),
                          decoration: BoxDecoration(
                            color: const Color(0xCC101116),
                            borderRadius: BorderRadius.circular(8),
                            border: Border.all(color: Colors.white12),
                          ),
                          child: Column(
                            children: [
                              Text(
                                detail.metaLabel,
                                textAlign: TextAlign.center,
                                style: const TextStyle(color: Color(0xFFF0F1F6), fontSize: 12),
                              ),
                              const SizedBox(height: 4),
                              SelectableText(
                                asset.path,
                                textAlign: TextAlign.center,
                                style: const TextStyle(color: Colors.white70, fontSize: 11),
                              ),
                            ],
                          ),
                        ),
                      ],
                      if (_showHeatmap &&
                          !asset.isVideo &&
                          s.isColQwenSearchHit(asset.id)) ...[
                        const SizedBox(height: 6),
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 2),
                          constraints: const BoxConstraints(maxWidth: 320),
                          decoration: BoxDecoration(
                            color: const Color(0xCC101116),
                            borderRadius: BorderRadius.circular(8),
                            border: Border.all(color: Colors.white12),
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              const Icon(
                                Icons.opacity_rounded,
                                size: 16,
                                color: Color(0xFFF0F1F6),
                              ),
                              Expanded(
                                child: Slider(
                                  value: _heatmapOpacity,
                                  min: 0.15,
                                  max: 1.0,
                                  onChanged: (v) => setState(() => _heatmapOpacity = v),
                                ),
                              ),
                              SizedBox(
                                width: 34,
                                child: Text(
                                  '${(_heatmapOpacity * 100).round()}%',
                                  textAlign: TextAlign.right,
                                  style: const TextStyle(
                                    color: Color(0xFFF0F1F6),
                                    fontSize: 11,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ],
                      if (s.viewerFeedback.isNotEmpty) ...[
                        const SizedBox(height: 6),
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 7),
                          decoration: BoxDecoration(
                            color: const Color(0xCC101116),
                            borderRadius: BorderRadius.circular(8),
                            border: Border.all(
                              color: s.viewerFeedbackError
                                  ? Theme.of(context).colorScheme.error
                                  : Colors.white24,
                            ),
                          ),
                          child: Text(
                            s.viewerFeedback,
                            style: TextStyle(
                              color: s.viewerFeedbackError
                                  ? Theme.of(context).colorScheme.error
                                  : const Color(0xFFF0F1F6),
                              fontSize: 12,
                            ),
                          ),
                        ),
                      ],
                    ],
                  ),
                    ),
                  ),
                ),

                // Slim floating rounded video scrubber pill (8px above the fixed 56px action bar)
                if (asset.isVideo && _videoTransports[asset.id] != null)
                  Positioned(
                    left: 12,
                    right: 12,
                    bottom: MediaQuery.paddingOf(context).bottom + 64,
                    child: AnimatedOpacity(
                      duration: chromeFadeDuration,
                      opacity: chromeOpacity,
                      child: IgnorePointer(
                        ignoring: chromeOpacity < 0.1,
                        child: Center(
                          child: ConstrainedBox(
                            constraints: const BoxConstraints(maxWidth: 520),
                            child: ValueListenableBuilder<VideoPlaybackState>(
                              valueListenable: _videoTransports[asset.id]!.state,
                              builder: (context, st, _) {
                                final transport = _videoTransports[asset.id]!;
                                final maxMs = st.duration.inMilliseconds.toDouble();
                                final curMs = st.position.inMilliseconds
                                    .toDouble()
                                    .clamp(0.0, maxMs > 0 ? maxMs : 1.0);
                                return Container(
                                  height: 40,
                                  padding: const EdgeInsets.symmetric(horizontal: 6),
                                  decoration: BoxDecoration(
                                    color: const Color(0xD9101116),
                                    borderRadius: BorderRadius.circular(999),
                                    border: Border.all(color: Colors.white12),
                                  ),
                                  child: Row(
                                    children: [
                                      IconButton(
                                        visualDensity: VisualDensity.compact,
                                        constraints: const BoxConstraints(minWidth: 32, minHeight: 32),
                                        padding: EdgeInsets.zero,
                                        iconSize: 20,
                                        tooltip: st.playing ? 'Pause (Space)' : 'Play (Space)',
                                        icon: Icon(
                                          st.playing
                                              ? Icons.pause_rounded
                                              : Icons.play_arrow_rounded,
                                          color: const Color(0xFFF0F1F6),
                                        ),
                                        onPressed: transport.togglePlay,
                                      ),
                                      Text(
                                        formatDuration(st.position),
                                        style: const TextStyle(
                                          color: Colors.white70,
                                          fontSize: 11,
                                          fontFeatures: [FontFeature.tabularFigures()],
                                        ),
                                      ),
                                      Expanded(
                                        child: SliderTheme(
                                          data: SliderTheme.of(context).copyWith(
                                            trackHeight: 2.5,
                                            thumbShape: const RoundSliderThumbShape(
                                              enabledThumbRadius: 5.5,
                                            ),
                                            overlayShape: const RoundSliderOverlayShape(
                                              overlayRadius: 12,
                                            ),
                                          ),
                                          child: Slider(
                                            value: maxMs > 0 ? curMs : 0.0,
                                            max: maxMs > 0 ? maxMs : 1.0,
                                            onChanged: maxMs > 0
                                                ? (v) => transport.seekTo(
                                                      Duration(milliseconds: v.round()),
                                                    )
                                                : null,
                                          ),
                                        ),
                                      ),
                                      Text(
                                        formatDuration(st.duration),
                                        style: const TextStyle(
                                          color: Colors.white70,
                                          fontSize: 11,
                                          fontFeatures: [FontFeature.tabularFigures()],
                                        ),
                                      ),
                                      IconButton(
                                        visualDensity: VisualDensity.compact,
                                        constraints: const BoxConstraints(minWidth: 32, minHeight: 32),
                                        padding: EdgeInsets.zero,
                                        iconSize: 18,
                                        tooltip: st.muted ? 'Unmute (M)' : 'Mute (M)',
                                        icon: Icon(
                                          st.muted
                                              ? Icons.volume_off_rounded
                                              : Icons.volume_up_rounded,
                                          color: const Color(0xFFF0F1F6),
                                        ),
                                        onPressed: transport.toggleMute,
                                      ),
                                    ],
                                  ),
                                );
                              },
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),

                // Bottom flat edge-to-edge action bar (fixed position across images and videos)
                Positioned(
                  left: 0,
                  right: 0,
                  bottom: 0,
                  child: AnimatedOpacity(
                    duration: chromeFadeDuration,
                    opacity: chromeOpacity,
                    child: IgnorePointer(
                      ignoring: chromeOpacity < 0.1,
                      child: Container(
                        decoration: const BoxDecoration(
                          color: Color(0xCC101116),
                          border: Border(top: BorderSide(color: Colors.white10)),
                        ),
                        child: SafeArea(
                          top: false,
                          child: SizedBox(
                            height: 56,
                            child: Center(
                              child: ConstrainedBox(
                                constraints: const BoxConstraints(maxWidth: 480),
                                child: Row(
                                  mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                                  children: [
                                    IconButton(
                                      tooltip: 'Previous',
                                      icon: const Icon(Icons.chevron_left_rounded, color: Color(0xFFF0F1F6)),
                                      onPressed: canPrev
                                          ? () => _pageCtrl.previousPage(
                                                duration: const Duration(milliseconds: 220),
                                                curve: Curves.easeOut,
                                              )
                                          : null,
                                    ),
                                    IconButton(
                                      tooltip: asset.isFavorite ? 'Unfavorite (F)' : 'Favorite (F)',
                                      icon: Icon(
                                        asset.isFavorite
                                            ? Icons.favorite_rounded
                                            : Icons.favorite_border_rounded,
                                        color: asset.isFavorite
                                            ? const Color(0xFFFF8A9A)
                                            : const Color(0xFFF0F1F6),
                                      ),
                                      onPressed: () => s.toggleFavorite(asset.id),
                                    ),
                                    IconButton(
                                      tooltip: asset.isVideo ? 'Copy video (Ctrl+C)' : 'Copy image (Ctrl+C)',
                                      icon: const Icon(Icons.copy_rounded, color: Color(0xFFF0F1F6)),
                                      onPressed: !asset.isCorrupt
                                          ? () => s.copyImage(asset.path, isVideo: asset.isVideo)
                                          : null,
                                    ),
                                    IconButton(
                                      tooltip: 'Share / Open with…',
                                      icon: const Icon(Icons.share_rounded, color: Color(0xFFF0F1F6)),
                                      onPressed: () => s.shareFile(asset.path),
                                    ),
                                    IconButton(
                                      tooltip: 'Next',
                                      icon: const Icon(Icons.chevron_right_rounded, color: Color(0xFFF0F1F6)),
                                      onPressed: canNext
                                          ? () => _pageCtrl.nextPage(
                                                duration: const Duration(milliseconds: 220),
                                                curve: Curves.easeOut,
                                              )
                                          : null,
                                    ),
                                    IconButton(
                                      tooltip: 'Move to Trash (Del)',
                                      icon: Icon(
                                        Icons.delete_outline_rounded,
                                        color: Theme.of(context).colorScheme.error,
                                      ),
                                      onPressed: () => _confirmTrash(context, s, asset),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
    );
  }
}

class _FallbackMedia extends StatelessWidget {
  const _FallbackMedia({
    required this.thumbPath,
    required this.isVideo,
    required this.isCorrupt,
    required this.onOpenExternal,
  });

  final String thumbPath;
  final bool isVideo;
  final bool isCorrupt;
  final VoidCallback onOpenExternal;

  @override
  Widget build(BuildContext context) {
    return Stack(
      alignment: Alignment.center,
      children: [
        if (thumbPath.isNotEmpty)
          Opacity(
            opacity: 0.72,
            child: Image.file(File(thumbPath), fit: BoxFit.contain),
          ),
        Container(
          padding: const EdgeInsets.all(18),
          decoration: BoxDecoration(
            color: const Color(0xD91B1D24),
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: Colors.white24),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                isVideo ? 'Video preview' : (isCorrupt ? 'Corrupt or unreadable image' : 'Preview unavailable'),
                style: const TextStyle(color: Color(0xFFF0F1F6), fontWeight: FontWeight.w600),
              ),
              const SizedBox(height: 10),
              FilledButton(onPressed: onOpenExternal, child: const Text('Open externally')),
            ],
          ),
        ),
      ],
    );
  }
}
