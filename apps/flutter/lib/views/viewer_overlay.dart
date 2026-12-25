import 'dart:io';
import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';

import '../src/rust/api.dart' as rust;
import '../state/lumen_state.dart';
import '../widgets/asset_grid.dart';
import '../widgets/video_player_surface.dart';

class ViewerOverlay extends StatefulWidget {
  const ViewerOverlay({super.key});

  @override
  State<ViewerOverlay> createState() => _ViewerOverlayState();
}

class _ViewerOverlayState extends State<ViewerOverlay> {
  late PageController _pageCtrl;
  bool _showInfo = false;
  double _quarterTurns = 0;
  double _liveRotation = 0;
  final TransformationController _txCtrl = TransformationController();
  double _currentScale = 1.0;
  VoidCallback? _toggleVideoPlay;
  VoidCallback? _toggleVideoMute;

  @override
  void initState() {
    super.initState();
    final s = context.read<LumenState>();
    _pageCtrl = PageController(initialPage: s.viewerIndex);
  }

  @override
  void dispose() {
    _pageCtrl.dispose();
    _txCtrl.dispose();
    super.dispose();
  }

  void _resetTransform() {
    setState(() {
      _quarterTurns = 0;
      _liveRotation = 0;
      _currentScale = 1.0;
      _txCtrl.value = Matrix4.identity();
    });
  }

  void _rotate90() {
    setState(() {
      _quarterTurns = (_quarterTurns + 1) % 4;
      _liveRotation = 0;
      _currentScale = 1.0;
      _txCtrl.value = Matrix4.identity();
    });
  }

  void _snapRotation() {
    final totalRad = (_quarterTurns * math.pi / 2) + _liveRotation;
    final snappedQuarter = (totalRad / (math.pi / 2)).round() % 4;
    setState(() {
      _quarterTurns = snappedQuarter.toDouble();
      _liveRotation = 0;
    });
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
    if (!s.viewerOpen || s.viewerList.isEmpty) return const SizedBox.shrink();

    final asset = s.viewerList[s.viewerIndex.clamp(0, s.viewerList.length - 1)];
    final detail = s.viewerDetail;
    final inCategory = s.activeTab == LumenTab.categories &&
        s.categoriesMode == CategoriesMode.collectionDetail &&
        !s.collectionIsAlbum;
    final canPrev = s.viewerIndex > 0;
    final canNext = s.viewerIndex + 1 < s.viewerList.length;

    return CallbackShortcuts(
      bindings: {
        const SingleActivator(LogicalKeyboardKey.escape): s.closeViewer,
        const SingleActivator(LogicalKeyboardKey.arrowLeft): () {
          if (canPrev) _pageCtrl.previousPage(duration: const Duration(milliseconds: 220), curve: Curves.easeOut);
        },
        const SingleActivator(LogicalKeyboardKey.arrowRight): () {
          if (canNext) _pageCtrl.nextPage(duration: const Duration(milliseconds: 220), curve: Curves.easeOut);
        },
        const SingleActivator(LogicalKeyboardKey.keyF): () => s.toggleFavorite(asset.id),
        const SingleActivator(LogicalKeyboardKey.keyI): () => setState(() => _showInfo = !_showInfo),
        const SingleActivator(LogicalKeyboardKey.keyR): _rotate90,
        const SingleActivator(LogicalKeyboardKey.digit0): _resetTransform,
        const SingleActivator(LogicalKeyboardKey.space): () {
          if (asset.isVideo) _toggleVideoPlay?.call();
        },
        const SingleActivator(LogicalKeyboardKey.keyM): () {
          if (asset.isVideo) _toggleVideoMute?.call();
        },
        const SingleActivator(LogicalKeyboardKey.delete): () => _confirmTrash(context, s, asset),
        const SingleActivator(LogicalKeyboardKey.keyC, control: true): () {
          if (!asset.isVideo && !asset.isCorrupt) s.copyImage(asset.path);
        },
      },
      child: Focus(
        autofocus: true,
        child: Material(
          color: const Color(0xF207080B),
          child: SafeArea(
            child: Stack(
              children: [
                // Horizontal swipe pager
                PageView.builder(
                  controller: _pageCtrl,
                  physics: _currentScale > 1.05
                      ? const NeverScrollableScrollPhysics()
                      : const BouncingScrollPhysics(),
                  itemCount: s.viewerList.length,
                  onPageChanged: (idx) {
                    _resetTransform();
                    s.stepViewerTo(idx);
                  },
                  itemBuilder: (context, idx) {
                    final item = s.viewerList[idx];
                    final isCurrent = idx == s.viewerIndex;
                    final imgPath = (isCurrent && detail != null)
                        ? detail.previewPath
                        : (item.isVideo || item.isCorrupt ? item.thumbPath : item.path);

                    if (item.isVideo) {
                      return VideoPlayerSurface(
                        key: ValueKey('video_${item.id}'),
                        path: item.path,
                        fallbackThumbPath: item.thumbPath,
                        isActive: isCurrent,
                        onOpenExternal: () => s.openExternal(item.path),
                        onControlsReady: (play, mute) {
                          _toggleVideoPlay = play;
                          _toggleVideoMute = mute;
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

                    final isOddQuarter = isCurrent && (_quarterTurns.round() % 2 == 1);
                    return LayoutBuilder(
                      builder: (context, box) {
                        final content = InteractiveViewer(
                          transformationController: isCurrent ? _txCtrl : null,
                          minScale: 1.0,
                          maxScale: 8.0,
                          onInteractionUpdate: (d) {
                            if (isCurrent) {
                              setState(() {
                                _currentScale = _txCtrl.value.getMaxScaleOnAxis();
                                if (d.rotation != 0) _liveRotation = d.rotation;
                              });
                            }
                          },
                          onInteractionEnd: (_) {
                            if (isCurrent && _liveRotation != 0) _snapRotation();
                          },
                          child: Center(
                            child: Transform.rotate(
                              angle: isCurrent ? (_quarterTurns * math.pi / 2 + _liveRotation) : 0,
                              child: SizedBox(
                                width: isOddQuarter ? box.maxHeight : box.maxWidth,
                                height: isOddQuarter ? box.maxWidth : box.maxHeight,
                                child: Image.file(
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
                              ),
                            ),
                          ),
                        );
                        return GestureDetector(
                          onDoubleTap: () {
                            if (!isCurrent) return;
                            if (_currentScale > 1.2) {
                              _resetTransform();
                            } else {
                              setState(() {
                                _txCtrl.value = Matrix4.diagonal3Values(2.5, 2.5, 1.0);
                                _currentScale = 2.5;
                              });
                            }
                          },
                          child: content,
                        );
                      },
                    );
                  },
                ),

                // Top floating pill
                Positioned(
                  left: 12,
                  right: 12,
                  top: 8,
                  child: Container(
                    height: 50,
                    padding: const EdgeInsets.symmetric(horizontal: 6),
                    decoration: BoxDecoration(
                      color: const Color(0xD91B1D24),
                      borderRadius: BorderRadius.circular(999),
                      border: Border.all(color: Colors.white12),
                    ),
                    child: Row(
                      children: [
                        IconButton(
                          tooltip: 'Close (Esc)',
                          icon: const Icon(Icons.arrow_back_rounded, color: Color(0xFFF0F1F6)),
                          onPressed: s.closeViewer,
                        ),
                        Expanded(
                          child: Text(
                            asset.filename,
                            textAlign: TextAlign.center,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(color: Color(0xFFF0F1F6), fontWeight: FontWeight.w500),
                          ),
                        ),
                        if (inCategory)
                          TextButton(
                            onPressed: () => s.excludeFromCurrentCategory(asset.id),
                            child: const Text('Exclude'),
                          ),
                        if (!asset.isVideo) ...[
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
                            color: _showInfo ? Theme.of(context).colorScheme.primary : const Color(0xFFF0F1F6),
                          ),
                          onPressed: () => setState(() => _showInfo = !_showInfo),
                        ),
                      ],
                    ),
                  ),
                ),

                // Barcode chips + info card + feedback pill
                Positioned(
                  left: 16,
                  right: 16,
                  bottom: asset.isVideo ? 140 : 82,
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
                            color: const Color(0xD91B1D24),
                            borderRadius: BorderRadius.circular(14),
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
                      if (s.viewerFeedback.isNotEmpty) ...[
                        const SizedBox(height: 6),
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 7),
                          decoration: BoxDecoration(
                            color: const Color(0xD91B1D24),
                            borderRadius: BorderRadius.circular(999),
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

                // Bottom floating action pill
                Positioned(
                  left: 0,
                  right: 0,
                  bottom: 14,
                  child: Center(
                    child: Container(
                      height: 54,
                      padding: const EdgeInsets.symmetric(horizontal: 8),
                      decoration: BoxDecoration(
                        color: const Color(0xD91B1D24),
                        borderRadius: BorderRadius.circular(999),
                        border: Border.all(color: Colors.white12),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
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
                              asset.isFavorite ? Icons.favorite_rounded : Icons.favorite_border_rounded,
                              color: asset.isFavorite ? const Color(0xFFFF8A9A) : const Color(0xFFF0F1F6),
                            ),
                            onPressed: () => s.toggleFavorite(asset.id),
                          ),
                          IconButton(
                            tooltip: 'Copy image (Ctrl+C)',
                            icon: const Icon(Icons.copy_rounded, color: Color(0xFFF0F1F6)),
                            onPressed: (!asset.isVideo && !asset.isCorrupt)
                                ? () => s.copyImage(asset.path)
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
                            icon: Icon(Icons.delete_outline_rounded, color: Theme.of(context).colorScheme.error),
                            onPressed: () => _confirmTrash(context, s, asset),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            ),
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
