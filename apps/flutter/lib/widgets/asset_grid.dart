import 'dart:async';
import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../src/rust/api.dart' as rust;

class AssetGridSection {
  const AssetGridSection({
    this.majorTitle,
    this.dayTitle,
    required this.items,
  });

  final String? majorTitle;
  final String? dayTitle;
  final List<rust.FrbAsset> items;
}

List<AssetGridSection> groupAssetsByDate(
  List<rust.FrbAsset> assets, {
  required int groupMode, // 0=Day, 1=Month, 2=Flat
}) {
  if (assets.isEmpty) return const [];
  if (groupMode == 2) {
    return [AssetGridSection(items: assets)];
  }
  final today = DateTime.now();
  final todayDate = DateTime(today.year, today.month, today.day);
  final sections = <AssetGridSection>[];
  String? lastMonthKey;
  int i = 0;

  while (i < assets.length) {
    final dk = assets[i].dateKey;
    final monthKey = dk.length >= 7 ? dk.substring(0, 7) : 'unknown';

    int end = i + 1;
    while (end < assets.length) {
      final dk2 = assets[end].dateKey;
      final mk2 = dk2.length >= 7 ? dk2.substring(0, 7) : 'unknown';
      if (mk2 != monthKey) break;
      if (groupMode == 0 && dk2 != dk) break;
      end++;
    }

    final showMajor = monthKey != lastMonthKey;
    lastMonthKey = monthKey;
    final parsed = _parseDate(dk);
    final majorTitle = showMajor ? _formatMonth(parsed) : null;
    final dayTitle = groupMode == 0 ? _formatDay(parsed, todayDate) : null;
    sections.add(
      AssetGridSection(
        majorTitle: majorTitle,
        dayTitle: dayTitle,
        items: assets.sublist(i, end),
      ),
    );
    i = end;
  }
  return sections;
}

DateTime? _parseDate(String key) {
  final parts = key.split('-');
  if (parts.length != 3) return null;
  final y = int.tryParse(parts[0]);
  final m = int.tryParse(parts[1]);
  final d = int.tryParse(parts[2]);
  if (y == null || m == null || d == null) return null;
  return DateTime(y, m, d);
}

const _months = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December',
];

const _weekdays = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];

String _formatMonth(DateTime? d) {
  if (d == null) return 'Unknown date';
  return '${_months[d.month - 1]} ${d.year}';
}

String _formatDay(DateTime? d, DateTime today) {
  if (d == null) return 'Unknown date';
  final diff = today.difference(d).inDays;
  if (diff == 0) return 'Today';
  if (diff == 1) return 'Yesterday';
  if (diff == 2) return '2 days ago';
  return '${_weekdays[d.weekday - 1]}, ${d.day} ${_months[d.month - 1].substring(0, 3)} ${d.year}';
}

int computeGridCrossAxisCount(double width, {required int density, required bool isCompact}) {
  final target = isCompact
      ? (density == 0 ? 66.0 : (density == 1 ? 83.0 : 120.0))
      : (density == 0 ? 116.0 : (density == 1 ? 154.0 : 220.0));
  final gap = isCompact ? 3.0 : 6.0;
  final minCols = isCompact ? 3 : 2;
  final raw = ((width.clamp(180, 10000) + gap) / (target + gap)).floor();
  return raw < minCols ? minCols : raw;
}

int computeMaxGridColumns(double width, {required bool isCompact}) {
  if (isCompact) return 6;
  return (width / 72.0).floor().clamp(2, 12);
}

int computeZoomedColumnCount({
  required int startCols,
  required double scale,
  required int minCols,
  required int maxCols,
}) {
  if (scale <= 0 || scale.isNaN || scale.isInfinite) {
    return startCols.clamp(minCols, maxCols);
  }
  return (startCols / scale).round().clamp(minCols, maxCols);
}

class AssetGrid extends StatefulWidget {
  const AssetGrid({
    super.key,
    required this.assets,
    required this.groupMode,
    required this.density,
    required this.isCompact,
    required this.storageKey,
    required this.onTapAsset,
    required this.onRequestThumbs,
    this.onNearEnd,
    this.bottomPadding = 16,
    this.columnCount,
    this.onColumnCountChanged,
    this.minColumns = 2,
    this.maxColumns,
    this.selectedIds = const {},
    this.selectionMode = false,
    this.onToggleSelect,
    this.onRangeSelect,
    this.onLongPressSelect,
  });

  final List<rust.FrbAsset> assets;
  final int groupMode;
  final int density;
  final bool isCompact;
  final String storageKey;
  final void Function(List<rust.FrbAsset> list, int index) onTapAsset;
  final void Function(List<rust.FrbAsset> visible) onRequestThumbs;
  final VoidCallback? onNearEnd;
  final double bottomPadding;
  final int? columnCount;
  final ValueChanged<int>? onColumnCountChanged;
  final int minColumns;
  final int? maxColumns;
  final Set<int> selectedIds;
  final bool selectionMode;
  final void Function(rust.FrbAsset asset, int index)? onToggleSelect;
  final void Function(rust.FrbAsset asset, int index)? onRangeSelect;
  final void Function(rust.FrbAsset asset, int index)? onLongPressSelect;

  @override
  State<AssetGrid> createState() => _AssetGridState();
}

class _AssetGridState extends State<AssetGrid> {
  List<AssetGridSection> _sections = const [];
  List<int> _offsets = const [];
  List<rust.FrbAsset>? _cachedList;
  int _cachedLen = -1;
  int _cachedGroupMode = -1;
  int? _cachedFirstId;
  int? _cachedLastId;
  String _cachedFirstDate = '';
  String _cachedLastDate = '';

  final Map<int, Offset> _activePointers = {};
  (int, int)? _pinchPair;
  double? _pinchStartSpan;
  int? _pinchStartCols;
  int? _lastAppliedCols;
  bool _isPinching = false;
  bool _multiTouchActive = false;
  bool _ctrlHeld = false;
  int? _zoomBadgeCols;
  Timer? _zoomBadgeTimer;

  @override
  void initState() {
    super.initState();
    _ctrlHeld = HardwareKeyboard.instance.isControlPressed;
    HardwareKeyboard.instance.addHandler(_onKeyEvent);
  }

  bool _onKeyEvent(KeyEvent event) {
    final held = HardwareKeyboard.instance.isControlPressed;
    if (held != _ctrlHeld && mounted) {
      setState(() => _ctrlHeld = held);
    }
    return false;
  }

  @override
  void dispose() {
    HardwareKeyboard.instance.removeHandler(_onKeyEvent);
    _zoomBadgeTimer?.cancel();
    super.dispose();
  }

  void _showZoomBadge(int cols) {
    _zoomBadgeTimer?.cancel();
    if (_zoomBadgeCols != cols) {
      setState(() => _zoomBadgeCols = cols);
    }
    _zoomBadgeTimer = Timer(const Duration(milliseconds: 700), () {
      if (mounted) {
        setState(() => _zoomBadgeCols = null);
      }
    });
  }

  void _applyZoomCols(int currentCols, int nextCols, {required bool haptic}) {
    if (nextCols == currentCols || nextCols == _lastAppliedCols) return;
    _lastAppliedCols = nextCols;
    if (haptic && widget.isCompact) {
      unawaited(HapticFeedback.selectionClick());
    }
    widget.onColumnCountChanged?.call(nextCols);
    _showZoomBadge(nextCols);
  }

  void _ensureSections() {
    final assets = widget.assets;
    final len = assets.length;
    final firstId = len > 0 ? assets.first.id : null;
    final lastId = len > 0 ? assets.last.id : null;
    final firstDate = len > 0 ? assets.first.dateKey : '';
    final lastDate = len > 0 ? assets.last.dateKey : '';
    if (identical(assets, _cachedList) &&
        len == _cachedLen &&
        widget.groupMode == _cachedGroupMode &&
        firstId == _cachedFirstId &&
        lastId == _cachedLastId &&
        firstDate == _cachedFirstDate &&
        lastDate == _cachedLastDate) {
      return;
    }
    _cachedList = assets;
    _cachedLen = len;
    _cachedGroupMode = widget.groupMode;
    _cachedFirstId = firstId;
    _cachedLastId = lastId;
    _cachedFirstDate = firstDate;
    _cachedLastDate = lastDate;
    _sections = groupAssetsByDate(assets, groupMode: widget.groupMode);
    final offsets = <int>[];
    var acc = 0;
    for (final s in _sections) {
      offsets.add(acc);
      acc += s.items.length;
    }
    _offsets = offsets;
  }

  double? _pairSpan((int, int)? pair) {
    if (pair == null) return null;
    final p1 = _activePointers[pair.$1];
    final p2 = _activePointers[pair.$2];
    if (p1 == null || p2 == null) return null;
    return (p1 - p2).distance;
  }

  (int, int)? _pickPinchPair() {
    if (_activePointers.length < 2) return null;
    final it = _activePointers.keys.iterator;
    it.moveNext();
    final a = it.current;
    it.moveNext();
    final b = it.current;
    return (a, b);
  }

  bool _isTouchLike(PointerDeviceKind kind) =>
      kind == PointerDeviceKind.touch || kind == PointerDeviceKind.stylus;

  @override
  Widget build(BuildContext context) {
    _ensureSections();
    final sections = _sections;
    final offsets = _offsets;
    final gap = widget.isCompact ? 3.0 : 6.0;
    final canZoom = widget.onColumnCountChanged != null;

    return LayoutBuilder(
      builder: (context, constraints) {
        final maxCols = widget.maxColumns ??
            computeMaxGridColumns(constraints.maxWidth, isCompact: widget.isCompact);
        final minCols = widget.minColumns.clamp(1, maxCols);
        final cols = widget.columnCount != null
            ? widget.columnCount!.clamp(minCols, maxCols)
            : computeGridCrossAxisCount(
                constraints.maxWidth,
                density: widget.density,
                isCompact: widget.isCompact,
              );
        final scheme = Theme.of(context).colorScheme;

        final rawScrollView = CustomScrollView(
          key: PageStorageKey<String>(widget.storageKey),
          physics: (_isPinching || (canZoom && _ctrlHeld))
              ? const NeverScrollableScrollPhysics()
              : null,
          slivers: [
            for (var si = 0; si < sections.length; si++) ...[
              if (sections[si].majorTitle != null)
                SliverToBoxAdapter(
                  child: Padding(
                    padding: EdgeInsets.fromLTRB(4, si == 0 ? 4 : 18, 4, 6),
                    child: Row(
                      children: [
                        Text(
                          sections[si].majorTitle!,
                          style: Theme.of(context).textTheme.titleMedium?.copyWith(
                                fontWeight: FontWeight.w700,
                              ),
                        ),
                      ],
                    ),
                  ),
                ),
              if (sections[si].dayTitle != null)
                SliverToBoxAdapter(
                  child: Padding(
                    padding: const EdgeInsets.fromLTRB(4, 10, 4, 6),
                    child: Row(
                      children: [
                        Text(
                          sections[si].dayTitle!,
                          style: Theme.of(context).textTheme.labelLarge?.copyWith(
                                fontWeight: FontWeight.w600,
                                color: scheme.onSurfaceVariant,
                              ),
                        ),
                        const SizedBox(width: 8),
                        Text(
                          sections[si].items.length == 1
                              ? '1 item'
                              : '${sections[si].items.length} items',
                          style: Theme.of(context).textTheme.labelSmall?.copyWith(
                                color: scheme.onSurfaceVariant.withValues(alpha: 0.7),
                              ),
                        ),
                      ],
                    ),
                  ),
                ),
              SliverGrid(
                gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                  crossAxisCount: cols,
                  mainAxisSpacing: gap,
                  crossAxisSpacing: gap,
                  childAspectRatio: 1,
                ),
                delegate: SliverChildBuilderDelegate(
                  (context, index) {
                    final flatIdx = offsets[si] + index;
                    final item = widget.assets[flatIdx];
                    if (item.thumbPath.isEmpty) {
                      widget.onRequestThumbs([item]);
                    }
                    final selected = widget.selectedIds.contains(item.id);
                    return AssetTileWidget(
                      key: ValueKey(item.id),
                      asset: item,
                      selected: selected,
                      selectionMode: widget.selectionMode,
                      onTap: () {
                        if (_multiTouchActive || _isPinching) return;
                        widget.onTapAsset(widget.assets, flatIdx);
                      },
                      onToggleSelect: widget.onToggleSelect != null
                          ? () {
                              if (_multiTouchActive || _isPinching) return;
                              widget.onToggleSelect!(item, flatIdx);
                            }
                          : null,
                      onRangeSelect: widget.onRangeSelect != null
                          ? () {
                              if (_multiTouchActive || _isPinching) return;
                              widget.onRangeSelect!(item, flatIdx);
                            }
                          : null,
                      onLongPressSelect: widget.onLongPressSelect != null
                          ? () {
                              if (_multiTouchActive || _isPinching) return;
                              widget.onLongPressSelect!(item, flatIdx);
                            }
                          : null,
                    );
                  },
                  childCount: sections[si].items.length,
                ),
              ),
            ],
            SliverToBoxAdapter(child: SizedBox(height: widget.bottomPadding)),
          ],
        );

        final scrollView = widget.onNearEnd == null
            ? rawScrollView
            : NotificationListener<ScrollNotification>(
                onNotification: (n) {
                  if (n.metrics.maxScrollExtent > 0 && n.metrics.extentAfter < 1200) {
                    widget.onNearEnd!();
                  }
                  return false;
                },
                child: rawScrollView,
              );

        if (!canZoom) return scrollView;

        return Stack(
          children: [
            Listener(
              onPointerDown: (e) {
                if (!_isTouchLike(e.kind)) return;
                _activePointers[e.pointer] = e.localPosition;
                if (_activePointers.length >= 2) {
                  _multiTouchActive = true;
                  if (_pinchPair == null) {
                    _pinchPair = _pickPinchPair();
                    _pinchStartSpan = _pairSpan(_pinchPair);
                    _pinchStartCols = cols;
                    _lastAppliedCols = cols;
                  }
                }
              },
              onPointerMove: (e) {
                if (!_activePointers.containsKey(e.pointer)) return;
                _activePointers[e.pointer] = e.localPosition;
                if (_activePointers.length < 2) return;
                final pair = _pinchPair ?? _pickPinchPair();
                if (pair != _pinchPair) {
                  _pinchPair = pair;
                  _pinchStartSpan = _pairSpan(pair);
                  _pinchStartCols = cols;
                  _lastAppliedCols = cols;
                  return;
                }
                final curSpan = _pairSpan(pair);
                if (!_isPinching) {
                  if (curSpan != null && curSpan >= 24.0) {
                    _pinchStartSpan = curSpan;
                    _pinchStartCols = cols;
                    _lastAppliedCols = cols;
                    setState(() => _isPinching = true);
                  }
                  return;
                }
                final startSpan = _pinchStartSpan;
                final startCols = _pinchStartCols;
                if (startSpan == null ||
                    startCols == null ||
                    curSpan == null ||
                    startSpan < 24.0) {
                  return;
                }
                final nextCols = computeZoomedColumnCount(
                  startCols: startCols,
                  scale: curSpan / startSpan,
                  minCols: minCols,
                  maxCols: maxCols,
                );
                _applyZoomCols(cols, nextCols, haptic: true);
              },
              onPointerUp: (e) {
                _activePointers.remove(e.pointer);
                if (_activePointers.isEmpty) {
                  _multiTouchActive = false;
                }
                if (_activePointers.length < 2) {
                  _pinchPair = null;
                  _pinchStartSpan = null;
                  _pinchStartCols = null;
                  _lastAppliedCols = null;
                  if (_isPinching) setState(() => _isPinching = false);
                } else if (_pinchPair != null &&
                    (e.pointer == _pinchPair!.$1 || e.pointer == _pinchPair!.$2)) {
                  // Rebase seamlessly onto the remaining two pointers.
                  _pinchPair = _pickPinchPair();
                  _pinchStartSpan = _pairSpan(_pinchPair);
                  _pinchStartCols = cols;
                  _lastAppliedCols = cols;
                }
              },
              onPointerCancel: (e) {
                _activePointers.remove(e.pointer);
                if (_activePointers.isEmpty) {
                  _multiTouchActive = false;
                }
                if (_activePointers.length < 2) {
                  _pinchPair = null;
                  _pinchStartSpan = null;
                  _pinchStartCols = null;
                  _lastAppliedCols = null;
                  if (_isPinching) setState(() => _isPinching = false);
                } else if (_pinchPair != null &&
                    (e.pointer == _pinchPair!.$1 || e.pointer == _pinchPair!.$2)) {
                  _pinchPair = _pickPinchPair();
                  _pinchStartSpan = _pairSpan(_pinchPair);
                  _pinchStartCols = cols;
                  _lastAppliedCols = cols;
                }
              },
              onPointerSignal: (event) {
                if (event is PointerScrollEvent &&
                    HardwareKeyboard.instance.isControlPressed) {
                  GestureBinding.instance.pointerSignalResolver.register(
                    event,
                    (resolved) {
                      final scroll = resolved as PointerScrollEvent;
                      if (scroll.scrollDelta.dy == 0) return;
                      final delta = scroll.scrollDelta.dy < 0 ? -1 : 1;
                      final nextCols = (cols + delta).clamp(minCols, maxCols);
                      _lastAppliedCols = null;
                      _applyZoomCols(cols, nextCols, haptic: false);
                    },
                  );
                }
              },
              child: scrollView,
            ),
            IgnorePointer(
              child: AnimatedOpacity(
                duration: const Duration(milliseconds: 160),
                opacity: _zoomBadgeCols != null ? 1.0 : 0.0,
                child: Align(
                  alignment: Alignment.topCenter,
                  child: Padding(
                    padding: const EdgeInsets.only(top: 12),
                    child: Container(
                      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
                      decoration: BoxDecoration(
                        color: scheme.inverseSurface.withValues(alpha: 0.9),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(
                        '${_zoomBadgeCols ?? cols} cols',
                        style: Theme.of(context).textTheme.labelMedium?.copyWith(
                              color: scheme.onInverseSurface,
                              fontWeight: FontWeight.w600,
                            ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}

bool isGifAsset(rust.FrbAsset asset) =>
    asset.mimeType.toLowerCase() == 'image/gif' ||
    asset.filename.toLowerCase().endsWith('.gif');

class AssetTileWidget extends StatefulWidget {
  const AssetTileWidget({
    super.key,
    required this.asset,
    required this.onTap,
    this.selected = false,
    this.selectionMode = false,
    this.onToggleSelect,
    this.onRangeSelect,
    this.onLongPressSelect,
  });

  final rust.FrbAsset asset;
  final VoidCallback onTap;
  final bool selected;
  final bool selectionMode;
  final VoidCallback? onToggleSelect;
  final VoidCallback? onRangeSelect;
  final VoidCallback? onLongPressSelect;

  @override
  State<AssetTileWidget> createState() => _AssetTileWidgetState();
}

class _AssetTileWidgetState extends State<AssetTileWidget> {
  bool _hovered = false;

  void _handleTap() {
    final kb = HardwareKeyboard.instance;
    if (kb.isShiftPressed && widget.onRangeSelect != null) {
      widget.onRangeSelect!();
      return;
    }
    if ((kb.isControlPressed || kb.isMetaPressed) && widget.onToggleSelect != null) {
      widget.onToggleSelect!();
      return;
    }
    if (widget.selectionMode && widget.onToggleSelect != null) {
      widget.onToggleSelect!();
      return;
    }
    widget.onTap();
  }

  void _handleLongPress() {
    if (widget.onLongPressSelect == null) return;
    unawaited(HapticFeedback.mediumImpact());
    widget.onLongPressSelect!();
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final asset = widget.asset;
    final hasThumb = asset.thumbPath.isNotEmpty;
    final selectable = widget.onToggleSelect != null || widget.onLongPressSelect != null;
    final showCheckbox = selectable && (widget.selected || widget.selectionMode || _hovered);

    return MouseRegion(
      onEnter: selectable ? (_) => setState(() => _hovered = true) : null,
      onExit: selectable ? (_) => setState(() => _hovered = false) : null,
      child: GestureDetector(
        onTap: _handleTap,
        onLongPress: widget.onLongPressSelect != null ? _handleLongPress : null,
        child: AnimatedScale(
          duration: const Duration(milliseconds: 120),
          scale: widget.selected ? 0.90 : 1.0,
          child: ClipRRect(
            borderRadius: BorderRadius.circular(6),
            child: Container(
              decoration: BoxDecoration(
                color: scheme.surfaceContainerHigh,
                border: widget.selected
                    ? Border.all(color: scheme.primary, width: 2.5)
                    : null,
                borderRadius: BorderRadius.circular(6),
              ),
              child: Stack(
                fit: StackFit.expand,
                children: [
                  if (hasThumb)
                    Image.file(
                      File(asset.thumbPath),
                      fit: BoxFit.cover,
                      cacheWidth: 256,
                      gaplessPlayback: true,
                      errorBuilder: (_, _, _) => const SizedBox.shrink(),
                    ),
                  if (widget.selected)
                    Container(color: scheme.primary.withValues(alpha: 0.18)),
                  if (asset.isVideo)
                    Positioned(
                      right: 6,
                      bottom: 6,
                      child: Container(
                        padding: const EdgeInsets.all(4),
                        decoration: BoxDecoration(
                          color: Colors.black.withValues(alpha: 0.62),
                          shape: BoxShape.circle,
                        ),
                        child: const Icon(Icons.play_arrow_rounded, size: 16, color: Colors.white),
                      ),
                    ),
                  if (!asset.isVideo && isGifAsset(asset))
                    Positioned(
                      right: 6,
                      bottom: 6,
                      child: Container(
                        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                        decoration: BoxDecoration(
                          color: Colors.black.withValues(alpha: 0.68),
                          borderRadius: BorderRadius.circular(999),
                        ),
                        child: const Text(
                          'GIF',
                          style: TextStyle(
                            color: Colors.white,
                            fontSize: 9,
                            fontWeight: FontWeight.w700,
                            letterSpacing: 0.5,
                          ),
                        ),
                      ),
                    ),
                  if (asset.isFavorite)
                    Positioned(
                      left: showCheckbox ? null : 6,
                      right: showCheckbox ? 6 : null,
                      top: 6,
                      child: const Icon(
                        Icons.favorite_rounded,
                        size: 16,
                        color: Color(0xFFFF8A9A),
                        shadows: [Shadow(color: Colors.black54, blurRadius: 4)],
                      ),
                    ),
                  if (showCheckbox)
                    Positioned(
                      left: 5,
                      top: 5,
                      child: GestureDetector(
                        behavior: HitTestBehavior.opaque,
                        onTap: widget.onToggleSelect ?? widget.onLongPressSelect,
                        child: Container(
                          width: 24,
                          height: 24,
                          decoration: BoxDecoration(
                            color: widget.selected
                                ? scheme.primary
                                : Colors.black.withValues(alpha: 0.42),
                            shape: BoxShape.circle,
                            border: Border.all(
                              color: widget.selected ? scheme.primary : Colors.white,
                              width: 1.8,
                            ),
                          ),
                          child: widget.selected
                              ? Icon(
                                  Icons.check_rounded,
                                  size: 15,
                                  color: scheme.onPrimary,
                                )
                              : null,
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
