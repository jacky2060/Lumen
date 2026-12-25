import 'dart:io';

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
      ? (density == 0 ? 92.0 : (density == 1 ? 116.0 : 160.0))
      : (density == 0 ? 132.0 : (density == 1 ? 180.0 : 240.0));
  final gap = isCompact ? 3.0 : 6.0;
  final minCols = isCompact ? 3 : 2;
  final raw = ((width.clamp(180, 10000) + gap) / (target + gap)).floor();
  return raw < minCols ? minCols : raw;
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
    this.bottomPadding = 16,
  });

  final List<rust.FrbAsset> assets;
  final int groupMode;
  final int density;
  final bool isCompact;
  final String storageKey;
  final void Function(List<rust.FrbAsset> list, int index) onTapAsset;
  final void Function(List<rust.FrbAsset> visible) onRequestThumbs;
  final double bottomPadding;

  @override
  State<AssetGrid> createState() => _AssetGridState();
}

class _AssetGridState extends State<AssetGrid> {
  List<AssetGridSection> _sections = const [];
  List<int> _offsets = const [];
  int _cachedLen = -1;
  int _cachedGroupMode = -1;
  int? _cachedFirstId;
  int? _cachedLastId;
  String _cachedFirstDate = '';
  String _cachedLastDate = '';

  void _ensureSections() {
    final assets = widget.assets;
    final len = assets.length;
    final firstId = len > 0 ? assets.first.id : null;
    final lastId = len > 0 ? assets.last.id : null;
    final firstDate = len > 0 ? assets.first.dateKey : '';
    final lastDate = len > 0 ? assets.last.dateKey : '';
    if (len == _cachedLen &&
        widget.groupMode == _cachedGroupMode &&
        firstId == _cachedFirstId &&
        lastId == _cachedLastId &&
        firstDate == _cachedFirstDate &&
        lastDate == _cachedLastDate) {
      return;
    }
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

  @override
  Widget build(BuildContext context) {
    _ensureSections();
    final sections = _sections;
    final offsets = _offsets;
    final gap = widget.isCompact ? 3.0 : 6.0;

    return LayoutBuilder(
      builder: (context, constraints) {
        final cols = computeGridCrossAxisCount(
          constraints.maxWidth,
          density: widget.density,
          isCompact: widget.isCompact,
        );
        final scheme = Theme.of(context).colorScheme;

        return CustomScrollView(
          key: PageStorageKey<String>(widget.storageKey),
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
                    return AssetTileWidget(
                      asset: item,
                      onTap: () => widget.onTapAsset(widget.assets, flatIdx),
                    );
                  },
                  childCount: sections[si].items.length,
                ),
              ),
            ],
            SliverToBoxAdapter(child: SizedBox(height: widget.bottomPadding)),
          ],
        );
      },
    );
  }
}

bool isGifAsset(rust.FrbAsset asset) =>
    asset.mimeType.toLowerCase() == 'image/gif' ||
    asset.filename.toLowerCase().endsWith('.gif');

class AssetTileWidget extends StatelessWidget {
  const AssetTileWidget({
    super.key,
    required this.asset,
    required this.onTap,
  });

  final rust.FrbAsset asset;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final hasThumb = asset.thumbPath.isNotEmpty;

    return GestureDetector(
      onTap: onTap,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(6),
        child: Container(
          color: scheme.surfaceContainerHigh,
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
                const Positioned(
                  left: 6,
                  top: 6,
                  child: Icon(
                    Icons.favorite_rounded,
                    size: 16,
                    color: Color(0xFFFF8A9A),
                    shadows: [Shadow(color: Colors.black54, blurRadius: 4)],
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}
