import 'dart:io';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../state/lumen_state.dart';
import '../widgets/asset_grid.dart';
import '../widgets/selection_action_bar.dart';

class TimelineView extends StatefulWidget {
  const TimelineView({
    super.key,
    required this.isCompact,
    required this.bottomClearance,
  });

  final bool isCompact;
  final double bottomClearance;

  @override
  State<TimelineView> createState() => _TimelineViewState();
}

class _TimelineViewState extends State<TimelineView> {
  final _dirCtrl = TextEditingController();

  @override
  void dispose() {
    _dirCtrl.dispose();
    super.dispose();
  }

  Widget _buildColumnStepper(
    BuildContext context, {
    required int cols,
    required int minCols,
    required int maxCols,
    required ValueChanged<int> onChanged,
  }) {
    final scheme = Theme.of(context).colorScheme;
    return Tooltip(
      message: 'Columns (pinch or Ctrl+scroll)',
      child: Container(
        height: 36,
        decoration: BoxDecoration(
          color: scheme.surfaceContainerHigh,
          borderRadius: BorderRadius.circular(999),
          border: Border.all(color: scheme.outlineVariant.withValues(alpha: 0.6)),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            IconButton(
              visualDensity: VisualDensity.compact,
              constraints: const BoxConstraints(minWidth: 30, minHeight: 30),
              padding: EdgeInsets.zero,
              iconSize: 16,
              tooltip: 'Fewer columns (zoom in)',
              icon: const Icon(Icons.remove_rounded),
              onPressed: cols > minCols ? () => onChanged(cols - 1) : null,
            ),
            Text(
              '$cols',
              style: Theme.of(context).textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
            ),
            IconButton(
              visualDensity: VisualDensity.compact,
              constraints: const BoxConstraints(minWidth: 30, minHeight: 30),
              padding: EdgeInsets.zero,
              iconSize: 16,
              tooltip: 'More columns (zoom out)',
              icon: const Icon(Icons.add_rounded),
              onPressed: cols < maxCols ? () => onChanged(cols + 1) : null,
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final pad = widget.isCompact ? 8.0 : 16.0;

    return LayoutBuilder(
      builder: (context, constraints) {
        final gridWidth = (constraints.maxWidth - pad * 2).clamp(180.0, 10000.0);
        final useCompactControls = widget.isCompact || constraints.maxWidth < 720;
        final maxCols = computeMaxGridColumns(
          gridWidth,
          isCompact: widget.isCompact,
        );
        const minCols = 2;
        final defaultCols = widget.isCompact
            ? 4
            : computeGridCrossAxisCount(
                gridWidth,
                density: 1,
                isCompact: false,
              );
        final effectiveCols = (widget.isCompact
                ? s.timelineCompactCols
                : (s.timelineDesktopCols ?? defaultCols))
            .clamp(minCols, maxCols);

        return SelectionShortcuts(
          enabled: !s.viewerOpen,
          selectionMode: s.isSelectionMode,
          hasItems: s.timelineAssets.isNotEmpty,
          onClear: s.clearSelection,
          onSelectAll: () => s.selectAllAssets(s.timelineAssets),
          onDelete: () async {
            if (await confirmTrashSelected(context, s.selectedAssetIds.length)) {
              await s.trashSelected(s.timelineAssets);
            }
          },
          child: Padding(
              padding: EdgeInsets.fromLTRB(pad, widget.isCompact ? 8 : 14, pad, 0),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  // Top bar (contextual action bar when selecting)
                  if (s.isSelectionMode)
                    SelectionActionBar(
                      selectedCount: s.selectedAssetIds.length,
                      totalCount: s.timelineAssets.length,
                      onClear: s.clearSelection,
                      onSelectAll: () => s.selectAllAssets(s.timelineAssets),
                      onShare: () => s.shareSelected(s.timelineAssets),
                      onDelete: () async {
                        if (await confirmTrashSelected(context, s.selectedAssetIds.length)) {
                          await s.trashSelected(s.timelineAssets);
                        }
                      },
                    )
                  else
                    Row(
                      children: [
                        if (widget.isCompact)
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text(
                                  'Photos',
                                  style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                                        fontWeight: FontWeight.w700,
                                      ),
                                ),
                                Text(
                                  s.statsSummary,
                                  overflow: TextOverflow.ellipsis,
                                  style: Theme.of(context).textTheme.labelSmall?.copyWith(
                                        color: scheme.onSurfaceVariant,
                                      ),
                                ),
                              ],
                            ),
                          )
                        else ...[
                          Text(
                            'Timeline',
                            style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                                  fontWeight: FontWeight.w700,
                                ),
                          ),
                          const Spacer(),
                        ],
                        if (!useCompactControls) ...[
                          for (final (idx, label) in [(0, 'Day'), (1, 'Month'), (2, 'Flat')]) ...[
                            ChoiceChip(
                              label: Text(label),
                              visualDensity: VisualDensity.compact,
                              selected: s.timelineGroupMode == idx,
                              onSelected: (_) => s.setTimelineGroupMode(idx),
                            ),
                            const SizedBox(width: 4),
                          ],
                          const SizedBox(width: 6),
                        ],
                        if (s.timelineGridMode) ...[
                          _buildColumnStepper(
                            context,
                            cols: effectiveCols,
                            minCols: minCols,
                            maxCols: maxCols,
                            onChanged: (next) => s.setTimelineColumnCount(
                              next,
                              isCompact: widget.isCompact,
                              minCols: minCols,
                              maxCols: maxCols,
                            ),
                          ),
                          const SizedBox(width: 4),
                        ],
                        IconButton.filledTonal(
                          tooltip: s.timelineGridMode ? 'List view' : 'Grid view',
                          icon: Icon(
                            s.timelineGridMode ? Icons.view_list_rounded : Icons.grid_view_rounded,
                          ),
                          onPressed: s.toggleTimelineGridMode,
                        ),
                        const SizedBox(width: 4),
                        IconButton.filledTonal(
                          tooltip: 'Rescan library',
                          icon: const Icon(Icons.refresh_rounded),
                          onPressed: () => s.runScanNow(),
                        ),
                      ],
                    ),
                  const SizedBox(height: 8),
                  // Filter chips
                  SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: Row(
                      children: [
                        for (final (idx, label) in [
                          (0, 'All'),
                          (1, 'Favorites'),
                          (2, 'Photos'),
                          (3, 'Videos'),
                        ]) ...[
                          FilterChip(
                            label: Text(label),
                            visualDensity: VisualDensity.compact,
                            selected: s.timelineFilter == idx,
                            onSelected: (_) => s.setTimelineFilter(idx),
                          ),
                          const SizedBox(width: 6),
                        ],
                        if (useCompactControls)
                          ActionChip(
                            visualDensity: VisualDensity.compact,
                            label: Text(
                              s.timelineGroupMode == 0
                                  ? 'Day'
                                  : (s.timelineGroupMode == 1 ? 'Month' : 'Flat'),
                            ),
                            onPressed: () =>
                                s.setTimelineGroupMode((s.timelineGroupMode + 1) % 3),
                          ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 8),
                  // Body
                  Expanded(
                    child: s.timelineAssets.isEmpty
                        ? _buildEmptyState(context, s)
                        : s.timelineGridMode
                            ? AssetGrid(
                                assets: s.timelineAssets,
                                groupMode: s.timelineGroupMode,
                                density: 1,
                                columnCount: effectiveCols,
                                minColumns: minCols,
                                maxColumns: maxCols,
                                onColumnCountChanged: (next) => s.setTimelineColumnCount(
                                  next,
                                  isCompact: widget.isCompact,
                                  minCols: minCols,
                                  maxCols: maxCols,
                                ),
                                isCompact: widget.isCompact,
                                storageKey:
                                    'timeline_grid_${s.timelineFilter}_${s.timelineGroupMode}',
                                bottomPadding: widget.bottomClearance,
                                selectedIds: s.selectedAssetIds,
                                selectionMode: s.isSelectionMode,
                                onToggleSelect: (a, _) => s.toggleAssetSelection(a.id),
                                onRangeSelect: (_, idx) =>
                                    s.selectAssetRange(s.timelineAssets, idx),
                                onLongPressSelect: (a, _) => s.toggleAssetSelection(a.id),
                                onTapAsset: s.openViewer,
                                onRequestThumbs: s.requestThumbsFor,
                                onNearEnd: s.loadMoreTimeline,
                              )
                            : NotificationListener<ScrollNotification>(
                                onNotification: (n) {
                                  if (n.metrics.maxScrollExtent > 0 &&
                                      n.metrics.extentAfter < 800) {
                                    s.loadMoreTimeline();
                                  }
                                  return false;
                                },
                                child: ListView.separated(
                                key: const PageStorageKey('timeline_list'),
                                padding: EdgeInsets.only(bottom: widget.bottomClearance),
                                itemCount: s.timelineAssets.length,
                                separatorBuilder: (_, _) => const SizedBox(height: 6),
                                itemBuilder: (context, i) {
                                  final a = s.timelineAssets[i];
                                  final selected = s.selectedAssetIds.contains(a.id);
                                  if (a.thumbPath.isEmpty) s.requestThumbsFor([a]);
                                  return ListTile(
                                    shape: RoundedRectangleBorder(
                                      borderRadius: BorderRadius.circular(12),
                                    ),
                                    selected: selected,
                                    selectedTileColor:
                                        scheme.primaryContainer.withValues(alpha: 0.45),
                                    tileColor: scheme.surfaceContainer,
                                    leading: Stack(
                                      clipBehavior: Clip.none,
                                      children: [
                                        ClipRRect(
                                          borderRadius: BorderRadius.circular(8),
                                          child: SizedBox(
                                            width: 48,
                                            height: 48,
                                            child: a.thumbPath.isNotEmpty
                                                ? Image.file(
                                                    File(a.thumbPath),
                                                    fit: BoxFit.cover,
                                                    cacheWidth: 128,
                                                  )
                                                : Container(color: scheme.surfaceContainerHigh),
                                          ),
                                        ),
                                        if (selected)
                                          Positioned(
                                            right: -4,
                                            top: -4,
                                            child: CircleAvatar(
                                              radius: 10,
                                              backgroundColor: scheme.primary,
                                              child: Icon(
                                                Icons.check_rounded,
                                                size: 13,
                                                color: scheme.onPrimary,
                                              ),
                                            ),
                                          ),
                                      ],
                                    ),
                                    title: Text(
                                      a.filename,
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                    ),
                                    subtitle: Text(
                                      '${a.width ?? 0}×${a.height ?? 0} • ${a.dateKey}',
                                      style: Theme.of(context).textTheme.bodySmall,
                                    ),
                                    trailing: s.isSelectionMode
                                        ? Checkbox(
                                            value: selected,
                                            onChanged: (_) => s.toggleAssetSelection(a.id),
                                          )
                                        : (a.isFavorite
                                            ? const Icon(
                                                Icons.favorite_rounded,
                                                color: Color(0xFFFF8A9A),
                                                size: 18,
                                              )
                                            : null),
                                    onLongPress: () => s.toggleAssetSelection(a.id),
                                    onTap: () {
                                      final kb = HardwareKeyboard.instance;
                                      if (kb.isShiftPressed) {
                                        s.selectAssetRange(s.timelineAssets, i);
                                      } else if (kb.isControlPressed ||
                                          kb.isMetaPressed ||
                                          s.isSelectionMode) {
                                        s.toggleAssetSelection(a.id);
                                      } else {
                                        s.openViewer(s.timelineAssets, i);
                                      }
                                    },
                                  );
                                },
                              ),
                            ),
                  ),
                ],
              ),
          ),
        );
      },
    );
  }

  Widget _buildEmptyState(BuildContext context, LumenState s) {
    final scheme = Theme.of(context).colorScheme;
    final needsPerm = s.isAndroid && !s.mediaPermissionGranted;

    return Card(
      child: Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 440),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(Icons.photo_outlined, size: 48, color: scheme.onSurfaceVariant),
                const SizedBox(height: 12),
                Text(
                  s.timelineFilter == 1
                      ? 'No favorites yet'
                      : (s.timelineFilter == 2
                          ? 'No photos found'
                          : (s.timelineFilter == 3 ? 'No videos found' : 'No media indexed yet')),
                  style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600),
                ),
                const SizedBox(height: 6),
                Text(
                  needsPerm
                      ? 'Grant photos & videos access so Lumen can index your gallery.'
                      : (s.timelineFilter == 0
                          ? 'Add a watched folder below or in Settings, then refresh.'
                          : 'Switch back to All to view your library.'),
                  textAlign: TextAlign.center,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
                ),
                const SizedBox(height: 16),
                if (needsPerm)
                  FilledButton(
                    onPressed: s.requestAndroidMediaPermission,
                    child: const Text('Grant Media Access'),
                  )
                else if (s.timelineFilter == 0) ...[
                  TextField(
                    controller: _dirCtrl,
                    decoration: InputDecoration(
                      hintText: s.isAndroid ? '/storage/emulated/0/Pictures' : '/home/user/Pictures',
                    ),
                    onSubmitted: (v) async {
                      await s.addWatchedDir(v);
                      _dirCtrl.clear();
                    },
                  ),
                  const SizedBox(height: 10),
                  Wrap(
                    alignment: WrapAlignment.center,
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      FilledButton.tonal(
                        onPressed: s.browseAndAddFolder,
                        child: const Text('Browse...'),
                      ),
                      FilledButton(
                        onPressed: () async {
                          await s.addWatchedDir(_dirCtrl.text);
                          _dirCtrl.clear();
                        },
                        child: const Text('Add Folder'),
                      ),
                    ],
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}
