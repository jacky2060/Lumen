import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../state/lumen_state.dart';
import '../widgets/asset_grid.dart';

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

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final pad = widget.isCompact ? 8.0 : 16.0;

    return LayoutBuilder(
      builder: (context, constraints) {
        final useCompactControls = widget.isCompact || constraints.maxWidth < 720;
        return Padding(
          padding: EdgeInsets.fromLTRB(pad, widget.isCompact ? 8 : 14, pad, 0),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Top bar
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
                    if (s.timelineGridMode)
                      for (final (idx, label) in [(0, 'S'), (1, 'M'), (2, 'L')]) ...[
                        ChoiceChip(
                          label: Text(label),
                          visualDensity: VisualDensity.compact,
                          selected: s.timelineGridDensity == idx,
                          onSelected: (_) => s.setTimelineGridDensity(idx),
                        ),
                        const SizedBox(width: 4),
                      ],
                  ] else if (s.timelineGridMode) ...[
                    ActionChip(
                      visualDensity: VisualDensity.compact,
                      avatar: const Icon(Icons.apps_rounded, size: 16),
                      tooltip: 'Grid size (S / M / L)',
                      label: Text(
                        s.timelineGridDensity == 0
                            ? 'S'
                            : (s.timelineGridDensity == 1 ? 'M' : 'L'),
                      ),
                      onPressed: () =>
                          s.setTimelineGridDensity((s.timelineGridDensity + 1) % 3),
                    ),
                    const SizedBox(width: 4),
                  ],
                  IconButton.filledTonal(
                    tooltip: s.timelineGridMode ? 'List view' : 'Grid view',
                    icon: Icon(s.timelineGridMode ? Icons.view_list_rounded : Icons.grid_view_rounded),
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
                        onPressed: () => s.setTimelineGroupMode((s.timelineGroupMode + 1) % 3),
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
                        density: s.timelineGridDensity,
                        isCompact: widget.isCompact,
                        storageKey: 'timeline_grid_${s.timelineFilter}_${s.timelineGroupMode}',
                        bottomPadding: widget.bottomClearance,
                        onTapAsset: s.openViewer,
                        onRequestThumbs: s.requestThumbsFor,
                      )
                    : ListView.separated(
                        key: const PageStorageKey('timeline_list'),
                        padding: EdgeInsets.only(bottom: widget.bottomClearance),
                        itemCount: s.timelineAssets.length,
                        separatorBuilder: (_, _) => const SizedBox(height: 6),
                        itemBuilder: (context, i) {
                          final a = s.timelineAssets[i];
                          if (a.thumbPath.isEmpty) s.requestThumbsFor([a]);
                          return ListTile(
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                            tileColor: scheme.surfaceContainer,
                            leading: ClipRRect(
                              borderRadius: BorderRadius.circular(8),
                              child: SizedBox(
                                width: 48,
                                height: 48,
                                child: a.thumbPath.isNotEmpty
                                    ? Image.file(File(a.thumbPath), fit: BoxFit.cover, cacheWidth: 128)
                                    : Container(color: scheme.surfaceContainerHigh),
                              ),
                            ),
                            title: Text(a.filename, maxLines: 1, overflow: TextOverflow.ellipsis),
                            subtitle: Text(
                              '${a.width ?? 0}×${a.height ?? 0} • ${a.dateKey}',
                              style: Theme.of(context).textTheme.bodySmall,
                            ),
                            trailing: a.isFavorite
                                ? const Icon(Icons.favorite_rounded, color: Color(0xFFFF8A9A), size: 18)
                                : null,
                            onTap: () => s.openViewer(s.timelineAssets, i),
                          );
                        },
                      ),
          ),
        ],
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
