import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../state/lumen_state.dart';

class LibraryView extends StatelessWidget {
  const LibraryView({
    super.key,
    required this.isCompact,
    required this.bottomClearance,
  });

  final bool isCompact;
  final double bottomClearance;

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final pad = isCompact ? 10.0 : 18.0;

    return ListView(
      key: const PageStorageKey('library_scroll'),
      padding: EdgeInsets.fromLTRB(pad, 12, pad, bottomClearance),
      children: [
        Text(
          'Library',
          style: Theme.of(context).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
        ),
        const SizedBox(height: 12),
        // Shortcut tiles: size columns from actual pane width with natural IntrinsicHeight
        // so cards never clip Smart Index metrics or balloon into giant empty squares.
        LayoutBuilder(
          builder: (context, constraints) {
            const gap = 10.0;
            final cols = constraints.maxWidth >= 720 ? 4 : 2;
            final tiles = [
              _ShortcutTile(
                icon: Icons.favorite_rounded,
                title: 'Favorites',
                subtitle: '${s.favoriteCount} items',
                onTap: () {
                  s.setTimelineFilter(1);
                  s.navigate(LumenTab.timeline, resetTimelineFilter: false);
                },
              ),
              _ShortcutTile(
                icon: Icons.content_copy_rounded,
                title: 'Duplicates',
                subtitle: s.duplicateCount == 1 ? '1 group' : '${s.duplicateCount} groups',
                onTap: () => s.navigate(LumenTab.duplicates),
              ),
              _SmartIndexTile(state: s),
              _ShortcutTile(
                icon: Icons.settings_rounded,
                title: 'Settings',
                subtitle: s.watcherStatus,
                onTap: () => s.navigate(LumenTab.settings),
              ),
            ];

            final rows = <Widget>[];
            for (var i = 0; i < tiles.length; i += cols) {
              if (i > 0) rows.add(const SizedBox(height: gap));
              rows.add(
                IntrinsicHeight(
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      for (var j = 0; j < cols; j++) ...[
                        if (j > 0) const SizedBox(width: gap),
                        Expanded(
                          child: i + j < tiles.length
                              ? ConstrainedBox(
                                  constraints: const BoxConstraints(minHeight: 108),
                                  child: tiles[i + j],
                                )
                              : const SizedBox.shrink(),
                        ),
                      ],
                    ],
                  ),
                ),
              );
            }
            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: rows,
            );
          },
        ),
        const SizedBox(height: 20),

        // Folder Albums strip
        _SectionHeader(
          title: 'Albums',
          count: s.albums.length,
          onSeeAll: () => s.setCategoriesMode(CategoriesMode.albumsGrid, isAlbum: true),
        ),
        const SizedBox(height: 8),
        if (s.albums.isEmpty)
          Text(
            'No folder albums yet.',
            style: Theme.of(context).textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
          )
        else
          SizedBox(
            height: 132,
            child: ListView.separated(
              scrollDirection: Axis.horizontal,
              itemCount: s.albums.length.clamp(0, 12),
              separatorBuilder: (_, _) => const SizedBox(width: 10),
              itemBuilder: (context, i) {
                final a = s.albums[i];
                return _PreviewCard(
                  title: a.name,
                  subtitle: '${a.assetCount} items',
                  coverPath: a.coverPath,
                  onTap: () => s.openAlbum(a),
                );
              },
            ),
          ),

        const SizedBox(height: 20),

        // Categories strip
        _SectionHeader(
          title: 'Categories',
          count: s.categories.length,
          onSeeAll: () => s.setCategoriesMode(CategoriesMode.categoriesGrid, isAlbum: false),
        ),
        if (!s.activeEngineInstalled) ...[
          const SizedBox(height: 6),
          Card(
            color: scheme.secondaryContainer,
            margin: EdgeInsets.zero,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              child: Row(
                children: [
                  Icon(Icons.warning_amber_rounded, size: 18, color: scheme.onSecondaryContainer),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      'Download a Smart Search model in Settings to populate Categories.',
                      style: Theme.of(context)
                          .textTheme
                          .bodySmall
                          ?.copyWith(color: scheme.onSecondaryContainer),
                    ),
                  ),
                  TextButton(
                    onPressed: () => s.navigate(LumenTab.settings),
                    child: const Text('Settings'),
                  ),
                ],
              ),
            ),
          ),
        ],
        const SizedBox(height: 8),
        if (s.categories.isEmpty)
          Text(
            'No categories yet.',
            style: Theme.of(context).textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
          )
        else
          SizedBox(
            height: 132,
            child: ListView.separated(
              scrollDirection: Axis.horizontal,
              itemCount: s.categories.length.clamp(0, 12),
              separatorBuilder: (_, _) => const SizedBox(width: 10),
              itemBuilder: (context, i) {
                final c = s.categories[i];
                return _PreviewCard(
                  title: c.name,
                  subtitle: '${c.assetCount} items',
                  coverPath: c.coverPath,
                  onTap: () => s.openCategory(c),
                );
              },
            ),
          ),

        const SizedBox(height: 20),

        // People circular strip
        _SectionHeader(
          title: 'People',
          count: s.people.length,
          onSeeAll: () {
            s.peopleMode = PeopleMode.grid;
            s.navigate(LumenTab.people);
          },
        ),
        const SizedBox(height: 8),
        if (s.people.isEmpty)
          Text(
            s.faceModelInstalled
                ? 'Run Face Grouping scan to discover people.'
                : 'Download a Face Grouping model in Settings.',
            style: Theme.of(context).textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
          )
        else
          SizedBox(
            height: 112,
            child: ListView.separated(
              scrollDirection: Axis.horizontal,
              itemCount: s.people.length.clamp(0, 16),
              separatorBuilder: (_, _) => const SizedBox(width: 12),
              itemBuilder: (context, i) {
                final p = s.people[i];
                return InkWell(
                  borderRadius: BorderRadius.circular(14),
                  onTap: () => s.openPerson(p),
                  child: SizedBox(
                    width: 78,
                    child: Column(
                      children: [
                        CircleAvatar(
                          radius: 34,
                          backgroundColor: scheme.surfaceContainerHigh,
                          backgroundImage: p.coverPath.isNotEmpty ? FileImage(File(p.coverPath)) : null,
                          child: p.coverPath.isEmpty
                              ? Icon(Icons.person_rounded, color: scheme.onSurfaceVariant)
                              : null,
                        ),
                        const SizedBox(height: 6),
                        Text(
                          p.name,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: Theme.of(context).textTheme.labelMedium,
                        ),
                      ],
                    ),
                  ),
                );
              },
            ),
          ),
      ],
    );
  }
}

class _SectionHeader extends StatelessWidget {
  const _SectionHeader({required this.title, required this.count, required this.onSeeAll});
  final String title;
  final int count;
  final VoidCallback onSeeAll;

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        Text(
          title,
          style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600),
        ),
        const SizedBox(width: 6),
        Text(
          '$count',
          style: Theme.of(context).textTheme.labelMedium?.copyWith(
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
        ),
        const Spacer(),
        TextButton(onPressed: onSeeAll, child: const Text('See All')),
      ],
    );
  }
}

class _SmartIndexTile extends StatelessWidget {
  const _SmartIndexTile({required this.state});
  final LumenState state;

  @override
  Widget build(BuildContext context) {
    final s = state;
    final scheme = Theme.of(context).colorScheme;
    final anyModel = s.activeEngineInstalled || s.faceModelInstalled || s.ocrModelInstalled;
    final paused = s.autoPausedSummary;
    final embedPaused = paused.contains('Embeddings');
    final facePaused = paused.contains('Faces');
    final ocrPaused = paused.contains('OCR');

    VoidCallback? onTap;
    if (s.scanActive) {
      onTap = null;
    } else if (!anyModel) {
      onTap = () => s.navigate(LumenTab.settings);
    } else {
      onTap = s.runScanAll;
    }

    return Card(
      color: scheme.surfaceContainer,
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: s.scanActive
              ? Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Row(
                      children: [
                        SizedBox(
                          width: 18,
                          height: 18,
                          child: CircularProgressIndicator(
                            strokeWidth: 2,
                            color: scheme.primary,
                          ),
                        ),
                        const Spacer(),
                        if (s.scanTotal > 0)
                          Text(
                            '${s.scanDone}/${s.scanTotal}',
                            style: Theme.of(context).textTheme.labelSmall?.copyWith(
                                  color: scheme.onSurfaceVariant,
                                  fontFeatures: const [FontFeature.tabularFigures()],
                                ),
                          ),
                      ],
                    ),
                    const SizedBox(height: 10),
                    Text(
                      s.scanStopping
                          ? 'Stopping…'
                          : (s.scanPhase.isNotEmpty ? s.scanPhase : 'Scanning...'),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: Theme.of(context)
                          .textTheme
                          .titleSmall
                          ?.copyWith(fontWeight: FontWeight.w600),
                    ),
                    const SizedBox(height: 5),
                    LinearProgressIndicator(value: s.scanProgress > 0 ? s.scanProgress : null),
                    if (s.scanCurrentFile.isNotEmpty) ...[
                      const SizedBox(height: 4),
                      Text(
                        s.scanCurrentFile,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: Theme.of(context)
                            .textTheme
                            .labelSmall
                            ?.copyWith(color: scheme.onSurfaceVariant),
                      ),
                    ],
                  ],
                )
              : Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Row(
                      children: [
                        Icon(Icons.auto_awesome_outlined, color: scheme.primary),
                        const Spacer(),
                        if (!anyModel)
                          Icon(Icons.download_rounded, size: 18, color: scheme.onSurfaceVariant)
                        else if (paused.isNotEmpty)
                          Icon(Icons.warning_amber_rounded, size: 18, color: scheme.error)
                        else
                          Icon(Icons.radar_rounded, size: 18, color: scheme.onSurfaceVariant),
                      ],
                    ),
                    const SizedBox(height: 10),
                    Text(
                      'Smart Index',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: Theme.of(context)
                          .textTheme
                          .titleSmall
                          ?.copyWith(fontWeight: FontWeight.w600),
                    ),
                    const SizedBox(height: 3),
                    if (!anyModel)
                      Text(
                        'No models installed\nTap to open Settings',
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: Theme.of(context)
                            .textTheme
                            .labelSmall
                            ?.copyWith(color: scheme.onSurfaceVariant),
                      )
                    else ...[
                      _ScanMetricRow(
                        label: 'Embed',
                        value: s.activeEngineInstalled
                            ? '${s.embeddedCount}/${s.totalEmbeddable}'
                            : 'No model',
                        paused: embedPaused,
                        done: s.activeEngineInstalled &&
                            s.totalEmbeddable > 0 &&
                            s.embeddedCount >= s.totalEmbeddable,
                      ),
                      const SizedBox(height: 2),
                      _ScanMetricRow(
                        label: 'Faces',
                        value: s.faceModelInstalled ? '${s.faceDone}/${s.faceTotal}' : 'No model',
                        paused: facePaused,
                        done: s.faceModelInstalled &&
                            s.faceTotal > 0 &&
                            s.faceDone >= s.faceTotal,
                      ),
                      const SizedBox(height: 2),
                      _ScanMetricRow(
                        label: 'OCR',
                        value: s.ocrModelInstalled ? '${s.ocrDone}/${s.ocrTotal}' : 'No model',
                        paused: ocrPaused,
                        done: s.ocrModelInstalled &&
                            s.ocrTotal > 0 &&
                            s.ocrDone >= s.ocrTotal,
                      ),
                    ],
                  ],
                ),
        ),
      ),
    );
  }
}

class _ScanMetricRow extends StatelessWidget {
  const _ScanMetricRow({
    required this.label,
    required this.value,
    required this.paused,
    required this.done,
  });

  final String label;
  final String value;
  final bool paused;
  final bool done;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final valColor = paused
        ? scheme.error
        : done
            ? scheme.primary
            : scheme.onSurfaceVariant;
    return Row(
      children: [
        Text(
          label,
          style: Theme.of(context).textTheme.labelSmall?.copyWith(color: scheme.onSurfaceVariant),
        ),
        const SizedBox(width: 6),
        if (paused) ...[
          Icon(Icons.pause_circle_outline, size: 11, color: scheme.error),
          const SizedBox(width: 2),
        ],
        Expanded(
          child: Text(
            value,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            textAlign: TextAlign.right,
            style: Theme.of(context).textTheme.labelSmall?.copyWith(
                  color: valColor,
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
          ),
        ),
      ],
    );
  }
}

class _ShortcutTile extends StatelessWidget {
  const _ShortcutTile({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.onTap,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Card(
      color: scheme.surfaceContainer,
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(icon, color: scheme.primary),
              const SizedBox(height: 10),
              Text(
                title,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: Theme.of(context).textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600),
              ),
              const SizedBox(height: 3),
              Text(
                subtitle,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: Theme.of(context).textTheme.labelSmall?.copyWith(color: scheme.onSurfaceVariant),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _PreviewCard extends StatelessWidget {
  const _PreviewCard({
    required this.title,
    required this.subtitle,
    required this.coverPath,
    required this.onTap,
  });

  final String title;
  final String subtitle;
  final String coverPath;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return SizedBox(
      width: 112,
      child: InkWell(
        borderRadius: BorderRadius.circular(14),
        onTap: onTap,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(14),
              child: Container(
                height: 88,
                width: 112,
                color: scheme.surfaceContainerHigh,
                child: coverPath.isNotEmpty
                    ? Image.file(File(coverPath), fit: BoxFit.cover, cacheWidth: 256)
                    : Icon(Icons.photo_library_outlined, color: scheme.onSurfaceVariant),
              ),
            ),
            const SizedBox(height: 5),
            Text(
              title,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: Theme.of(context).textTheme.labelLarge?.copyWith(fontWeight: FontWeight.w600),
            ),
            Text(
              subtitle,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: Theme.of(context).textTheme.labelSmall?.copyWith(color: scheme.onSurfaceVariant),
            ),
          ],
        ),
      ),
    );
  }
}
