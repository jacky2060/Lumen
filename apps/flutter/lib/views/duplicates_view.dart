import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../state/lumen_state.dart';

class DuplicatesView extends StatelessWidget {
  const DuplicatesView({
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
    final pad = isCompact ? 8.0 : 16.0;

    final allAssets = s.duplicates.map((x) => x.asset).toList(growable: false);

    return Padding(
      padding: EdgeInsets.fromLTRB(pad, 10, pad, 0),
      child: Column(
        children: [
          Row(
            children: [
              IconButton(
                tooltip: 'Back to Library',
                icon: const Icon(Icons.arrow_back_rounded),
                onPressed: () => s.navigate(LumenTab.library),
              ),
              Text(
                'Duplicates',
                style: Theme.of(context).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
              ),
              const Spacer(),
              SegmentedButton<bool>(
                segments: const [
                  ButtonSegment(value: false, label: Text('Exact')),
                  ButtonSegment(value: true, label: Text('Near')),
                ],
                selected: {s.dupesNearMode},
                onSelectionChanged: (set) => s.setDupesNearMode(set.first),
              ),
            ],
          ),
          const SizedBox(height: 10),
          Expanded(
            child: s.dupesLoading
                ? Center(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const CircularProgressIndicator(),
                        const SizedBox(height: 12),
                        Text(
                          s.dupesNearMode
                              ? 'Finding near duplicates...'
                              : 'Loading exact duplicates...',
                          style: Theme.of(context)
                              .textTheme
                              .bodyMedium
                              ?.copyWith(color: scheme.onSurfaceVariant),
                        ),
                      ],
                    ),
                  )
                : s.duplicates.isEmpty
                ? Center(
                    child: Text(
                      s.dupesNearMode && !s.hasActiveEmbeddings
                          ? 'Generate embeddings in Settings for near-duplicate detection.'
                          : 'No duplicates detected.',
                      style: Theme.of(context).textTheme.bodyMedium?.copyWith(color: scheme.onSurfaceVariant),
                    ),
                  )
                : ListView.separated(
                    padding: EdgeInsets.only(bottom: bottomClearance),
                    itemCount: s.duplicates.length,
                    separatorBuilder: (_, _) => const SizedBox(height: 6),
                    itemBuilder: (context, i) {
                      final d = s.duplicates[i];
                      if (d.asset.thumbPath.isEmpty) {
                        s.requestThumbsFor([d.asset]);
                      }
                      final showHeader = i == 0 || s.duplicates[i - 1].groupIndex != d.groupIndex;
                      return Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          if (showHeader)
                            Padding(
                              padding: EdgeInsets.fromLTRB(4, i == 0 ? 0 : 12, 4, 6),
                              child: Text(
                                d.groupLabel,
                                style: Theme.of(context).textTheme.labelLarge?.copyWith(
                                      color: scheme.primary,
                                      fontWeight: FontWeight.w600,
                                    ),
                              ),
                            ),
                          Card(
                            child: ListTile(
                              leading: ClipRRect(
                                borderRadius: BorderRadius.circular(8),
                                child: SizedBox(
                                  width: 48,
                                  height: 48,
                                  child: d.asset.thumbPath.isNotEmpty
                                      ? Image.file(File(d.asset.thumbPath), fit: BoxFit.cover, cacheWidth: 128)
                                      : Container(
                                          color: scheme.surfaceContainerHigh,
                                          child: Icon(
                                            Icons.image_outlined,
                                            size: 20,
                                            color: scheme.onSurfaceVariant,
                                          ),
                                        ),
                                ),
                              ),
                              title: Text(
                                d.asset.filename,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                              ),
                              subtitle: Text(d.detail, maxLines: 1, overflow: TextOverflow.ellipsis),
                              trailing: Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Container(
                                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                                    decoration: BoxDecoration(
                                      color: d.isKeeper ? scheme.primaryContainer : scheme.errorContainer,
                                      borderRadius: BorderRadius.circular(999),
                                    ),
                                    child: Text(
                                      d.isKeeper ? 'KEEP' : 'DUP',
                                      style: TextStyle(
                                        fontSize: 10,
                                        fontWeight: FontWeight.w600,
                                        color: d.isKeeper ? scheme.onPrimaryContainer : scheme.onErrorContainer,
                                      ),
                                    ),
                                  ),
                                  const SizedBox(width: 4),
                                  IconButton(
                                    tooltip: 'Move to Trash',
                                    icon: Icon(Icons.delete_outline_rounded, color: scheme.error),
                                    onPressed: () async {
                                      final ok = await showDialog<bool>(
                                        context: context,
                                        builder: (ctx) => AlertDialog(
                                          title: Text(
                                            d.isKeeper
                                                ? 'Trash the recommended keeper?'
                                                : 'Move duplicate to Trash?',
                                          ),
                                          content: Text(
                                            d.isKeeper
                                                ? '"${d.asset.filename}" is currently marked KEEP in this duplicate group. Move it to Trash anyway?'
                                                : 'Move "${d.asset.filename}" to Trash?',
                                          ),
                                          actions: [
                                            TextButton(
                                              onPressed: () => Navigator.pop(ctx, false),
                                              child: const Text('Cancel'),
                                            ),
                                            FilledButton(
                                              onPressed: () => Navigator.pop(ctx, true),
                                              child: const Text('Trash'),
                                            ),
                                          ],
                                        ),
                                      );
                                      if (ok == true) s.trashAsset(d.asset);
                                    },
                                  ),
                                ],
                              ),
                              onTap: () => s.openViewer(allAssets, i),
                            ),
                          ),
                        ],
                      );
                    },
                  ),
          ),
        ],
      ),
    );
  }
}
