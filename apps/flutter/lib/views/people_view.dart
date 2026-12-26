import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/rust/api.dart' as rust;
import '../state/lumen_state.dart';
import '../widgets/asset_grid.dart';
import '../widgets/selection_action_bar.dart';

class PeopleView extends StatelessWidget {
  const PeopleView({
    super.key,
    required this.isCompact,
    required this.bottomClearance,
  });

  final bool isCompact;
  final double bottomClearance;

  Future<void> _renameDialog(BuildContext context, LumenState s, rust.FrbPerson p) async {
    final ctrl = TextEditingController(text: p.name == 'Unnamed' ? '' : p.name);
    final res = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Rename person'),
        content: TextField(
          controller: ctrl,
          autofocus: true,
          decoration: const InputDecoration(hintText: 'Enter name'),
          onSubmitted: (v) => Navigator.pop(ctx, v),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(ctx, ctrl.text), child: const Text('Save')),
        ],
      ),
    );
    if (res != null) {
      await s.renameActivePerson(p, res);
    }
  }

  Future<void> _deleteDialog(BuildContext context, LumenState s, rust.FrbPerson p) async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Delete person?'),
        content: const Text(
          "This removes the person cluster and records suppressions so these faces won't re-cluster automatically.",
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
          FilledButton(
            style: FilledButton.styleFrom(backgroundColor: Theme.of(ctx).colorScheme.error),
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('Delete'),
          ),
        ],
      ),
    );
    if (ok == true) {
      await s.deleteActivePerson(p);
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final pad = isCompact ? 8.0 : 16.0;

    if (s.peopleMode == PeopleMode.detail && s.activePerson != null) {
      final p = s.activePerson!;
      return Padding(
        padding: EdgeInsets.fromLTRB(pad, 10, pad, 0),
        child: Column(
          children: [
            if (s.isSelectionMode)
              SelectionActionBar(
                selectedCount: s.selectedAssetIds.length,
                totalCount: s.personAssets.length,
                onClear: s.clearSelection,
                onSelectAll: () => s.selectAllAssets(s.personAssets),
                onShare: () => s.shareSelected(s.personAssets),
                onDelete: () async {
                  if (await confirmTrashSelected(context, s.selectedAssetIds.length)) {
                    await s.trashSelected(s.personAssets);
                  }
                },
              )
            else
              Row(
                children: [
                  IconButton(
                    tooltip: 'Back to People',
                    icon: const Icon(Icons.arrow_back_rounded),
                    onPressed: () => s.setPeopleMode(PeopleMode.grid),
                  ),
                  Expanded(
                    child: Text(
                      p.name,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: Theme.of(context).textTheme.titleLarge?.copyWith(fontWeight: FontWeight.w600),
                    ),
                  ),
                  IconButton(
                    tooltip: 'Rename',
                    icon: const Icon(Icons.edit_outlined),
                    onPressed: () => _renameDialog(context, s, p),
                  ),
                  IconButton(
                    tooltip: p.isHidden ? 'Unhide' : 'Hide',
                    icon: Icon(p.isHidden ? Icons.visibility_outlined : Icons.visibility_off_outlined),
                    onPressed: () => s.toggleActivePersonHidden(p),
                  ),
                  IconButton(
                    tooltip: 'Delete',
                    icon: Icon(Icons.delete_outline_rounded, color: scheme.error),
                    onPressed: () => _deleteDialog(context, s, p),
                  ),
                ],
              ),
            const SizedBox(height: 8),
            Expanded(
              child: AssetGrid(
                assets: s.personAssets,
                groupMode: 2,
                density: 1,
                isCompact: isCompact,
                storageKey: 'person_detail_${p.id}',
                bottomPadding: bottomClearance,
                selectedIds: s.selectedAssetIds,
                selectionMode: s.isSelectionMode,
                onToggleSelect: (a, _) => s.toggleAssetSelection(a.id),
                onRangeSelect: (_, idx) => s.selectAssetRange(s.personAssets, idx),
                onLongPressSelect: (a, _) => s.toggleAssetSelection(a.id),
                onTapAsset: s.openViewer,
                onRequestThumbs: s.requestThumbsFor,
              ),
            ),
          ],
        ),
      );
    }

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
                'People',
                style: Theme.of(context).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
              ),
              const Spacer(),
              IconButton.filledTonal(
                tooltip: 'Scan faces',
                icon: const Icon(Icons.face_retouching_natural_rounded),
                onPressed: () => s.runPipeline(rust.FrbPipelineKind.face),
              ),
              const SizedBox(width: 4),
              IconButton.filledTonal(
                tooltip: 'Recluster',
                icon: const Icon(Icons.refresh_rounded),
                onPressed: s.reclusterPeople,
              ),
            ],
          ),
          const SizedBox(height: 10),
          Expanded(
            child: s.people.isEmpty
                ? Center(
                    child: Text(
                      s.faceModelInstalled
                          ? 'No faces clustered yet. Tap Scan faces above.'
                          : 'Download a Face Grouping model in Settings.',
                      style: Theme.of(context).textTheme.bodyMedium?.copyWith(color: scheme.onSurfaceVariant),
                    ),
                  )
                : LayoutBuilder(
                    builder: (context, box) {
                      final cols = (box.maxWidth / 120).floor().clamp(3, 8);
                      return GridView.builder(
                        key: const PageStorageKey('people_grid'),
                        padding: EdgeInsets.only(bottom: bottomClearance),
                        gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                          crossAxisCount: cols,
                          mainAxisSpacing: 14,
                          crossAxisSpacing: 10,
                          childAspectRatio: 0.82,
                        ),
                        itemCount: s.people.length,
                        itemBuilder: (context, i) {
                          final p = s.people[i];
                          return InkWell(
                            borderRadius: BorderRadius.circular(16),
                            onTap: () => s.openPerson(p),
                            child: Column(
                              children: [
                                Expanded(
                                  child: Stack(
                                    alignment: Alignment.center,
                                    children: [
                                      AspectRatio(
                                        aspectRatio: 1,
                                        child: CircleAvatar(
                                          backgroundColor: scheme.surfaceContainerHigh,
                                          backgroundImage:
                                              p.coverPath.isNotEmpty ? FileImage(File(p.coverPath)) : null,
                                          child: p.coverPath.isEmpty
                                              ? Icon(Icons.person_rounded, size: 32, color: scheme.onSurfaceVariant)
                                              : null,
                                        ),
                                      ),
                                      if (p.isHidden)
                                        Positioned(
                                          bottom: 2,
                                          child: Container(
                                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                            decoration: BoxDecoration(
                                              color: scheme.secondaryContainer,
                                              borderRadius: BorderRadius.circular(999),
                                            ),
                                            child: Text('HIDDEN', style: Theme.of(context).textTheme.labelSmall),
                                          ),
                                        ),
                                    ],
                                  ),
                                ),
                                const SizedBox(height: 6),
                                Text(p.name, maxLines: 1, overflow: TextOverflow.ellipsis),
                                Text(
                                  p.subtitle,
                                  style: Theme.of(context).textTheme.labelSmall?.copyWith(color: scheme.onSurfaceVariant),
                                ),
                              ],
                            ),
                          );
                        },
                      );
                    },
                  ),
          ),
        ],
      ),
    );
  }
}
