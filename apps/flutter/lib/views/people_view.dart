import 'dart:async';
import 'dart:io';

import 'package:flutter/services.dart';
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
    final res = await showDialog<String>(
      context: context,
      builder: (_) => _RenamePersonDialog(
        initialName: p.name == 'Unnamed' ? '' : p.name,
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

  Future<void> _showMergeDialog(
    BuildContext context,
    LumenState s,
    List<rust.FrbPerson> candidates,
  ) async {
    if (candidates.length < 2) return;
    // Default survivor: first named person, else highest face count.
    final sorted = List<rust.FrbPerson>.of(candidates)
      ..sort((a, b) {
        final aNamed = a.name != 'Unnamed';
        final bNamed = b.name != 'Unnamed';
        if (aNamed != bNamed) return aNamed ? -1 : 1;
        return b.faceCount.compareTo(a.faceCount);
      });

    final result = await showDialog<({String dstId, String? newName})>(
      context: context,
      builder: (_) => MergePersonDialog(candidates: sorted),
    );

    if (result != null) {
      final srcIds = sorted
          .map((p) => p.id)
          .where((id) => id != result.dstId)
          .toList();
      await s.mergePeople(
        dstId: result.dstId,
        srcIds: srcIds,
        newName: result.newName,
      );
    }
  }

  Future<void> _showMergeIntoPicker(
    BuildContext context,
    LumenState s,
    rust.FrbPerson current,
  ) async {
    final others = s.people.where((p) => p.id != current.id).toList();
    if (others.isEmpty) {
      s.showToast('No other face groups to merge with');
      return;
    }
    final picked = await showDialog<rust.FrbPerson>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text('Merge "${current.name}" with…'),
        content: SizedBox(
          width: 340,
          height: 320,
          child: ListView.builder(
            itemCount: others.length,
            itemBuilder: (ctx, i) {
              final p = others[i];
              return ListTile(
                leading: CircleAvatar(
                  backgroundImage: p.coverPath.isNotEmpty ? FileImage(File(p.coverPath)) : null,
                  child: p.coverPath.isEmpty ? const Icon(Icons.person_rounded) : null,
                ),
                title: Text(p.name, maxLines: 1, overflow: TextOverflow.ellipsis),
                subtitle: Text(p.subtitle),
                onTap: () => Navigator.pop(ctx, p),
              );
            },
          ),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel')),
        ],
      ),
    );
    if (picked != null && context.mounted) {
      await _showMergeDialog(context, s, [current, picked]);
    }
  }

  void _openMergeReviewSheet(BuildContext context) {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (ctx) => const _MergeReviewSheet(),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final pad = isCompact ? 8.0 : 16.0;

    if (s.peopleMode == PeopleMode.detail && s.activePerson != null) {
      final p = s.activePerson!;
      return SelectionShortcuts(
        enabled: !s.viewerOpen,
        selectionMode: s.isSelectionMode,
        hasItems: s.personAssets.isNotEmpty,
        onClear: s.clearSelection,
        onSelectAll: () => s.selectAllAssets(s.personAssets),
        onDelete: () async {
          if (await confirmTrashSelected(context, s.selectedAssetIds.length)) {
            await s.trashSelected(s.personAssets);
          }
        },
        child: Padding(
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
                      style: Theme.of(context)
                          .textTheme
                          .titleLarge
                          ?.copyWith(fontWeight: FontWeight.w600),
                    ),
                  ),
                  IconButton(
                    tooltip: 'Merge with another group',
                    icon: const Icon(Icons.merge_rounded),
                    onPressed: () => _showMergeIntoPicker(context, s, p),
                  ),
                  IconButton(
                    tooltip: 'Rename',
                    icon: const Icon(Icons.edit_outlined),
                    onPressed: () => _renameDialog(context, s, p),
                  ),
                  IconButton(
                    tooltip: p.isHidden ? 'Unhide' : 'Hide',
                    icon: Icon(
                      p.isHidden ? Icons.visibility_outlined : Icons.visibility_off_outlined,
                    ),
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
              child: s.personAssets.isEmpty
                  ? Center(
                      child: Text(
                        'No photos for this person yet.',
                        style: Theme.of(context)
                            .textTheme
                            .bodyMedium
                            ?.copyWith(color: scheme.onSurfaceVariant),
                      ),
                    )
                  : AssetGrid(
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
      ),
      );
    }

    final selectedPeople =
        s.people.where((p) => s.selectedPersonIds.contains(p.id)).toList();

    return SelectionShortcuts(
      enabled: !s.viewerOpen,
      selectionMode: s.isPersonSelectionMode,
      hasItems: false,
      onClear: s.clearPersonSelection,
      onSelectAll: () {},
      onDelete: () {},
      child: Padding(
      padding: EdgeInsets.fromLTRB(pad, 10, pad, 0),
      child: Column(
        children: [
          if (s.isPersonSelectionMode)
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 2),
              decoration: BoxDecoration(
                color: scheme.secondaryContainer.withValues(alpha: 0.72),
                borderRadius: BorderRadius.circular(999),
              ),
              child: Row(
                children: [
                  IconButton(
                    tooltip: 'Clear selection',
                    icon: const Icon(Icons.close_rounded),
                    onPressed: s.clearPersonSelection,
                  ),
                  Expanded(
                    child: Text(
                      '${s.selectedPersonIds.length} selected',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: Theme.of(context).textTheme.titleMedium?.copyWith(
                            fontWeight: FontWeight.w600,
                            color: scheme.onSecondaryContainer,
                          ),
                    ),
                  ),
                  Padding(
                    padding: const EdgeInsets.only(right: 6),
                    child: FilledButton.icon(
                      icon: const Icon(Icons.merge_rounded, size: 18),
                      label: const Text('Merge'),
                      onPressed: selectedPeople.length >= 2
                          ? () => _showMergeDialog(context, s, selectedPeople)
                          : null,
                    ),
                  ),
                ],
              ),
            )
          else
            Row(
              children: [
                IconButton(
                  tooltip: 'Back to Library',
                  icon: const Icon(Icons.arrow_back_rounded),
                  onPressed: () => s.navigate(LumenTab.library),
                ),
                Text(
                  'People',
                  style: Theme.of(context)
                      .textTheme
                      .headlineSmall
                      ?.copyWith(fontWeight: FontWeight.w700),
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
          if (!s.isPersonSelectionMode && s.mergeSuggestions.isNotEmpty) ...[
            const SizedBox(height: 10),
            Material(
              color: scheme.tertiaryContainer,
              borderRadius: BorderRadius.circular(18),
              child: InkWell(
                borderRadius: BorderRadius.circular(18),
                onTap: () => _openMergeReviewSheet(context),
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
                  child: Row(
                    children: [
                      Icon(Icons.group_work_outlined, color: scheme.onTertiaryContainer),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          'Possible duplicates',
                          style: Theme.of(context).textTheme.labelLarge?.copyWith(
                                color: scheme.onTertiaryContainer,
                                fontWeight: FontWeight.w600,
                              ),
                        ),
                      ),
                      Text(
                        '${s.mergeSuggestions.length}',
                        style: Theme.of(context).textTheme.labelLarge?.copyWith(
                              color: scheme.onTertiaryContainer,
                              fontWeight: FontWeight.w700,
                            ),
                      ),
                      const SizedBox(width: 4),
                      Icon(Icons.chevron_right_rounded, color: scheme.onTertiaryContainer),
                    ],
                  ),
                ),
              ),
            ),
          ],
          const SizedBox(height: 10),
          Expanded(
            child: s.people.isEmpty
                ? Center(
                    child: Text(
                      s.faceModelInstalled
                          ? 'No faces clustered yet. Tap Scan faces above.'
                          : 'Download a Face Grouping model in Settings.',
                      style: Theme.of(context)
                          .textTheme
                          .bodyMedium
                          ?.copyWith(color: scheme.onSurfaceVariant),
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
                          return _PersonAvatarCard(
                            key: ValueKey(p.id),
                            person: p,
                            selected: s.selectedPersonIds.contains(p.id),
                            selectionMode: s.isPersonSelectionMode,
                            onTap: () {
                              final kb = HardwareKeyboard.instance;
                              if (kb.isControlPressed ||
                                  kb.isMetaPressed ||
                                  s.isPersonSelectionMode) {
                                s.togglePersonSelection(p.id);
                              } else {
                                s.openPerson(p);
                              }
                            },
                            onLongPress: () {
                              unawaited(HapticFeedback.mediumImpact());
                              s.togglePersonSelection(p.id);
                            },
                            onToggleSelect: () => s.togglePersonSelection(p.id),
                          );
                        },
                      );
                    },
                  ),
          ),
        ],
      ),
      ),
    );
  }
}

class _RenamePersonDialog extends StatefulWidget {
  const _RenamePersonDialog({required this.initialName});
  final String initialName;

  @override
  State<_RenamePersonDialog> createState() => _RenamePersonDialogState();
}

class _RenamePersonDialogState extends State<_RenamePersonDialog> {
  late final TextEditingController _ctrl;

  @override
  void initState() {
    super.initState();
    _ctrl = TextEditingController(text: widget.initialName);
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Rename person'),
      content: TextField(
        controller: _ctrl,
        autofocus: true,
        decoration: const InputDecoration(hintText: 'Enter name'),
        onSubmitted: (v) => Navigator.pop(context, v),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
        FilledButton(onPressed: () => Navigator.pop(context, _ctrl.text), child: const Text('Save')),
      ],
    );
  }
}

@visibleForTesting
class MergePersonDialog extends StatefulWidget {
  const MergePersonDialog({super.key, required this.candidates});
  final List<rust.FrbPerson> candidates;

  @override
  State<MergePersonDialog> createState() => _MergePersonDialogState();
}

class _MergePersonDialogState extends State<MergePersonDialog> {
  late String _dstId;
  late final TextEditingController _nameCtrl;
  bool _nameEdited = false;

  @override
  void initState() {
    super.initState();
    final first = widget.candidates.first;
    _dstId = first.id;
    _nameCtrl = TextEditingController(text: first.name == 'Unnamed' ? '' : first.name);
  }

  @override
  void dispose() {
    _nameCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final sorted = widget.candidates;
    return AlertDialog(
      title: Text('Merge ${sorted.length} face groups'),
      content: SizedBox(
        width: 360,
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                'Choose which cover & identity to keep. All faces will be pinned together across rescans.',
                style: Theme.of(context)
                    .textTheme
                    .bodySmall
                    ?.copyWith(color: scheme.onSurfaceVariant),
              ),
              const SizedBox(height: 10),
              for (final p in sorted)
                InkWell(
                  borderRadius: BorderRadius.circular(12),
                  onTap: () {
                    setState(() {
                      _dstId = p.id;
                      if (!_nameEdited) {
                        _nameCtrl.text = p.name == 'Unnamed' ? '' : p.name;
                      }
                    });
                  },
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 6),
                    child: Row(
                      children: [
                        Icon(
                          _dstId == p.id
                              ? Icons.radio_button_checked_rounded
                              : Icons.radio_button_off_rounded,
                          color: _dstId == p.id ? scheme.primary : scheme.onSurfaceVariant,
                          size: 20,
                        ),
                        const SizedBox(width: 10),
                        CircleAvatar(
                          radius: 18,
                          backgroundColor: scheme.surfaceContainerHigh,
                          backgroundImage:
                              p.coverPath.isNotEmpty ? FileImage(File(p.coverPath)) : null,
                          child: p.coverPath.isEmpty
                              ? Icon(
                                  Icons.person_rounded,
                                  size: 18,
                                  color: scheme.onSurfaceVariant,
                                )
                              : null,
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                children: [
                                  Flexible(
                                    child: Text(p.name, maxLines: 1, overflow: TextOverflow.ellipsis),
                                  ),
                                  if (p.isHidden) ...[
                                    const SizedBox(width: 6),
                                    Container(
                                      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 1),
                                      decoration: BoxDecoration(
                                        color: scheme.secondaryContainer,
                                        borderRadius: BorderRadius.circular(999),
                                      ),
                                      child: Text(
                                        'HIDDEN',
                                        style: Theme.of(context).textTheme.labelSmall,
                                      ),
                                    ),
                                  ],
                                ],
                              ),
                              Text(
                                p.subtitle,
                                style: Theme.of(context)
                                    .textTheme
                                    .labelSmall
                                    ?.copyWith(color: scheme.onSurfaceVariant),
                              ),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              const SizedBox(height: 12),
              TextField(
                controller: _nameCtrl,
                onChanged: (_) => _nameEdited = true,
                decoration: const InputDecoration(
                  labelText: 'Merged name (optional)',
                  hintText: 'Keep existing name if left blank',
                ),
              ),
            ],
          ),
        ),
      ),
      actions: [
        TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')),
        FilledButton(
          onPressed: () {
            final trimmed = _nameCtrl.text.trim();
            final String? newName =
                (_nameEdited && trimmed.isNotEmpty) ? trimmed : null;
            Navigator.pop(context, (dstId: _dstId, newName: newName));
          },
          child: const Text('Merge'),
        ),
      ],
    );
  }
}

class _PersonAvatarCard extends StatefulWidget {
  const _PersonAvatarCard({
    super.key,
    required this.person,
    required this.selected,
    required this.selectionMode,
    required this.onTap,
    required this.onLongPress,
    required this.onToggleSelect,
  });

  final rust.FrbPerson person;
  final bool selected;
  final bool selectionMode;
  final VoidCallback onTap;
  final VoidCallback onLongPress;
  final VoidCallback onToggleSelect;

  @override
  State<_PersonAvatarCard> createState() => _PersonAvatarCardState();
}

class _PersonAvatarCardState extends State<_PersonAvatarCard> {
  bool _hovered = false;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final p = widget.person;
    final showCheckbox = widget.selected || widget.selectionMode || _hovered;

    return MouseRegion(
      onEnter: (_) => setState(() => _hovered = true),
      onExit: (_) => setState(() => _hovered = false),
      child: InkWell(
        borderRadius: BorderRadius.circular(16),
        onTap: widget.onTap,
        onLongPress: widget.onLongPress,
        child: Column(
          children: [
            Expanded(
              child: Stack(
                alignment: Alignment.center,
                children: [
                  AnimatedScale(
                    duration: const Duration(milliseconds: 120),
                    scale: widget.selected ? 0.90 : 1.0,
                    child: AspectRatio(
                      aspectRatio: 1,
                      child: Container(
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          border: widget.selected
                              ? Border.all(color: scheme.primary, width: 3)
                              : null,
                        ),
                        child: CircleAvatar(
                          backgroundColor: scheme.surfaceContainerHigh,
                          backgroundImage:
                              p.coverPath.isNotEmpty ? FileImage(File(p.coverPath)) : null,
                          child: p.coverPath.isEmpty
                              ? Icon(
                                  Icons.person_rounded,
                                  size: 32,
                                  color: scheme.onSurfaceVariant,
                                )
                              : null,
                        ),
                      ),
                    ),
                  ),
                  if (showCheckbox)
                    Positioned(
                      right: 4,
                      top: 4,
                      child: GestureDetector(
                        behavior: HitTestBehavior.opaque,
                        onTap: widget.onToggleSelect,
                        child: Container(
                          width: 24,
                          height: 24,
                          decoration: BoxDecoration(
                            color: widget.selected
                                ? scheme.primary
                                : Colors.black.withValues(alpha: 0.45),
                            shape: BoxShape.circle,
                            border: Border.all(
                              color: widget.selected ? scheme.primary : Colors.white,
                              width: 1.8,
                            ),
                          ),
                          child: widget.selected
                              ? Icon(Icons.check_rounded, size: 15, color: scheme.onPrimary)
                              : null,
                        ),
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
              style: Theme.of(context)
                  .textTheme
                  .labelSmall
                  ?.copyWith(color: scheme.onSurfaceVariant),
            ),
          ],
        ),
      ),
    );
  }
}

class _MergeReviewSheet extends StatefulWidget {
  const _MergeReviewSheet();

  @override
  State<_MergeReviewSheet> createState() => _MergeReviewSheetState();
}

class _MergeReviewSheetState extends State<_MergeReviewSheet> {
  bool _popping = false;
  bool _busy = false;

  Future<void> _runAction(Future<void> Function() action) async {
    if (_busy) return;
    setState(() => _busy = true);
    try {
      await action();
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final suggestions = s.mergeSuggestions;
    if (suggestions.isEmpty) {
      if (!_popping) {
        _popping = true;
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (mounted &&
              ModalRoute.of(context)?.isCurrent == true &&
              Navigator.of(context).canPop()) {
            Navigator.of(context).pop();
          }
        });
      }
      return const SizedBox(height: 80);
    }

    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(20, 0, 20, 20),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              'Possible duplicates',
              style: Theme.of(context).textTheme.titleLarge?.copyWith(fontWeight: FontWeight.w700),
            ),
            const SizedBox(height: 4),
            Text(
              'Are these the same person?',
              style: Theme.of(context)
                  .textTheme
                  .bodySmall
                  ?.copyWith(color: Theme.of(context).colorScheme.onSurfaceVariant),
            ),
            const SizedBox(height: 12),
            ConstrainedBox(
              constraints: const BoxConstraints(maxHeight: 440),
              child: ListView.separated(
                shrinkWrap: true,
                itemCount: suggestions.length,
                separatorBuilder: (_, _) => const Divider(height: 20),
                itemBuilder: (ctx, i) {
                  final sug = suggestions[i];
                  final aNamed = sug.first.name != 'Unnamed';
                  final bNamed = sug.second.name != 'Unnamed';
                  final dst = aNamed != bNamed
                      ? (aNamed ? sug.first : sug.second)
                      : (sug.first.faceCount >= sug.second.faceCount
                          ? sug.first
                          : sug.second);
                  final src = dst.id == sug.first.id ? sug.second : sug.first;
                  return Column(
                    children: [
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                        children: [
                          _ReviewAvatar(person: sug.first),
                          _ReviewAvatar(person: sug.second),
                        ],
                      ),
                      const SizedBox(height: 12),
                      Row(
                        children: [
                          Expanded(
                            child: OutlinedButton(
                              onPressed: _busy
                                  ? null
                                  : () => _runAction(
                                        () => s.rejectPersonPair(sug.first.id, sug.second.id),
                                      ),
                              child: const Text('Different people'),
                            ),
                          ),
                          const SizedBox(width: 12),
                          Expanded(
                            child: FilledButton.tonal(
                              onPressed: _busy
                                  ? null
                                  : () => _runAction(
                                        () => s.mergePeople(dstId: dst.id, srcIds: [src.id]),
                                      ),
                              child: const Text('Same person'),
                            ),
                          ),
                        ],
                      ),
                    ],
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ReviewAvatar extends StatelessWidget {
  const _ReviewAvatar({required this.person});
  final rust.FrbPerson person;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return SizedBox(
      width: 112,
      child: Column(
        children: [
          CircleAvatar(
            radius: 36,
            backgroundColor: scheme.surfaceContainerHigh,
            backgroundImage:
                person.coverPath.isNotEmpty ? FileImage(File(person.coverPath)) : null,
            child: person.coverPath.isEmpty
                ? Icon(Icons.person_rounded, size: 32, color: scheme.onSurfaceVariant)
                : null,
          ),
          const SizedBox(height: 6),
          Text(
            person.name,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            textAlign: TextAlign.center,
            style: Theme.of(context).textTheme.bodyMedium?.copyWith(fontWeight: FontWeight.w600),
          ),
          Text(
            person.subtitle,
            style: Theme.of(context)
                .textTheme
                .labelSmall
                ?.copyWith(color: scheme.onSurfaceVariant),
          ),
          if (person.isHidden) ...[
            const SizedBox(height: 4),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 1),
              decoration: BoxDecoration(
                color: scheme.secondaryContainer,
                borderRadius: BorderRadius.circular(999),
              ),
              child: Text('HIDDEN', style: Theme.of(context).textTheme.labelSmall),
            ),
          ],
        ],
      ),
    );
  }
}
