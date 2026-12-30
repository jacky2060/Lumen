import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/rust/api.dart' as rust;
import '../state/lumen_state.dart';
import '../widgets/asset_grid.dart';
import '../widgets/selection_action_bar.dart';

class CategoriesView extends StatefulWidget {
  const CategoriesView({
    super.key,
    required this.isCompact,
    required this.bottomClearance,
  });

  final bool isCompact;
  final double bottomClearance;

  @override
  State<CategoriesView> createState() => _CategoriesViewState();
}

class _CategoriesViewState extends State<CategoriesView> {
  final _nameCtrl = TextEditingController();
  final _termsCtrl = TextEditingController();
  String? _editId;
  bool _editIsCustom = true;
  double _sensitivity = 0.5;

  @override
  void dispose() {
    _nameCtrl.dispose();
    _termsCtrl.dispose();
    super.dispose();
  }

  void _loadForEdit(rust.FrbCategory c) {
    setState(() {
      _editId = c.id;
      _nameCtrl.text = c.name;
      _termsCtrl.text = c.promptTerms;
      _sensitivity = c.sensitivity.clamp(0.0, 1.0);
      _editIsCustom = c.isCustom;
    });
  }

  void _clearEdit() {
    setState(() {
      _editId = null;
      _nameCtrl.clear();
      _termsCtrl.clear();
      _sensitivity = 0.5;
      _editIsCustom = true;
    });
  }

  Widget _buildMissingModelWarning(BuildContext context, LumenState s) {
    final scheme = Theme.of(context).colorScheme;
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Card(
        color: scheme.secondaryContainer,
        margin: EdgeInsets.zero,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
          child: Row(
            children: [
              Icon(Icons.warning_amber_rounded, size: 20, color: scheme.onSecondaryContainer),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  'No Smart Search model downloaded. Download an embedding model in Settings to populate Categories.',
                  style: Theme.of(context)
                      .textTheme
                      .bodySmall
                      ?.copyWith(color: scheme.onSecondaryContainer),
                ),
              ),
              const SizedBox(width: 8),
              FilledButton.tonal(
                onPressed: () => s.navigate(LumenTab.settings),
                child: const Text('Open Settings'),
              ),
            ],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final pad = widget.isCompact ? 8.0 : 16.0;

    if (s.categoriesMode == CategoriesMode.collectionDetail) {
      return SelectionShortcuts(
        enabled: !s.viewerOpen,
        selectionMode: s.isSelectionMode,
        hasItems: s.collectionAssets.isNotEmpty,
        onClear: s.clearSelection,
        onSelectAll: () => s.selectAllAssets(s.collectionAssets),
        onDelete: () async {
          if (await confirmTrashSelected(context, s.selectedAssetIds.length)) {
            await s.trashSelected(s.collectionAssets);
          }
        },
        child: Padding(
        padding: EdgeInsets.fromLTRB(pad, 10, pad, 0),
        child: Column(
          children: [
            if (s.isSelectionMode)
              SelectionActionBar(
                selectedCount: s.selectedAssetIds.length,
                totalCount: s.collectionAssets.length,
                onClear: s.clearSelection,
                onSelectAll: () => s.selectAllAssets(s.collectionAssets),
                onShare: () => s.shareSelected(s.collectionAssets),
                onDelete: () async {
                  if (await confirmTrashSelected(context, s.selectedAssetIds.length)) {
                    await s.trashSelected(s.collectionAssets);
                  }
                },
              )
            else
              Row(
                children: [
                  IconButton(
                    tooltip: 'Back',
                    icon: const Icon(Icons.arrow_back_rounded),
                    onPressed: () => s.setCategoriesMode(
                      s.collectionIsAlbum
                          ? CategoriesMode.albumsGrid
                          : CategoriesMode.categoriesGrid,
                    ),
                  ),
                  Expanded(
                    child: Text(
                      s.activeCollectionName,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: Theme.of(context).textTheme.titleLarge?.copyWith(fontWeight: FontWeight.w600),
                    ),
                  ),
                  Text(
                    '${s.collectionAssets.length} items',
                    style: Theme.of(context).textTheme.labelMedium?.copyWith(color: scheme.onSurfaceVariant),
                  ),
                ],
              ),
            const SizedBox(height: 8),
            Expanded(
              child: s.collectionAssets.isEmpty
                  ? Center(
                      child: Text(
                        s.collectionIsAlbum
                            ? 'This album is empty.'
                            : 'No items in this category yet.',
                        style: Theme.of(context)
                            .textTheme
                            .bodyMedium
                            ?.copyWith(color: scheme.onSurfaceVariant),
                      ),
                    )
                  : AssetGrid(
                      assets: s.collectionAssets,
                      groupMode: 2,
                      density: 1,
                      isCompact: widget.isCompact,
                      storageKey: 'collection_${s.activeCollectionId}',
                      bottomPadding: widget.bottomClearance,
                      selectedIds: s.selectedAssetIds,
                      selectionMode: s.isSelectionMode,
                      onToggleSelect: (a, _) => s.toggleAssetSelection(a.id),
                      onRangeSelect: (_, idx) => s.selectAssetRange(s.collectionAssets, idx),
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

    if (s.categoriesMode == CategoriesMode.settings) {
      return Padding(
        padding: EdgeInsets.fromLTRB(pad, 10, pad, 0),
        child: ListView(
          key: const PageStorageKey('category_settings'),
          padding: EdgeInsets.only(bottom: widget.bottomClearance),
          children: [
            Row(
              children: [
                IconButton(
                  tooltip: 'Back to Categories',
                  icon: const Icon(Icons.arrow_back_rounded),
                  onPressed: () => s.setCategoriesMode(CategoriesMode.categoriesGrid),
                ),
                Text(
                  'Category Settings',
                  style: Theme.of(context).textTheme.titleLarge?.copyWith(fontWeight: FontWeight.w600),
                ),
                const Spacer(),
                FilledButton.tonal(
                  onPressed: s.scanActive ? null : s.rescoreCategories,
                  child: const Text('Rescore All'),
                ),
              ],
            ),
            const SizedBox(height: 10),
            if (!s.activeEngineInstalled) _buildMissingModelWarning(context, s),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(14),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Text(
                      _editId == null ? 'New custom category' : 'Edit category',
                      style: Theme.of(context).textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600),
                    ),
                    const SizedBox(height: 8),
                    TextField(controller: _nameCtrl, decoration: const InputDecoration(labelText: 'Name')),
                    const SizedBox(height: 8),
                    TextField(
                      controller: _termsCtrl,
                      decoration: const InputDecoration(labelText: 'Prompt terms (comma separated)'),
                    ),
                    const SizedBox(height: 8),
                    Row(
                      children: [
                        Text('Sensitivity: ${_sensitivity.toStringAsFixed(2)}'),
                        Expanded(
                          child: Slider(
                            value: _sensitivity,
                            onChanged: (v) => setState(() => _sensitivity = v),
                          ),
                        ),
                      ],
                    ),
                    Row(
                      mainAxisAlignment: MainAxisAlignment.end,
                      children: [
                        if (_editId != null)
                          TextButton(onPressed: _clearEdit, child: const Text('Cancel')),
                        FilledButton(
                          onPressed: () async {
                            final ok = await s.saveCustomCategory(
                              id: _editId,
                              name: _nameCtrl.text,
                              terms: _termsCtrl.text,
                              sensitivity: _sensitivity,
                              isCustom: _editIsCustom,
                            );
                            if (ok) _clearEdit();
                          },
                          child: const Text('Save'),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 12),
            for (final c in s.categories) ...[
              Card(
                child: ListTile(
                  title: Text(c.name),
                  subtitle: Text('${c.promptTerms} • ${c.assetCount} items'),
                  trailing: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      IconButton(
                        tooltip: 'Edit',
                        icon: const Icon(Icons.edit_outlined),
                        onPressed: () => _loadForEdit(c),
                      ),
                      if (c.isCustom)
                        IconButton(
                          tooltip: 'Delete',
                          icon: Icon(Icons.delete_outline_rounded, color: scheme.error),
                          onPressed: () async {
                            final ok = await showDialog<bool>(
                              context: context,
                              builder: (ctx) => AlertDialog(
                                title: const Text('Delete category?'),
                                content: Text("Delete '${c.name}'?"),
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
                              if (_editId == c.id) _clearEdit();
                              await rust.deleteCategory(name: c.name);
                            }
                          },
                        ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 6),
            ],
          ],
        ),
      );
    }

    final isAlbums = s.categoriesMode == CategoriesMode.albumsGrid;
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
                isAlbums ? 'Albums' : 'Categories',
                style: Theme.of(context).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
              ),
              const Spacer(),
              if (!isAlbums)
                IconButton.filledTonal(
                  tooltip: 'Category settings',
                  icon: const Icon(Icons.tune_rounded),
                  onPressed: () => s.setCategoriesMode(CategoriesMode.settings),
                ),
            ],
          ),
          const SizedBox(height: 10),
          if (!isAlbums && !s.activeEngineInstalled)
            _buildMissingModelWarning(context, s),
          Expanded(
            child: LayoutBuilder(
              builder: (context, box) {
                final cols = (box.maxWidth / 150).floor().clamp(2, 6);
                final count = isAlbums ? s.albums.length : s.categories.length;
                return GridView.builder(
                  key: PageStorageKey(isAlbums ? 'albums_grid' : 'categories_grid'),
                  padding: EdgeInsets.only(bottom: widget.bottomClearance),
                  gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                    crossAxisCount: cols,
                    mainAxisSpacing: 12,
                    crossAxisSpacing: 12,
                    childAspectRatio: 0.92,
                  ),
                  itemCount: count,
                  itemBuilder: (context, i) {
                    final title = isAlbums ? s.albums[i].name : s.categories[i].name;
                    final sub = isAlbums
                        ? '${s.albums[i].assetCount} items'
                        : '${s.categories[i].assetCount} items';
                    final cover = isAlbums ? s.albums[i].coverPath : s.categories[i].coverPath;
                    return InkWell(
                      borderRadius: BorderRadius.circular(14),
                      onTap: () => isAlbums
                          ? s.openAlbum(s.albums[i])
                          : s.openCategory(s.categories[i]),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Expanded(
                            child: ClipRRect(
                              borderRadius: BorderRadius.circular(14),
                              child: Container(
                                width: double.infinity,
                                color: scheme.surfaceContainerHigh,
                                child: cover.isNotEmpty
                                    ? Image.file(File(cover), fit: BoxFit.cover, cacheWidth: 256)
                                    : Icon(Icons.photo_library_outlined, color: scheme.onSurfaceVariant),
                              ),
                            ),
                          ),
                          const SizedBox(height: 6),
                          Text(title, maxLines: 1, overflow: TextOverflow.ellipsis, style: const TextStyle(fontWeight: FontWeight.w600)),
                          Text(sub, style: Theme.of(context).textTheme.labelSmall?.copyWith(color: scheme.onSurfaceVariant)),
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
