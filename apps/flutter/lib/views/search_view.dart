import 'dart:io';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../state/lumen_state.dart';
import '../widgets/asset_grid.dart';
import '../widgets/selection_action_bar.dart';

class SearchView extends StatefulWidget {
  const SearchView({
    super.key,
    required this.isCompact,
    required this.bottomClearance,
  });

  final bool isCompact;
  final double bottomClearance;

  @override
  State<SearchView> createState() => _SearchViewState();
}

class _SearchViewState extends State<SearchView> {
  late final TextEditingController _ctrl;
  final FocusNode _searchFocus = FocusNode();

  @override
  void initState() {
    super.initState();
    _ctrl = TextEditingController(text: context.read<LumenState>().searchQuery);
  }

  @override
  void dispose() {
    _searchFocus.dispose();
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final pad = widget.isCompact ? 8.0 : 16.0;

    final searchAssets = s.searchHits.map((h) => h.asset).toList();
    return SelectionShortcuts(
      enabled: !s.viewerOpen,
      selectionMode: s.isSelectionMode,
      hasItems: searchAssets.isNotEmpty,
      onClear: s.clearSelection,
      onSelectAll: () => s.selectAllAssets(searchAssets),
      onDelete: () async {
        if (await confirmTrashSelected(context, s.selectedAssetIds.length)) {
          await s.trashSelected(searchAssets);
        }
      },
      child: Padding(
      padding: EdgeInsets.fromLTRB(pad, widget.isCompact ? 8 : 14, pad, 0),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (s.isSelectionMode)
            SelectionActionBar(
              selectedCount: s.selectedAssetIds.length,
              totalCount: searchAssets.length,
              onClear: () {
                s.clearSelection();
                WidgetsBinding.instance.addPostFrameCallback((_) {
                  if (mounted) _searchFocus.requestFocus();
                });
              },
              onSelectAll: () => s.selectAllAssets(searchAssets),
              onShare: () => s.shareSelected(searchAssets),
              onDelete: () async {
                if (await confirmTrashSelected(context, s.selectedAssetIds.length)) {
                  await s.trashSelected(searchAssets);
                }
              },
            )
          else
            Row(
            children: [
              IconButton(
                tooltip: 'Back',
                icon: const Icon(Icons.arrow_back_rounded),
                onPressed: () => s.navigate(LumenTab.timeline),
              ),
              Expanded(
                child: TextField(
                  controller: _ctrl,
                  focusNode: _searchFocus,
                  textInputAction: TextInputAction.search,
                  decoration: InputDecoration(
                    hintText: 'Search photos, text, or concepts…',
                    prefixIcon: const Icon(Icons.search_rounded),
                    suffixIcon: _ctrl.text.isNotEmpty
                        ? IconButton(
                            tooltip: 'Clear',
                            icon: const Icon(Icons.close_rounded),
                            onPressed: () {
                              _ctrl.clear();
                              s.clearSearch();
                              setState(() {});
                            },
                          )
                        : null,
                    border: OutlineInputBorder(borderRadius: BorderRadius.circular(999)),
                    enabledBorder: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(999),
                      borderSide: BorderSide(color: scheme.outlineVariant),
                    ),
                    focusedBorder: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(999),
                      borderSide: BorderSide(color: scheme.primary, width: 1.5),
                    ),
                  ),
                  onChanged: (_) => setState(() {}),
                  onSubmitted: (q) => s.runSearch(q),
                ),
              ),
              const SizedBox(width: 6),
              IconButton.filledTonal(
                tooltip: s.searchGridMode ? 'List view' : 'Grid view',
                icon: Icon(s.searchGridMode ? Icons.view_list_rounded : Icons.grid_view_rounded),
                onPressed: s.toggleSearchGridMode,
              ),
            ],
          ),
          const SizedBox(height: 8),
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              children: [
                FilterChip(
                  label: const Text('Favorites'),
                  visualDensity: VisualDensity.compact,
                  selected: s.searchFavoritesOnly,
                  onSelected: (v) {
                    s.searchFavoritesOnly = v;
                    s.runSearch(_ctrl.text);
                  },
                ),
                const SizedBox(width: 6),
                FilterChip(
                  label: const Text('Has text'),
                  visualDensity: VisualDensity.compact,
                  selected: s.searchHasTextOnly,
                  onSelected: (v) {
                    s.searchHasTextOnly = v;
                    s.runSearch(_ctrl.text);
                  },
                ),
                const SizedBox(width: 6),
                FilterChip(
                  label: const Text('Videos'),
                  visualDensity: VisualDensity.compact,
                  selected: s.searchVideosOnly,
                  onSelected: (v) {
                    s.searchVideosOnly = v;
                    s.runSearch(_ctrl.text);
                  },
                ),
                if (s.d1ModelInstalled) ...[
                  const SizedBox(width: 6),
                  FilterChip(
                    label: const Text('Verify (d1)'),
                    visualDensity: VisualDensity.compact,
                    selected: s.d1VerifyEnabled,
                    onSelected: (v) async {
                      await s.setD1Config(
                        enabled: v,
                        threshold: s.d1Threshold,
                        maxCandidates: s.d1MaxCandidates,
                      );
                      if (_ctrl.text.trim().isNotEmpty) {
                        await s.runSearch(_ctrl.text);
                      }
                    },
                  ),
                ],
              ],
            ),
          ),
          if (s.searchVerifying) ...[
            const SizedBox(height: 8),
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
              decoration: BoxDecoration(
                color: scheme.surfaceContainerHigh,
                borderRadius: BorderRadius.circular(12),
              ),
              child: Row(
                children: [
                  const SizedBox(
                    width: 14,
                    height: 14,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      'Verifying ${s.searchVerifyDone}/${s.searchVerifyTotal} • ${s.searchVerifyMatched} matched',
                      style: Theme.of(context).textTheme.bodySmall,
                    ),
                  ),
                  TextButton(
                    onPressed: s.cancelSearchVerify,
                    child: const Text('Stop'),
                  ),
                ],
              ),
            ),
          ],
          if (!s.activeEngineInstalled || !s.hasActiveEmbeddings) ...[
            const SizedBox(height: 8),
            Card(
              color: scheme.secondaryContainer.withValues(alpha: 0.45),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                child: Row(
                  children: [
                    Icon(Icons.auto_awesome_outlined, size: 18, color: scheme.onSecondaryContainer),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        !s.activeEngineInstalled
                            ? 'Download a Smart Search model in Settings for semantic search.'
                            : 'Embeddings not generated yet (${s.coverageText}).',
                        style: Theme.of(context).textTheme.bodySmall,
                      ),
                    ),
                    TextButton(
                      onPressed: () => s.navigate(LumenTab.settings),
                      child: const Text('Setup'),
                    ),
                  ],
                ),
              ),
            ),
          ],
          const SizedBox(height: 8),
          Expanded(
            child: s.searchLoading
                ? const Center(child: CircularProgressIndicator())
                : !s.searchHasRun
                    ? Center(
                        child: Text(
                          'Enter a query or pick a filter chip above.',
                          style: Theme.of(context).textTheme.bodyMedium?.copyWith(color: scheme.onSurfaceVariant),
                        ),
                      )
                    : s.searchHits.isEmpty
                        ? Center(
                            child: Column(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text(
                                  s.searchVerifying
                                      ? 'Checking candidates with d1…'
                                      : (s.searchHasMore && s.searchNextIsLowRelevance
                                          ? 'No strong matches found.'
                                          : 'No matching items found.'),
                                  style: Theme.of(context)
                                      .textTheme
                                      .bodyMedium
                                      ?.copyWith(color: scheme.onSurfaceVariant),
                                ),
                                if (s.searchHasMore && !s.searchVerifying) ...[
                                  const SizedBox(height: 12),
                                  _buildLoadMoreButton(s),
                                ],
                              ],
                            ),
                          )
                        : s.searchGridMode
                            ? LayoutBuilder(
                                builder: (context, box) {
                                  final cols = computeGridCrossAxisCount(
                                    box.maxWidth,
                                    density: 1,
                                    isCompact: widget.isCompact,
                                  );
                                  final showFooter = s.searchHasMore && !s.searchVerifying;
                                  return CustomScrollView(
                                    slivers: [
                                      SliverGrid(
                                        gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                                          crossAxisCount: cols,
                                          crossAxisSpacing: 6,
                                          mainAxisSpacing: 6,
                                        ),
                                        delegate: SliverChildBuilderDelegate(
                                          (context, i) {
                                            final h = s.searchHits[i];
                                            if (h.asset.thumbPath.isEmpty) {
                                              s.requestThumbsFor([h.asset]);
                                            }
                                            return Stack(
                                              key: ValueKey(h.asset.id),
                                              fit: StackFit.expand,
                                              children: [
                                                AssetTileWidget(
                                                  key: ValueKey(h.asset.id),
                                                  asset: h.asset,
                                                  selected: s.selectedAssetIds.contains(h.asset.id),
                                                  selectionMode: s.isSelectionMode,
                                                  onToggleSelect: () =>
                                                      s.toggleAssetSelection(h.asset.id),
                                                  onRangeSelect: () =>
                                                      s.selectAssetRange(searchAssets, i),
                                                  onLongPressSelect: () =>
                                                      s.toggleAssetSelection(h.asset.id),
                                                  onTap: () => s.openViewer(searchAssets, i),
                                                ),
                                                if (h.channels.isNotEmpty)
                                                  Positioned(
                                                    left: 4,
                                                    bottom: 4,
                                                    child: Container(
                                                      padding: const EdgeInsets.symmetric(
                                                          horizontal: 6, vertical: 2),
                                                      decoration: BoxDecoration(
                                                        color: Colors.black.withValues(alpha: 0.72),
                                                        borderRadius: BorderRadius.circular(999),
                                                      ),
                                                      child: Text(
                                                        h.semanticScore != null
                                                            ? '${h.channels} ${h.semanticScore!.toStringAsFixed(2)}'
                                                            : h.channels,
                                                        style: const TextStyle(
                                                            color: Colors.white, fontSize: 10),
                                                      ),
                                                    ),
                                                  ),
                                              ],
                                            );
                                          },
                                          childCount: s.searchHits.length,
                                        ),
                                      ),
                                      if (showFooter)
                                        SliverToBoxAdapter(
                                          child: Padding(
                                            padding: const EdgeInsets.only(top: 12),
                                            child: Center(child: _buildLoadMoreButton(s)),
                                          ),
                                        ),
                                      SliverToBoxAdapter(
                                        child: SizedBox(height: widget.bottomClearance),
                                      ),
                                    ],
                                  );
                                },
                              )
                            : Builder(
                                builder: (context) {
                                  final showFooter = s.searchHasMore && !s.searchVerifying;
                                  return ListView.separated(
                                    padding: EdgeInsets.only(bottom: widget.bottomClearance),
                                    itemCount: s.searchHits.length + (showFooter ? 1 : 0),
                                    separatorBuilder: (_, _) => const SizedBox(height: 6),
                                    itemBuilder: (context, i) {
                                      if (showFooter && i == s.searchHits.length) {
                                        return Padding(
                                          padding: const EdgeInsets.symmetric(vertical: 8),
                                          child: Center(child: _buildLoadMoreButton(s)),
                                        );
                                      }
                                      final h = s.searchHits[i];
                                      if (h.asset.thumbPath.isEmpty) {
                                        s.requestThumbsFor([h.asset]);
                                      }
                                      final selected = s.selectedAssetIds.contains(h.asset.id);
                                      return ListTile(
                                        key: ValueKey(h.asset.id),
                                        shape: RoundedRectangleBorder(
                                            borderRadius: BorderRadius.circular(12)),
                                        selected: selected,
                                        selectedTileColor:
                                            scheme.primaryContainer.withValues(alpha: 0.45),
                                        tileColor: scheme.surfaceContainer,
                                        leading: ClipRRect(
                                          borderRadius: BorderRadius.circular(8),
                                          child: SizedBox(
                                            width: 48,
                                            height: 48,
                                            child: h.asset.thumbPath.isNotEmpty
                                                ? Image.file(
                                                    File(h.asset.thumbPath),
                                                    fit: BoxFit.cover,
                                                    cacheWidth: 128,
                                                    errorBuilder: (_, _, _) => Container(
                                                        color: scheme.surfaceContainerHigh),
                                                  )
                                                : Container(color: scheme.surfaceContainerHigh),
                                          ),
                                        ),
                                        title: Text(h.asset.filename,
                                            maxLines: 1, overflow: TextOverflow.ellipsis),
                                        subtitle: Text(h.asset.path,
                                            maxLines: 1, overflow: TextOverflow.ellipsis),
                                        trailing: s.isSelectionMode
                                            ? Checkbox(
                                                value: selected,
                                                onChanged: (_) =>
                                                    s.toggleAssetSelection(h.asset.id),
                                              )
                                            : (h.channels.isNotEmpty
                                                ? Chip(
                                                    label: Text(
                                                      h.semanticScore != null
                                                          ? '${h.channels} ${h.semanticScore!.toStringAsFixed(3)}'
                                                          : h.channels,
                                                      style: const TextStyle(fontSize: 10),
                                                    ),
                                                    visualDensity: VisualDensity.compact,
                                                  )
                                                : null),
                                        onLongPress: () => s.toggleAssetSelection(h.asset.id),
                                        onTap: () {
                                          final kb = HardwareKeyboard.instance;
                                          if (kb.isShiftPressed) {
                                            s.selectAssetRange(searchAssets, i);
                                          } else if (kb.isControlPressed ||
                                              kb.isMetaPressed ||
                                              s.isSelectionMode) {
                                            s.toggleAssetSelection(h.asset.id);
                                          } else {
                                            s.openViewer(searchAssets, i);
                                          }
                                        },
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

  Widget _buildLoadMoreButton(LumenState s) {
    if (s.searchLoadingMore) {
      return const Padding(
        padding: EdgeInsets.symmetric(vertical: 8),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            SizedBox(
              width: 16,
              height: 16,
              child: CircularProgressIndicator(strokeWidth: 2),
            ),
            SizedBox(width: 8),
            Text('Loading…'),
          ],
        ),
      );
    }
    final label = s.searchNextIsLowRelevance
        ? 'Show less relevant (${s.searchRemainingCount} more)'
        : 'Load more (${s.searchRemainingCount} more)';
    return OutlinedButton.icon(
      onPressed: s.loadMoreSearch,
      icon: const Icon(Icons.expand_more_rounded),
      label: Text(label),
    );
  }
}
