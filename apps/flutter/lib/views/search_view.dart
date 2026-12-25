import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../state/lumen_state.dart';
import '../widgets/asset_grid.dart';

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

  @override
  void initState() {
    super.initState();
    _ctrl = TextEditingController(text: context.read<LumenState>().searchQuery);
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final pad = widget.isCompact ? 8.0 : 16.0;

    return Padding(
      padding: EdgeInsets.fromLTRB(pad, widget.isCompact ? 8 : 14, pad, 0),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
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
              ],
            ),
          ),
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
                            ? 'Download a Smart Search model in Models & Setup for semantic search.'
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
                            child: Text(
                              'No matching items found.',
                              style: Theme.of(context).textTheme.bodyMedium?.copyWith(color: scheme.onSurfaceVariant),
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
                                  final assets = s.searchHits.map((h) => h.asset).toList();
                                  return GridView.builder(
                                    padding: EdgeInsets.only(bottom: widget.bottomClearance),
                                    gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                                      crossAxisCount: cols,
                                      crossAxisSpacing: 6,
                                      mainAxisSpacing: 6,
                                    ),
                                    itemCount: s.searchHits.length,
                                    itemBuilder: (context, i) {
                                      final h = s.searchHits[i];
                                      if (h.asset.thumbPath.isEmpty) s.requestThumbsFor([h.asset]);
                                      return Stack(
                                        fit: StackFit.expand,
                                        children: [
                                          AssetTileWidget(
                                            asset: h.asset,
                                            onTap: () => s.openViewer(assets, i),
                                          ),
                                          if (h.channels.isNotEmpty)
                                            Positioned(
                                              left: 4,
                                              bottom: 4,
                                              child: Container(
                                                padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                                decoration: BoxDecoration(
                                                  color: Colors.black.withValues(alpha: 0.72),
                                                  borderRadius: BorderRadius.circular(999),
                                                ),
                                                child: Text(
                                                  h.semanticScore != null
                                                      ? '${h.channels} ${h.semanticScore!.toStringAsFixed(2)}'
                                                      : h.channels,
                                                  style: const TextStyle(color: Colors.white, fontSize: 10),
                                                ),
                                              ),
                                            ),
                                        ],
                                      );
                                    },
                                  );
                                },
                              )
                            : ListView.separated(
                                padding: EdgeInsets.only(bottom: widget.bottomClearance),
                                itemCount: s.searchHits.length,
                                separatorBuilder: (_, _) => const SizedBox(height: 6),
                                itemBuilder: (context, i) {
                                  final h = s.searchHits[i];
                                  final assets = s.searchHits.map((x) => x.asset).toList();
                                  return ListTile(
                                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                                    tileColor: scheme.surfaceContainer,
                                    leading: ClipRRect(
                                      borderRadius: BorderRadius.circular(8),
                                      child: SizedBox(
                                        width: 48,
                                        height: 48,
                                        child: h.asset.thumbPath.isNotEmpty
                                            ? Image.file(File(h.asset.thumbPath), fit: BoxFit.cover, cacheWidth: 128)
                                            : Container(color: scheme.surfaceContainerHigh),
                                      ),
                                    ),
                                    title: Text(h.asset.filename, maxLines: 1, overflow: TextOverflow.ellipsis),
                                    subtitle: Text(h.asset.path, maxLines: 1, overflow: TextOverflow.ellipsis),
                                    trailing: h.channels.isNotEmpty
                                        ? Chip(
                                            label: Text(
                                              h.semanticScore != null
                                                  ? '${h.channels} ${h.semanticScore!.toStringAsFixed(3)}'
                                                  : h.channels,
                                              style: const TextStyle(fontSize: 10),
                                            ),
                                            visualDensity: VisualDensity.compact,
                                          )
                                        : null,
                                    onTap: () => s.openViewer(assets, i),
                                  );
                                },
                              ),
          ),
        ],
      ),
    );
  }
}
