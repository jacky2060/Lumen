import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../state/lumen_state.dart';

/// Compact mobile header title slot that swaps in-place into a slim progress pill
/// during active scan/indexing/download jobs — zero overlap and zero vertical shift.
class InlineHeaderProgress extends StatelessWidget {
  const InlineHeaderProgress({
    super.key,
    required this.title,
    this.subtitle = '',
  });

  final String title;
  final String subtitle;

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final active = s.downloadActive || s.scanActive;

    if (!active) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            title,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
          ),
          if (subtitle.isNotEmpty)
            Text(
              subtitle,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: Theme.of(context).textTheme.labelSmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
            ),
        ],
      );
    }

    final isScan = s.scanActive;
    final label = isScan
        ? (s.scanStopping
            ? 'Stopping…'
            : (s.scanPhase.isNotEmpty ? s.scanPhase : 'Scanning'))
        : 'Downloading';
    final count = isScan
        ? (s.scanTotal > 0 ? '${s.scanDone}/${s.scanTotal}' : '')
        : (s.downloadProgress > 0 ? '${(s.downloadProgress * 100).round()}%' : '');
    final progress = isScan ? s.scanProgress : s.downloadProgress;

    return Material(
      color: scheme.surfaceContainerHigh,
      borderRadius: BorderRadius.circular(14),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: () => _showProgressSheet(context, s),
        child: Container(
          height: 46,
          padding: const EdgeInsets.fromLTRB(10, 6, 10, 7),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(14),
            border: Border.all(color: scheme.outlineVariant.withValues(alpha: 0.45)),
          ),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      label,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                    ),
                  ),
                  if (count.isNotEmpty) ...[
                    const SizedBox(width: 6),
                    Text(
                      count,
                      style: TextStyle(
                        fontSize: 11,
                        color: scheme.onSurfaceVariant,
                        fontFeatures: const [FontFeature.tabularFigures()],
                      ),
                    ),
                  ],
                ],
              ),
              ClipRRect(
                borderRadius: BorderRadius.circular(999),
                child: LinearProgressIndicator(
                  minHeight: 4,
                  value: progress > 0 ? progress : null,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  void _showProgressSheet(BuildContext context, LumenState s) {
    unawaitedSheet(context, s);
  }

  Future<void> unawaitedSheet(BuildContext context, LumenState state) {
    return showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (ctx) => ChangeNotifierProvider<LumenState>.value(
        value: state,
        child: Consumer<LumenState>(
          builder: (context, s, _) {
            final scheme = Theme.of(context).colorScheme;
            final isScan = s.scanActive;
            if (!isScan && !s.downloadActive) {
              WidgetsBinding.instance.addPostFrameCallback((_) {
                if (Navigator.of(context).canPop()) Navigator.of(context).pop();
              });
            }
            final heading = isScan
                ? (s.scanStopping
                    ? 'Stopping…'
                    : (s.scanPhase.isNotEmpty ? s.scanPhase : 'Scanning'))
                : 'Downloading';
            final count = isScan
                ? (s.scanTotal > 0 ? '${s.scanDone} / ${s.scanTotal}' : '')
                : (s.downloadProgress > 0 ? '${(s.downloadProgress * 100).round()}%' : '');
            final detail = isScan ? s.scanCurrentFile : s.downloadLabel;
            final progress = isScan ? s.scanProgress : s.downloadProgress;

            return SafeArea(
              child: Padding(
                padding: const EdgeInsets.fromLTRB(20, 4, 20, 20),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Row(
                      children: [
                        Expanded(
                          child: Text(
                            heading,
                            style: Theme.of(context)
                                .textTheme
                                .titleMedium
                                ?.copyWith(fontWeight: FontWeight.w600),
                          ),
                        ),
                        if (count.isNotEmpty)
                          Text(
                            count,
                            style: Theme.of(context).textTheme.bodySmall?.copyWith(
                                  color: scheme.onSurfaceVariant,
                                  fontFeatures: const [FontFeature.tabularFigures()],
                                ),
                          ),
                      ],
                    ),
                    const SizedBox(height: 10),
                    ClipRRect(
                      borderRadius: BorderRadius.circular(999),
                      child: LinearProgressIndicator(
                        minHeight: 6,
                        value: progress > 0 ? progress : null,
                      ),
                    ),
                    if (detail.isNotEmpty) ...[
                      const SizedBox(height: 8),
                      Text(
                        detail,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: Theme.of(context)
                            .textTheme
                            .bodySmall
                            ?.copyWith(color: scheme.onSurfaceVariant),
                      ),
                    ],
                    if (isScan) ...[
                      const SizedBox(height: 16),
                      FilledButton.tonal(
                        style: FilledButton.styleFrom(
                          foregroundColor: scheme.error,
                          minimumSize: const Size.fromHeight(44),
                        ),
                        onPressed: s.scanStopping ? null : s.cancelScan,
                        child: Text(s.scanStopping ? 'Stopping…' : 'Stop'),
                      ),
                    ],
                  ],
                ),
              ),
            );
          },
        ),
      ),
    );
  }
}
