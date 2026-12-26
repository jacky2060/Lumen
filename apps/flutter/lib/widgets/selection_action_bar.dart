import 'package:material_ui/material_ui.dart';

class SelectionActionBar extends StatelessWidget {
  const SelectionActionBar({
    super.key,
    required this.selectedCount,
    required this.totalCount,
    required this.onClear,
    required this.onSelectAll,
    required this.onShare,
    required this.onDelete,
  });

  final int selectedCount;
  final int totalCount;
  final VoidCallback onClear;
  final VoidCallback onSelectAll;
  final VoidCallback onShare;
  final VoidCallback onDelete;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final allSelected = totalCount > 0 && selectedCount >= totalCount;

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 2),
      decoration: BoxDecoration(
        color: scheme.secondaryContainer.withValues(alpha: 0.72),
        borderRadius: BorderRadius.circular(999),
      ),
      child: Row(
        children: [
          IconButton(
            tooltip: 'Clear selection (Esc)',
            icon: const Icon(Icons.close_rounded),
            onPressed: onClear,
          ),
          Expanded(
            child: Text(
              '$selectedCount selected',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: Theme.of(context).textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                    color: scheme.onSecondaryContainer,
                  ),
            ),
          ),
          TextButton(
            onPressed: allSelected ? onClear : onSelectAll,
            child: Text(allSelected ? 'None' : 'All'),
          ),
          IconButton(
            tooltip: 'Share selected',
            icon: const Icon(Icons.share_rounded),
            onPressed: selectedCount > 0 ? onShare : null,
          ),
          IconButton(
            tooltip: 'Move selected to Trash (Delete)',
            icon: Icon(Icons.delete_outline_rounded, color: scheme.error),
            onPressed: selectedCount > 0 ? onDelete : null,
          ),
        ],
      ),
    );
  }
}

Future<bool> confirmTrashSelected(BuildContext context, int count) async {
  final label = count == 1 ? '1 item' : '$count items';
  final ok = await showDialog<bool>(
    context: context,
    builder: (ctx) => AlertDialog(
      title: Text('Move $label to Trash?'),
      content: Text('Move $label to Trash and remove them from Lumen?'),
      actions: [
        TextButton(
          onPressed: () => Navigator.pop(ctx, false),
          child: const Text('Cancel'),
        ),
        FilledButton(
          style: FilledButton.styleFrom(
            backgroundColor: Theme.of(ctx).colorScheme.error,
          ),
          onPressed: () => Navigator.pop(ctx, true),
          child: const Text('Move to Trash'),
        ),
      ],
    ),
  );
  return ok == true;
}
