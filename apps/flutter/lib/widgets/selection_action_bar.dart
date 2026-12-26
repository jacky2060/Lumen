import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

class SelectionShortcuts extends StatefulWidget {
  const SelectionShortcuts({
    super.key,
    required this.child,
    required this.enabled,
    required this.selectionMode,
    required this.hasItems,
    required this.onClear,
    required this.onSelectAll,
    required this.onDelete,
  });

  final Widget child;
  final bool enabled;
  final bool selectionMode;
  final bool hasItems;
  final VoidCallback onClear;
  final VoidCallback onSelectAll;
  final VoidCallback onDelete;

  @override
  State<SelectionShortcuts> createState() => _SelectionShortcutsState();
}

class _SelectionShortcutsState extends State<SelectionShortcuts> {
  final FocusNode _focusNode = FocusNode(debugLabel: 'SelectionShortcuts');

  @override
  void dispose() {
    _focusNode.dispose();
    super.dispose();
  }

  bool _isEditableFocused() {
    final primary = FocusManager.instance.primaryFocus;
    if (primary == null) return false;
    final ctx = primary.context;
    if (ctx == null) return false;
    if (ctx.widget is EditableText) return true;
    return ctx.findAncestorWidgetOfExactType<EditableText>() != null;
  }

  KeyEventResult _handleKey(FocusNode node, KeyEvent event) {
    if (!widget.enabled || event is! KeyDownEvent) {
      return KeyEventResult.ignored;
    }
    final editable = _isEditableFocused();
    final key = event.logicalKey;
    final kb = HardwareKeyboard.instance;
    final primaryMod = kb.isControlPressed || kb.isMetaPressed;

    if (key == LogicalKeyboardKey.escape && widget.selectionMode && !editable) {
      widget.onClear();
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.keyA && primaryMod && widget.hasItems && !editable) {
      widget.onSelectAll();
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.delete && widget.selectionMode && !editable) {
      widget.onDelete();
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  @override
  Widget build(BuildContext context) {
    return Focus(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: _handleKey,
      child: widget.child,
    );
  }
}

class SelectionActionBar extends StatelessWidget {
  const SelectionActionBar({
    super.key,
    required this.selectedCount,
    required this.totalCount,
    required this.onClear,
    required this.onSelectAll,
    required this.onShare,
    required this.onDelete,
    this.extraIcon,
    this.extraTooltip,
    this.onExtraAction,
  });

  final int selectedCount;
  final int totalCount;
  final VoidCallback onClear;
  final VoidCallback onSelectAll;
  final VoidCallback onShare;
  final VoidCallback onDelete;
  final IconData? extraIcon;
  final String? extraTooltip;
  final VoidCallback? onExtraAction;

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
          if (extraIcon != null && onExtraAction != null)
            IconButton(
              tooltip: extraTooltip,
              icon: Icon(extraIcon),
              onPressed: selectedCount > 0 ? onExtraAction : null,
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
