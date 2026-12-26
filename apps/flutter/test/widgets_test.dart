import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lumen_app/src/rust/api.dart' as rust;
import 'package:lumen_app/views/people_view.dart';
import 'package:lumen_app/widgets/asset_grid.dart';
import 'package:lumen_app/widgets/selection_action_bar.dart';
import 'package:material_ui/material_ui.dart';

rust.FrbAsset _asset(int id) => rust.FrbAsset(
      id: id,
      path: '/tmp/$id.jpg',
      filename: '$id.jpg',
      isVideo: false,
      mimeType: 'image/jpeg',
      sizeBytes: BigInt.from(128),
      mtimeMs: 0,
      dateKey: '2026-12-26',
      sha256: '',
      isFavorite: false,
      isCorrupt: false,
      thumbPath: '',
    );

void main() {
  testWidgets('AssetGrid pinch suppresses tap and PointerCancel restores taps', (tester) async {
    final assets = List.generate(12, (i) => _asset(i + 1));
    int? tappedId;
    int? lastCols;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SizedBox(
            width: 400,
            height: 600,
            child: AssetGrid(
              assets: assets,
              groupMode: 2,
              density: 1,
              isCompact: true,
              columnCount: 4,
              onColumnCountChanged: (c) => lastCols = c,
              storageKey: 'test_grid_pinch',
              onTapAsset: (list, idx) => tappedId = list[idx].id,
              onRequestThumbs: (_) {},
            ),
          ),
        ),
      ),
    );

    // Baseline single tap works.
    await tester.tap(find.byKey(const ValueKey(1)));
    await tester.pump();
    expect(tappedId, 1);

    // Two-finger pinch (>24 px span) engages zoom and suppresses taps.
    tappedId = null;
    final p1 = await tester.startGesture(const Offset(100, 200), pointer: 1, kind: PointerDeviceKind.touch);
    final p2 = await tester.startGesture(const Offset(200, 200), pointer: 2, kind: PointerDeviceKind.touch);
    await p1.moveBy(const Offset(-40, 0));
    await p2.moveBy(const Offset(80, 0));
    await tester.pump();
    expect(lastCols, isNotNull);

    // Cancel both pointers so _multiTouchActive must reset cleanly.
    await p1.cancel();
    await p2.cancel();
    await tester.pump(const Duration(milliseconds: 50));

    // Subsequent tap works again.
    await tester.tap(find.byKey(const ValueKey(2)));
    await tester.pump();
    expect(tappedId, 2);
  });

  testWidgets('SelectionShortcuts gates Escape, Delete, and Ctrl+A on EditableText focus and enabled', (tester) async {
    var cleared = 0;
    var selectedAll = 0;
    var deleted = 0;
    final textFocus = FocusNode();
    addTearDown(textFocus.dispose);

    Widget buildTree({required bool enabled}) => MaterialApp(
          home: Scaffold(
            body: SelectionShortcuts(
              enabled: enabled,
              selectionMode: true,
              hasItems: true,
              onClear: () => cleared++,
              onSelectAll: () => selectedAll++,
              onDelete: () => deleted++,
              child: Column(
                children: [
                  TextField(focusNode: textFocus),
                  const SizedBox(height: 16, child: Text('body')),
                ],
              ),
            ),
          ),
        );

    await tester.pumpWidget(buildTree(enabled: true));

    // While TextField has focus, shortcuts must NOT fire.
    await tester.tap(find.byType(TextField));
    await tester.pump();
    await tester.sendKeyEvent(LogicalKeyboardKey.escape);
    await tester.sendKeyEvent(LogicalKeyboardKey.delete);
    await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
    await tester.sendKeyEvent(LogicalKeyboardKey.keyA);
    await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
    await tester.pump();
    expect(cleared, 0);
    expect(deleted, 0);
    expect(selectedAll, 0);

    // Unfocus text field and focus SelectionShortcuts subtree -> shortcuts fire.
    textFocus.unfocus();
    FocusManager.instance.primaryFocus?.unfocus();
    await tester.pump();
    final shortcutFocus = tester.widget<Focus>(find.descendant(
      of: find.byType(SelectionShortcuts),
      matching: find.byType(Focus),
    ).first);
    shortcutFocus.focusNode?.requestFocus();
    await tester.pump();

    await tester.sendKeyEvent(LogicalKeyboardKey.escape);
    await tester.sendKeyEvent(LogicalKeyboardKey.delete);
    await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
    await tester.sendKeyEvent(LogicalKeyboardKey.keyA);
    await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
    await tester.pump();
    expect(cleared, 1);
    expect(deleted, 1);
    expect(selectedAll, 1);

    // When enabled=false (e.g., viewerOpen), shortcuts must NOT fire.
    await tester.pumpWidget(buildTree(enabled: false));
    await tester.pump();
    await tester.sendKeyEvent(LogicalKeyboardKey.escape);
    await tester.sendKeyEvent(LogicalKeyboardKey.delete);
    await tester.pump();
    expect(cleared, 1);
    expect(deleted, 1);
  });

  testWidgets('MergePersonDialog preserves custom typed name across radio switches and blank sends null', (tester) async {
    ({String dstId, String? newName})? result;
    const p1 = rust.FrbPerson(
      id: 'p1',
      name: 'Alice',
      subtitle: '5 faces',
      faceCount: 5,
      isHidden: false,
      coverPath: '',
    );
    const p2 = rust.FrbPerson(
      id: 'p2',
      name: 'Unnamed',
      subtitle: '2 faces',
      faceCount: 2,
      isHidden: true,
      coverPath: '',
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Builder(
          builder: (ctx) => Scaffold(
            body: Center(
              child: FilledButton(
                onPressed: () async {
                  result = await showDialog<({String dstId, String? newName})>(
                    context: ctx,
                    builder: (_) => const MergePersonDialog(candidates: [p1, p2]),
                  );
                },
                child: const Text('Open'),
              ),
            ),
          ),
        ),
      ),
    );

    await tester.tap(find.text('Open'));
    await tester.pumpAndSettle();
    expect(find.text('HIDDEN'), findsOneWidget);

    // Edit custom name, then switch radio to p2: custom name must be preserved.
    await tester.enterText(find.byType(TextField), 'Alice Smith');
    await tester.tap(find.text('Unnamed'));
    await tester.pump();
    final tf = tester.widget<TextField>(find.byType(TextField));
    expect(tf.controller?.text, 'Alice Smith');

    await tester.tap(find.text('Merge'));
    await tester.pumpAndSettle();
    expect(result, (dstId: 'p2', newName: 'Alice Smith'));

    // Re-open, clear text field -> returns newName: null (preserves existing name).
    await tester.tap(find.text('Open'));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), '   ');
    await tester.tap(find.text('Merge'));
    await tester.pumpAndSettle();
    expect(result, (dstId: 'p1', newName: null));
  });
}
