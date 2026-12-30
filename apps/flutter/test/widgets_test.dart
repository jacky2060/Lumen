import 'dart:convert';
import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:lumen_app/services/platform_bridge.dart';
import 'package:lumen_app/src/rust/api.dart' as rust;
import 'package:lumen_app/state/lumen_state.dart';
import 'package:lumen_app/views/duplicates_view.dart';
import 'package:lumen_app/views/library_view.dart';
import 'package:lumen_app/views/people_view.dart';
import 'package:lumen_app/views/search_view.dart';
import 'package:lumen_app/views/viewer_overlay.dart';
import 'package:lumen_app/widgets/adaptive_shell.dart';
import 'package:lumen_app/widgets/animated_gif_view.dart';
import 'package:lumen_app/widgets/asset_grid.dart';
import 'package:lumen_app/widgets/selection_action_bar.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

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

  test('normalizeGifFrameDuration clamps degenerate delays to 100ms', () {
    expect(
      normalizeGifFrameDuration(Duration.zero),
      const Duration(milliseconds: 100),
    );
    expect(
      normalizeGifFrameDuration(const Duration(milliseconds: 10)),
      const Duration(milliseconds: 100),
    );
    expect(
      normalizeGifFrameDuration(const Duration(milliseconds: 80)),
      const Duration(milliseconds: 80),
    );
  });

  testWidgets('AnimatedGifView decodes multi-frame GIF and advances past frame 0', (tester) async {
    final gifBytes = base64Decode(
      'R0lGODlhAQABAIABAP8AAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh+QQJCgABACwAAAAAAQABAAACAkQBACH5BAkKAAEALAAAAAABAAEAAAICRAEAOw==',
    );
    final dir = await tester.runAsync(() => Directory.systemTemp.createTemp('lumen_gif_widget_'));
    final gifFile = File('${dir!.path}/anim.gif');
    await tester.runAsync(() => gifFile.writeAsBytes(gifBytes));
    addTearDown(() async {
      if (dir.existsSync()) dir.deleteSync(recursive: true);
    });

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: AnimatedGifView(path: gifFile.path),
        ),
      ),
    );

    // Wait for async readAsBytes + instantiateImageCodec + first frame.
    for (var i = 0; i < 10; i++) {
      await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 15)));
      await tester.pump();
      if (find.byType(RawImage).evaluate().isNotEmpty) break;
    }
    expect(find.byType(RawImage), findsOneWidget);
    final firstFrame = tester.widget<RawImage>(find.byType(RawImage)).image;
    expect(firstFrame, isNotNull);

    // Advance past the 100ms frame delay and confirm a new frame image is emitted.
    await tester.pump(const Duration(milliseconds: 150));
    await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 30)));
    await tester.pump();
    final secondFrame = tester.widget<RawImage>(find.byType(RawImage)).image;
    expect(secondFrame, isNotNull);
    expect(identical(firstFrame, secondFrame), isFalse);

    // Unmount cleanly without pending timer or disposal errors.
    await tester.pumpWidget(const SizedBox.shrink());
    await tester.pump();
  });

  testWidgets('ViewerOverlay grabs foreground keyboard focus from background TextField', (tester) async {
    final state = LumenState(platform: PlatformBridge());
    final bgFocus = FocusNode();
    addTearDown(bgFocus.dispose);

    Widget buildApp() => ChangeNotifierProvider.value(
          value: state,
          child: MaterialApp(
            home: Scaffold(
              body: Consumer<LumenState>(
                builder: (_, s, _) => Stack(
                  children: [
                    ExcludeFocus(
                      excluding: s.viewerOpen,
                      child: TextField(focusNode: bgFocus),
                    ),
                    if (s.viewerOpen) const Positioned.fill(child: ViewerOverlay()),
                  ],
                ),
              ),
            ),
          ),
        );

    await tester.pumpWidget(buildApp());
    await tester.tap(find.byType(TextField));
    await tester.pump();
    expect(bgFocus.hasFocus, isTrue);

    state.viewerList = [_asset(1)];
    state.viewerIndex = 0;
    state.viewerOpen = true;
    state.notifyListeners();
    await tester.pump();
    await tester.pump();
    expect(bgFocus.hasFocus, isFalse);

    await tester.sendKeyEvent(LogicalKeyboardKey.escape);
    await tester.pump();
    expect(state.viewerOpen, isFalse);
  });

  testWidgets('LibraryView Smart Index tile covers no-model, full, paused, and scanning states at 360px', (tester) async {
    tester.view.physicalSize = const Size(360, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final state = LumenState(platform: PlatformBridge())
      ..activeTab = LumenTab.library
      ..initialized = true
      ..onboardingCompleted = true;

    Widget wrap() => ChangeNotifierProvider<LumenState>.value(
          value: state,
          child: const MaterialApp(
            home: Scaffold(
              body: LibraryView(isCompact: true, bottomClearance: 96),
            ),
          ),
        );

    // 1. No models installed -> shows message and tap opens Settings.
    await tester.pumpWidget(wrap());
    expect(find.textContaining('No models installed'), findsOneWidget);
    await tester.tap(find.text('Smart Index'));
    await tester.pump();
    expect(state.activeTab, LumenTab.settings);

    // 2. All models installed (idle) -> renders Embed, Faces, OCR counts with no overflow.
    state
      ..activeTab = LumenTab.library
      ..activeEngineInstalled = true
      ..faceModelInstalled = true
      ..ocrModelInstalled = true
      ..embeddedCount = 10292
      ..totalEmbeddable = 10301
      ..faceDone = 8120
      ..faceTotal = 8120
      ..ocrDone = 8100
      ..ocrTotal = 8120;
    state.notifyListeners();
    await tester.pump();
    expect(find.text('Embed'), findsOneWidget);
    expect(find.text('10292/10301'), findsOneWidget);
    expect(find.text('Faces'), findsOneWidget);
    expect(find.text('8120/8120'), findsOneWidget);
    expect(find.text('OCR'), findsOneWidget);
    expect(find.text('8100/8120'), findsOneWidget);
    // Ensure metric value gets full remaining width (not halved by Spacer + Flexible)
    // and all three values align cleanly to the same right edge.
    final embedLabelRect = tester.getRect(find.text('Embed'));
    final embedValRect = tester.getRect(find.text('10292/10301'));
    final facesValRect = tester.getRect(find.text('8120/8120'));
    final ocrValRect = tester.getRect(find.text('8100/8120'));
    expect(embedValRect.left - embedLabelRect.right, closeTo(6.0, 0.5));
    expect(embedValRect.right, closeTo(facesValRect.right, 0.5));
    expect(embedValRect.right, closeTo(ocrValRect.right, 0.5));
    expect(tester.takeException(), isNull);

    // 3. Mixed missing + paused state.
    state
      ..ocrModelInstalled = false
      ..autoPausedSummary = 'Auto-scan paused after error: Faces — tap Scan All to resume';
    state.notifyListeners();
    await tester.pump();
    expect(find.text('No model'), findsOneWidget);
    expect(find.byIcon(Icons.warning_amber_rounded), findsOneWidget);
    expect(tester.takeException(), isNull);

    // 4. Active scan -> shows progress & disables tile tap.
    state
      ..scanActive = true
      ..scanPhase = 'Indexing'
      ..scanDone = 711
      ..scanTotal = 839
      ..scanProgress = 711 / 839
      ..scanCurrentFile = 'sample_photo_with_a_very_long_filename.jpg';
    state.notifyListeners();
    await tester.pump();
    expect(find.text('Indexing'), findsOneWidget);
    expect(find.text('711/839'), findsOneWidget);
    final smartInk = tester.widget<InkWell>(
      find.ancestor(of: find.text('Indexing'), matching: find.byType(InkWell)),
    );
    expect(smartInk.onTap, isNull);
    expect(tester.takeException(), isNull);
  });

  testWidgets('AdaptiveShell uses NavigationBar, InlineHeaderProgress, non-shifting overlays, and auto-dismiss', (tester) async {
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final state = LumenState(platform: PlatformBridge())
      ..activeTab = LumenTab.timeline
      ..initialized = true
      ..onboardingCompleted = true
      ..scanActive = true
      ..scanPhase = 'Indexing'
      ..scanDone = 711
      ..scanTotal = 839
      ..scanProgress = 711 / 839
      ..scanCurrentFile = 'photo.jpg';

    await tester.pumpWidget(
      ChangeNotifierProvider<LumenState>.value(
        value: state,
        child: const MaterialApp(home: AdaptiveShell()),
      ),
    );
    await tester.pump();

    // 3-destination NavigationBar replaces floating pill + FAB on compact.
    final navBar = find.byType(NavigationBar);
    expect(navBar, findsOneWidget);
    expect(find.descendant(of: navBar, matching: find.text('Photos')), findsOneWidget);
    expect(find.descendant(of: navBar, matching: find.text('Library')), findsOneWidget);
    expect(find.descendant(of: navBar, matching: find.text('Search')), findsOneWidget);

    // Inline progress replaces title slot; tapping opens detail sheet with large Stop button.
    final headerPill = find.text('711/839');
    expect(headerPill, findsOneWidget);
    final beforeTopY = tester.getTopLeft(headerPill).dy;

    // Showing a toast overlays the top without shifting content downward.
    state.showToast('Saved changes');
    await tester.pump();
    expect(find.text('Saved changes'), findsOneWidget);
    expect(tester.getTopLeft(headerPill).dy, equals(beforeTopY));

    // Toast auto-dismisses after 4 seconds.
    await tester.pump(const Duration(seconds: 4));
    expect(find.text('Saved changes'), findsNothing);

    // Error also auto-dismisses after 8 seconds without shifting content.
    state.showError('Temporary error');
    await tester.pump();
    expect(find.text('Temporary error'), findsOneWidget);
    expect(tester.getTopLeft(headerPill).dy, equals(beforeTopY));
    await tester.pump(const Duration(seconds: 8));
    expect(find.text('Temporary error'), findsNothing);

    // Tap inline pill -> modal bottom sheet with large Stop button flipping to disabled Stopping…
    await tester.tap(headerPill);
    await tester.pumpAndSettle();
    final stopBtn = find.widgetWithText(FilledButton, 'Stop');
    expect(stopBtn, findsOneWidget);
    expect(tester.getRect(stopBtn).height, greaterThanOrEqualTo(44));

    state.scanStopping = true;
    state.notifyListeners();
    await tester.pump();
    final stoppingBtn = find.widgetWithText(FilledButton, 'Stopping…');
    expect(stoppingBtn, findsOneWidget);
    expect(tester.widget<FilledButton>(stoppingBtn).onPressed, isNull);
    expect(tester.takeException(), isNull);
  });

  testWidgets('AdaptiveShell expanded rail docks progress strip with Stop button', (tester) async {
    tester.view.physicalSize = const Size(1024, 768);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final state = LumenState(platform: PlatformBridge())
      ..activeTab = LumenTab.library
      ..initialized = true
      ..onboardingCompleted = true
      ..scanActive = true
      ..scanPhase = 'Indexing'
      ..scanDone = 10
      ..scanTotal = 20
      ..scanProgress = 0.5
      ..scanCurrentFile = 'photo.jpg';

    await tester.pumpWidget(
      ChangeNotifierProvider<LumenState>.value(
        value: state,
        child: const MaterialApp(home: AdaptiveShell()),
      ),
    );
    await tester.pump();

    expect(find.byType(NavigationBar), findsNothing);
    expect(find.widgetWithText(FilledButton, 'Stop'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('AdaptiveShell medium view shows InlineHeaderProgress, statsSummary, and rail progress ring', (tester) async {
    tester.view.physicalSize = const Size(744, 1133);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final state = LumenState(platform: PlatformBridge())
      ..activeTab = LumenTab.timeline
      ..initialized = true
      ..onboardingCompleted = true
      ..totalAssets = 10413
      ..favoriteCount = 5
      ..duplicateCount = 16;

    await tester.pumpWidget(
      ChangeNotifierProvider<LumenState>.value(
        value: state,
        child: const MaterialApp(home: AdaptiveShell()),
      ),
    );
    await tester.pump();

    expect(find.byType(NavigationBar), findsNothing);
    expect(find.byIcon(Icons.radar_rounded), findsOneWidget);
    expect(find.text('Photos'), findsNWidgets(2)); // header + filter chip
    expect(find.text('10413 items • 5 fav • 16 dup'), findsOneWidget);

    // Active scan shows inline header pill AND collapsed rail progress ring button.
    state
      ..scanActive = true
      ..scanPhase = 'Indexing'
      ..scanDone = 711
      ..scanTotal = 839
      ..scanProgress = 711 / 839
      ..scanCurrentFile = 'photo.jpg';
    state.notifyListeners();
    await tester.pump();

    expect(find.text('711/839'), findsOneWidget);
    final ring = find.byType(CircularProgressIndicator);
    expect(ring, findsOneWidget);

    // Tapping the collapsed rail ring opens the shared progress detail + Stop sheet.
    await tester.tap(ring);
    await tester.pumpAndSettle();
    expect(find.widgetWithText(FilledButton, 'Stop'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('LibraryView shortcut tiles scale cleanly without clipping or huge voids', (tester) async {
    final state = LumenState(platform: PlatformBridge())
      ..activeTab = LumenTab.library
      ..initialized = true
      ..onboardingCompleted = true
      ..activeEngineInstalled = true
      ..faceModelInstalled = true
      ..ocrModelInstalled = true
      ..embeddedCount = 456
      ..totalEmbeddable = 4331
      ..faceDone = 4323
      ..faceTotal = 4331
      ..ocrDone = 4323
      ..ocrTotal = 4331
      ..watcherStatus = 'Watching 4 folder(s)';

    for (final (width, expectSingleRow) in [
      (580.0, false), // wide compact: 2x2, compact height
      (620.0, false), // narrow medium: 2x2 (content pane < 720)
      (840.0, false), // expanded rail boundary: 2x2 (content pane ~612 < 720)
      (1100.0, true), // wide desktop: 4x1 (content pane ~872 >= 720)
    ]) {
      tester.view.physicalSize = Size(width, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      await tester.pumpWidget(
        ChangeNotifierProvider<LumenState>.value(
          value: state,
          child: const MaterialApp(home: AdaptiveShell()),
        ),
      );
      await tester.pump();

      final lib = find.byType(LibraryView);
      final favTitle = tester.getTopLeft(find.descendant(of: lib, matching: find.text('Favorites')));
      final smartTitle = tester.getTopLeft(find.descendant(of: lib, matching: find.text('Smart Index')));
      final settingsTitle = tester.getTopLeft(find.descendant(of: lib, matching: find.text('Settings')));
      final ocrRect = tester.getRect(find.descendant(of: lib, matching: find.text('OCR')));
      final smartCard = find
          .ancestor(
            of: find.descendant(of: lib, matching: find.text('Smart Index')),
            matching: find.byType(Card),
          )
          .first;
      final smartRect = tester.getRect(smartCard);

      // Zero vertical clipping of OCR row and no bloated 220px square void.
      expect(ocrRect.bottom, lessThanOrEqualTo(smartRect.bottom), reason: 'width=$width');
      expect(smartRect.height, lessThan(150), reason: 'width=$width');

      if (expectSingleRow) {
        expect(favTitle.dy, equals(smartTitle.dy), reason: 'width=$width');
        expect(favTitle.dy, equals(settingsTitle.dy), reason: 'width=$width');
      } else {
        expect(settingsTitle.dy, greaterThan(favTitle.dy), reason: 'width=$width');
      }
      expect(tester.takeException(), isNull, reason: 'width=$width');
    }
  });

  testWidgets('DuplicatesView renders loading indicator and empty states cleanly', (tester) async {
    final state = LumenState(platform: PlatformBridge())
      ..activeTab = LumenTab.duplicates
      ..dupesNearMode = true
      ..dupesLoading = true;

    Widget wrap() => ChangeNotifierProvider<LumenState>.value(
          value: state,
          child: const MaterialApp(
            home: Scaffold(
              body: DuplicatesView(isCompact: true, bottomClearance: 96),
            ),
          ),
        );

    await tester.pumpWidget(wrap());
    expect(find.byType(CircularProgressIndicator), findsOneWidget);
    expect(find.text('Finding near duplicates...'), findsOneWidget);

    state.dupesLoading = false;
    state.notifyListeners();
    await tester.pump();
    expect(find.byType(CircularProgressIndicator), findsNothing);
    expect(
      find.text('Generate embeddings in Settings for near-duplicate detection.'),
      findsOneWidget,
    );
    expect(tester.takeException(), isNull);
  });

  testWidgets('SearchView renders Verify (d1) chip and streaming progress strip', (tester) async {
    final state = LumenState(platform: PlatformBridge())
      ..activeTab = LumenTab.search
      ..activeEngineInstalled = true
      ..hasActiveEmbeddings = true
      ..d1ModelInstalled = true
      ..d1VerifyEnabled = true
      ..searchQuery = 'yummy food'
      ..searchHasRun = true
      ..searchVerifying = true
      ..searchVerifyDone = 7
      ..searchVerifyTotal = 40
      ..searchVerifyMatched = 4;

    await tester.pumpWidget(
      ChangeNotifierProvider<LumenState>.value(
        value: state,
        child: const MaterialApp(
          home: Scaffold(
            body: SearchView(isCompact: false, bottomClearance: 32),
          ),
        ),
      ),
    );
    await tester.pump();

    expect(find.text('Verify (d1)'), findsOneWidget);
    expect(find.text('Verifying 7/40 • 4 matched'), findsOneWidget);
    expect(find.widgetWithText(TextButton, 'Stop'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('SearchView renders Load more and Show less relevant footer states', (tester) async {
    final item = rust.FrbAsset(
      id: 42,
      path: '/tmp/42.jpg',
      filename: '42.jpg',
      isVideo: false,
      mimeType: 'image/jpeg',
      sizeBytes: BigInt.from(128),
      mtimeMs: 0,
      dateKey: '2026-12-26',
      sha256: '',
      isFavorite: false,
      isCorrupt: false,
      thumbPath: '/tmp/nonexistent_thumb_42.jpg',
    );
    final state = LumenState(platform: PlatformBridge())
      ..activeTab = LumenTab.search
      ..activeEngineInstalled = true
      ..hasActiveEmbeddings = true
      ..searchQuery = 'sunset'
      ..searchHasRun = true
      ..searchHasMore = true
      ..searchNextIsLowRelevance = true
      ..searchRemainingCount = 12
      ..searchHits = [
        rust.FrbSearchHit(asset: item, semanticScore: 0.62, channels: 'SEM'),
      ];

    await tester.pumpWidget(
      ChangeNotifierProvider<LumenState>.value(
        value: state,
        child: const MaterialApp(
          home: Scaffold(
            body: SearchView(isCompact: false, bottomClearance: 32),
          ),
        ),
      ),
    );
    await tester.pump();
    expect(find.text('Show less relevant (12 more)'), findsOneWidget);

    // Switch to normal pagination label in list mode.
    state
      ..searchGridMode = false
      ..searchNextIsLowRelevance = false
      ..searchRemainingCount = 5;
    state.notifyListeners();
    await tester.pump();
    expect(find.text('Load more (5 more)'), findsOneWidget);

    // Empty strong matches still expose the button when lower-relevance hits exist.
    state
      ..searchHits = []
      ..searchNextIsLowRelevance = true
      ..searchRemainingCount = 8;
    state.notifyListeners();
    await tester.pump();
    expect(find.text('No strong matches found.'), findsOneWidget);
    expect(find.text('Show less relevant (8 more)'), findsOneWidget);

    // Hidden while verifying or when no more hits remain.
    state.searchVerifying = true;
    state.notifyListeners();
    await tester.pump();
    expect(find.text('Show less relevant (8 more)'), findsNothing);

    state
      ..searchVerifying = false
      ..searchHasMore = false;
    state.notifyListeners();
    await tester.pump();
    expect(find.text('Show less relevant (8 more)'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('ViewerOverlay shows match heatmap button only for ColQwen3.5 search hits', (tester) async {
    final item = _asset(99);
    final state = LumenState(platform: PlatformBridge())
      ..activeEngineIndex = 5
      ..searchQuery = 'yummy food'
      ..searchHits = [
        rust.FrbSearchHit(asset: item, semanticScore: 6.5, channels: 'COL'),
      ]
      ..viewerOpen = true
      ..viewerList = [item]
      ..viewerIndex = 0;

    await tester.pumpWidget(
      ChangeNotifierProvider<LumenState>.value(
        value: state,
        child: const MaterialApp(home: ViewerOverlay()),
      ),
    );
    await tester.pump();
    expect(find.byIcon(Icons.gradient_rounded), findsOneWidget);

    // Ensure main image always uses BoxFit.contain even when width/height are missing.
    final imgWidget = tester.widget<Image>(find.byType(Image).first);
    expect(imgWidget.fit, BoxFit.contain);

    // Toggling heatmap on reveals the opacity slider pill.
    await tester.tap(find.byIcon(Icons.gradient_rounded));
    await tester.pump();
    expect(find.byIcon(Icons.opacity_rounded), findsOneWidget);
    expect(find.text('60%'), findsOneWidget);

    // Switching to pplx-embed-v2-late keeps the match heatmap toggle visible.
    state.activeEngineIndex = 8;
    state.notifyListeners();
    await tester.pump();
    expect(find.byIcon(Icons.gradient_rounded), findsOneWidget);

    // Switching to non-ColQwen engine hides the heatmap toggle and slider.
    state.activeEngineIndex = 2;
    state.notifyListeners();
    await tester.pump();
    expect(find.byIcon(Icons.gradient_rounded), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('ViewerOverlay keeps action buttons fixed across image and video at desktop and mobile widths', (tester) async {
    final image = _asset(76);
    final video = rust.FrbAsset(
      id: 77,
      path: '/tmp/nonexistent_video_77.mp4',
      filename: 'clip.mp4',
      isVideo: true,
      mimeType: 'video/mp4',
      sizeBytes: BigInt.from(1024),
      mtimeMs: 0,
      dateKey: '2026-12-30',
      sha256: '',
      isFavorite: false,
      isCorrupt: false,
      thumbPath: '/tmp/nonexistent_thumb_77.jpg',
    );
    final state = LumenState(platform: PlatformBridge())
      ..viewerOpen = true
      ..viewerList = [image, video]
      ..viewerIndex = 0;

    for (final size in [const Size(1200, 800), const Size(390, 844)]) {
      tester.view.physicalSize = size;
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      state.viewerIndex = 0;
      await tester.pumpWidget(
        ChangeNotifierProvider<LumenState>.value(
          value: state,
          child: const MaterialApp(home: ViewerOverlay()),
        ),
      );
      await tester.pump();
      final imgFavDx = tester.getCenter(find.byTooltip('Favorite (F)')).dx;
      final imgTrashDx = tester.getCenter(find.byTooltip('Move to Trash (Del)')).dx;

      state.viewerIndex = 1;
      state.notifyListeners();
      await tester.pump();
      expect(tester.getCenter(find.byTooltip('Favorite (F)')).dx, equals(imgFavDx));
      expect(tester.getCenter(find.byTooltip('Move to Trash (Del)')).dx, equals(imgTrashDx));
      expect(tester.takeException(), isNull);
    }
  });
}
