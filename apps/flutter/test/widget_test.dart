import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:lumen_app/services/platform_bridge.dart';
import 'package:lumen_app/src/rust/api.dart' as rust;
import 'package:lumen_app/state/lumen_state.dart';
import 'package:lumen_app/theme/lumen_theme.dart';
import 'package:lumen_app/views/viewer_gestures.dart';
import 'package:lumen_app/widgets/asset_grid.dart';
import 'package:lumen_app/widgets/selection_action_bar.dart';
import 'package:lumen_app/widgets/video_player_surface.dart';

void main() {
  test('computeGridCrossAxisCount honors compact and desktop densities', () {
    for (final w in [344.0, 377.0, 396.0]) {
      expect(computeGridCrossAxisCount(w, density: 0, isCompact: true), 5);
      expect(computeGridCrossAxisCount(w, density: 1, isCompact: true), 4);
      expect(computeGridCrossAxisCount(w, density: 2, isCompact: true), 3);
    }
    for (final w in [344.0, 377.0, 396.0, 414.0, 524.0, 583.0]) {
      final s = computeGridCrossAxisCount(w, density: 0, isCompact: true);
      final m = computeGridCrossAxisCount(w, density: 1, isCompact: true);
      final l = computeGridCrossAxisCount(w, density: 2, isCompact: true);
      expect(s, greaterThan(m));
      expect(m, greaterThan(l));
      expect(l, greaterThanOrEqualTo(3));
    }
    for (final w in [492.0, 542.0, 580.0, 672.0, 820.0, 1020.0, 1200.0, 1660.0]) {
      final s = computeGridCrossAxisCount(w, density: 0, isCompact: false);
      final m = computeGridCrossAxisCount(w, density: 1, isCompact: false);
      final l = computeGridCrossAxisCount(w, density: 2, isCompact: false);
      expect(s, greaterThan(m));
      expect(m, greaterThan(l));
    }
  });

  test('LumenTheme builds light, dark, and AMOLED themes cleanly', () {
    final light = LumenTheme.buildLight();
    final dark = LumenTheme.buildDark();
    final amoled = LumenTheme.buildDark(isAmoled: true);
    expect(light.colorScheme.brightness.name, 'light');
    expect(dark.colorScheme.brightness.name, 'dark');
    expect(amoled.scaffoldBackgroundColor.toARGB32(), 0xFF000000);
  });

  test('formatDuration handles seconds, minutes, and hours', () {
    expect(formatDuration(const Duration(seconds: 7)), '00:07');
    expect(formatDuration(const Duration(minutes: 2, seconds: 15)), '02:15');
    expect(formatDuration(const Duration(hours: 1, minutes: 4, seconds: 9)), '1:04:09');
  });

  test('isGifAsset detects GIF by mime type or extension', () {
    rust.FrbAsset mk(String name, String mime) => rust.FrbAsset(
          id: 1,
          path: '/tmp/$name',
          filename: name,
          isVideo: false,
          mimeType: mime,
          sizeBytes: BigInt.from(128),
          mtimeMs: 0,
          dateKey: '2026-12-25',
          sha256: '',
          isFavorite: false,
          isCorrupt: false,
          thumbPath: '',
        );

    expect(isGifAsset(mk('cat.gif', 'image/gif')), isTrue);
    expect(isGifAsset(mk('CAT.GIF', 'application/octet-stream')), isTrue);
    expect(isGifAsset(mk('anim', 'image/gif')), isTrue);
    expect(isGifAsset(mk('photo.jpg', 'image/jpeg')), isFalse);
  });

  test('nearestQuarterTurnRad snaps shortest path and normalizeQuarterTurns wraps 0..3', () {
    const halfPi = math.pi / 2;
    expect(nearestQuarterTurnRad(0.2), closeTo(0.0, 1e-6));
    expect(nearestQuarterTurnRad(1.1), closeTo(halfPi, 1e-6));
    expect(nearestQuarterTurnRad(-1.1), closeTo(-halfPi, 1e-6));
    expect(nearestQuarterTurnRad(-0.2), closeTo(0.0, 1e-6));
    expect(nearestQuarterTurnRad(math.pi - 0.1), closeTo(math.pi, 1e-6));
    expect(nearestQuarterTurnRad(-math.pi + 0.1), closeTo(-math.pi, 1e-6));

    expect(normalizeQuarterTurns(0.0), 0);
    expect(normalizeQuarterTurns(halfPi), 1);
    expect(normalizeQuarterTurns(math.pi), 2);
    expect(normalizeQuarterTurns(-halfPi), 3);
    expect(normalizeQuarterTurns(2 * math.pi), 0);
  });

  test('shouldDismissOnRelease and dismissProgress behave consistently', () {
    expect(shouldDismissOnRelease(offsetY: 80, velocityY: 200), isFalse);
    expect(shouldDismissOnRelease(offsetY: -200, velocityY: -900), isFalse);
    expect(shouldDismissOnRelease(offsetY: 160, velocityY: 100), isTrue);
    expect(shouldDismissOnRelease(offsetY: 30, velocityY: 850), isTrue);

    expect(dismissProgress(-50), 0.0);
    expect(dismissProgress(180), closeTo(0.5, 1e-6));
    expect(dismissProgress(900), 1.0);
  });

  test('rotationFitScale stays continuous across 45 deg and fits 90 deg portrait', () {
    const deg = math.pi / 180.0;
    // 400x900 phone screen displaying a 900x2000 portrait screenshot
    final s0 = rotationFitScale(
      viewW: 400,
      viewH: 900,
      imageW: 900,
      imageH: 2000,
      angleRad: 0,
    );
    expect(s0, closeTo(1.0, 1e-6));

    final s44 = rotationFitScale(
      viewW: 400,
      viewH: 900,
      imageW: 900,
      imageH: 2000,
      angleRad: 44 * deg,
    );
    final s45 = rotationFitScale(
      viewW: 400,
      viewH: 900,
      imageW: 900,
      imageH: 2000,
      angleRad: 45 * deg,
    );
    final s46 = rotationFitScale(
      viewW: 400,
      viewH: 900,
      imageW: 900,
      imageH: 2000,
      angleRad: 46 * deg,
    );
    expect((s45 - s44).abs(), lessThan(0.02));
    expect((s46 - s45).abs(), lessThan(0.02));

    final s90 = rotationFitScale(
      viewW: 400,
      viewH: 900,
      imageW: 900,
      imageH: 2000,
      angleRad: 90 * deg,
    );
    // At 90 deg the 888.89px-tall fit image must fit inside 400px width -> 400 / 888.89 = 0.45
    expect(s90, closeTo(400.0 / (2000.0 * (400.0 / 900.0)), 1e-4));

    expect(
      rotationFitScale(viewW: 0, viewH: 900, imageW: 100, imageH: 100, angleRad: 1.0),
      1.0,
    );
  });

  test('groupAssetsByDate groups Day, Month, and Flat using string prefixes', () {
    rust.FrbAsset mk(int id, String dk) => rust.FrbAsset(
          id: id,
          path: '/tmp/$id.jpg',
          filename: '$id.jpg',
          isVideo: false,
          mimeType: 'image/jpeg',
          sizeBytes: BigInt.from(128),
          mtimeMs: 0,
          dateKey: dk,
          sha256: '',
          isFavorite: false,
          isCorrupt: false,
          thumbPath: '',
        );

    final assets = [
      mk(1, '2026-12-25'),
      mk(2, '2026-12-25'),
      mk(3, '2026-12-24'),
      mk(4, '2026-11-10'),
    ];
    expect(groupAssetsByDate(const [], groupMode: 0), isEmpty);

    final day = groupAssetsByDate(assets, groupMode: 0);
    expect(day.length, 3);
    expect(day[0].majorTitle, 'December 2026');
    expect(day[1].majorTitle, isNull);
    expect(day[2].majorTitle, 'November 2026');

    final month = groupAssetsByDate(assets, groupMode: 1);
    expect(month.length, 2);
    expect(month[0].items.length, 3);
    expect(month[1].items.length, 1);

    final flat = groupAssetsByDate(assets, groupMode: 2);
    expect(flat.length, 1);
    expect(flat[0].items.length, 4);
  });

  test('LumenTheme.schemeFromTones maps tonal roles and AMOLED surfaces', () {
    int p(int t) => 0xFF000000 | (t << 16) | 0x2244;
    final light = LumenTheme.schemeFromTones(
      primary: p,
      secondary: p,
      tertiary: p,
      neutral: p,
      neutralVariant: p,
      brightness: Brightness.light,
    );
    expect(light.brightness, Brightness.light);
    expect(light.primary.toARGB32(), p(40));

    final amoled = LumenTheme.schemeFromTones(
      primary: p,
      secondary: p,
      tertiary: p,
      neutral: p,
      neutralVariant: p,
      brightness: Brightness.dark,
      isAmoled: true,
    );
    expect(amoled.brightness, Brightness.dark);
    expect(amoled.primary.toARGB32(), p(80));
    expect(amoled.surface.toARGB32(), 0xFF000000);
  });

  test('computeFocalZoom anchors center and clamps edges to viewport bounds', () {
    final center = computeFocalZoom(
      focalX: 200,
      focalY: 400,
      viewW: 400,
      viewH: 800,
      targetScale: 2.5,
    );
    expect(center.scale, closeTo(2.5, 1e-6));
    expect(center.tx, closeTo(-300.0, 1e-6));
    expect(center.ty, closeTo(-600.0, 1e-6));

    final topLeft = computeFocalZoom(
      focalX: 0,
      focalY: 0,
      viewW: 400,
      viewH: 800,
      targetScale: 2.5,
    );
    expect(topLeft.tx, 0.0);
    expect(topLeft.ty, 0.0);

    final bottomRight = computeFocalZoom(
      focalX: 400,
      focalY: 800,
      viewW: 400,
      viewH: 800,
      targetScale: 2.5,
    );
    expect(bottomRight.tx, closeTo(-600.0, 1e-6));
    expect(bottomRight.ty, closeTo(-1200.0, 1e-6));

    final clamped = computeFocalZoom(
      focalX: 100,
      focalY: 100,
      viewW: 400,
      viewH: 800,
      targetScale: 20.0,
    );
    expect(clamped.scale, 8.0);

    // Already zoomed and panned: scene point under finger must stay anchored.
    final sameScale = computeFocalZoom(
      focalX: 180,
      focalY: 320,
      viewW: 400,
      viewH: 800,
      targetScale: 2.5,
      startScale: 2.5,
      startTx: -300,
      startTy: -500,
    );
    expect(sameScale.tx, closeTo(-300.0, 1e-6));
    expect(sameScale.ty, closeTo(-500.0, 1e-6));

    final sceneX = (180 - (-300)) / 2.5;
    final sceneY = (320 - (-500)) / 2.5;
    final zoomedMore = computeFocalZoom(
      focalX: 180,
      focalY: 320,
      viewW: 400,
      viewH: 800,
      targetScale: 4.0,
      startScale: 2.5,
      startTx: -300,
      startTy: -500,
    );
    expect((180 - zoomedMore.tx) / zoomedMore.scale, closeTo(sceneX, 1e-6));
    expect((320 - zoomedMore.ty) / zoomedMore.scale, closeTo(sceneY, 1e-6));
  });

  test('quickZoomScale zooms in on downward drag and clamps cleanly', () {
    expect(quickZoomScale(startScale: 1.0, deltaY: 0.0), closeTo(1.0, 1e-6));
    expect(quickZoomScale(startScale: 1.0, deltaY: 220.0), closeTo(math.e, 1e-4));
    expect(quickZoomScale(startScale: 4.0, deltaY: -220.0), closeTo(4.0 / math.e, 1e-4));
    expect(quickZoomScale(startScale: 1.0, deltaY: -500.0), 1.0);
    expect(quickZoomScale(startScale: 4.0, deltaY: 1000.0), 8.0);
  });

  test('shouldShowOnboardingOnInit skips existing libraries and shows on fresh install', () {
    expect(
      shouldShowOnboardingOnInit(
        prefCompleted: null,
        hasWatchedDirs: false,
        totalAssets: 0,
      ),
      isTrue,
    );
    expect(
      shouldShowOnboardingOnInit(
        prefCompleted: true,
        hasWatchedDirs: false,
        totalAssets: 0,
      ),
      isFalse,
    );
    expect(
      shouldShowOnboardingOnInit(
        prefCompleted: null,
        hasWatchedDirs: true,
        totalAssets: 0,
      ),
      isFalse,
    );
    expect(
      shouldShowOnboardingOnInit(
        prefCompleted: null,
        hasWatchedDirs: false,
        totalAssets: 42,
      ),
      isFalse,
    );
  });

  test('computeMaxGridColumns and computeZoomedColumnCount clamp properly', () {
    expect(computeMaxGridColumns(390, isCompact: true), 6);
    expect(computeMaxGridColumns(520, isCompact: false), 7);
    expect(computeMaxGridColumns(1200, isCompact: false), 12);
    expect(computeMaxGridColumns(100, isCompact: false), 2);

    expect(
      computeZoomedColumnCount(startCols: 4, scale: 2.0, minCols: 2, maxCols: 6),
      2,
    );
    expect(
      computeZoomedColumnCount(startCols: 4, scale: 0.5, minCols: 2, maxCols: 6),
      6,
    );
    expect(
      computeZoomedColumnCount(startCols: 4, scale: 1.0, minCols: 2, maxCols: 6),
      4,
    );
    expect(
      computeZoomedColumnCount(startCols: 4, scale: 0.0, minCols: 2, maxCols: 6),
      4,
    );
  });

  test('LumenState multi-selection toggle, range, all, clear, and back', () {
    rust.FrbAsset mk(int id) => rust.FrbAsset(
          id: id,
          path: '/tmp/$id.jpg',
          filename: '$id.jpg',
          isVideo: false,
          mimeType: 'image/jpeg',
          sizeBytes: BigInt.from(100),
          mtimeMs: 0,
          dateKey: '2026-12-26',
          sha256: '',
          isFavorite: false,
          isCorrupt: false,
          thumbPath: '',
        );

    final state = LumenState(platform: PlatformBridge());
    final assets = [mk(10), mk(20), mk(30), mk(40), mk(50)];

    expect(state.isSelectionMode, isFalse);
    state.toggleAssetSelection(20);
    expect(state.isSelectionMode, isTrue);
    expect(state.selectedAssetIds, {20});

    // Forward Shift-range from anchor 20 to index 3 (40)
    state.selectAssetRange(assets, 3);
    expect(state.selectedAssetIds, {20, 30, 40});

    // Reverse Shift-range from anchor 20 to index 0 (10)
    state.selectAssetRange(assets, 0);
    expect(state.selectedAssetIds, {10, 20, 30, 40});

    // Select all and clear via handleBack
    state.selectAllAssets(assets);
    expect(state.selectedAssetIds, {10, 20, 30, 40, 50});
    expect(state.handleBack(), isTrue);
    expect(state.isSelectionMode, isFalse);
  });

  testWidgets('SelectionActionBar renders count and fires actions', (tester) async {
    var cleared = false;
    var selectAll = false;
    var shared = false;
    var deleted = false;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SelectionActionBar(
            selectedCount: 3,
            totalCount: 10,
            onClear: () => cleared = true,
            onSelectAll: () => selectAll = true,
            onShare: () => shared = true,
            onDelete: () => deleted = true,
          ),
        ),
      ),
    );

    expect(find.text('3 selected'), findsOneWidget);
    expect(find.text('All'), findsOneWidget);

    await tester.tap(find.byTooltip('Clear selection (Esc)'));
    await tester.tap(find.text('All'));
    await tester.tap(find.byTooltip('Share selected'));
    await tester.tap(find.byTooltip('Move selected to Trash (Delete)'));

    expect(cleared, isTrue);
    expect(selectAll, isTrue);
    expect(shared, isTrue);
    expect(deleted, isTrue);
  });

  test('LumenState patches searchHit thumbs and prunes deleted paths across all lists', () {
    rust.FrbAsset mk(int id) => rust.FrbAsset(
          id: id,
          path: '/tmp/$id.jpg',
          filename: '$id.jpg',
          isVideo: false,
          mimeType: 'image/jpeg',
          sizeBytes: BigInt.from(100),
          mtimeMs: 0,
          dateKey: '2026-12-26',
          sha256: '',
          isFavorite: false,
          isCorrupt: false,
          thumbPath: '',
        );

    final a1 = mk(1);
    final a2 = mk(2);
    final state = LumenState(platform: PlatformBridge())
      ..timelineAssets = [a1, a2]
      ..personAssets = [a1, a2]
      ..collectionAssets = [a1, a2]
      ..searchHits = [
        rust.FrbSearchHit(asset: a1, semanticScore: 0.42, channels: 'SEM'),
        rust.FrbSearchHit(asset: a2, semanticScore: 0.31, channels: 'META'),
      ]
      ..duplicates = [
        rust.FrbDuplicateEntry(
          groupIndex: 0,
          groupLabel: 'Group 1',
          detail: 'Exact',
          isKeeper: true,
          asset: a1,
        ),
        rust.FrbDuplicateEntry(
          groupIndex: 0,
          groupLabel: 'Group 1',
          detail: 'Exact',
          isKeeper: false,
          asset: a2,
        ),
      ];
    state.toggleAssetSelection(1);

    // Search thumbnail updates must propagate cleanly preserving score & channels.
    expect(state.applyThumbUpdateForTest(1, '/cache/1_256.jpg'), isTrue);
    expect(state.searchHits[0].asset.thumbPath, '/cache/1_256.jpg');
    expect(state.searchHits[0].semanticScore, 0.42);
    expect(state.searchHits[0].channels, 'SEM');
    expect(state.personAssets[0].thumbPath, '/cache/1_256.jpg');
    expect(state.collectionAssets[0].thumbPath, '/cache/1_256.jpg');
    expect(state.applyThumbUpdateForTest(1, '/cache/1_256.jpg'), isFalse);

    // Removing deleted paths must prune every cached list and selection set.
    state.removePathsFromCachedLists({'/tmp/1.jpg'});
    expect(state.timelineAssets.map((a) => a.id), [2]);
    expect(state.personAssets.map((a) => a.id), [2]);
    expect(state.collectionAssets.map((a) => a.id), [2]);
    expect(state.searchHits.map((h) => h.asset.id), [2]);
    expect(state.duplicates.map((d) => d.asset.id), [2]);
    expect(state.selectedAssetIds, isEmpty);
  });

  test('LumenState person selection toggle, clear, and handleBack', () {
    final state = LumenState(platform: PlatformBridge());
    expect(state.isPersonSelectionMode, isFalse);

    state.togglePersonSelection('p-1');
    state.togglePersonSelection('p-2');
    expect(state.isPersonSelectionMode, isTrue);
    expect(state.selectedPersonIds, {'p-1', 'p-2'});

    state.togglePersonSelection('p-1');
    expect(state.selectedPersonIds, {'p-2'});

    expect(state.handleBack(), isTrue);
    expect(state.isPersonSelectionMode, isFalse);
  });

  test('LumenState selection anchor handles empty Shift-range and deselect cleanly', () {
    rust.FrbAsset mk(int id) => rust.FrbAsset(
          id: id,
          path: '/tmp/$id.jpg',
          filename: '$id.jpg',
          isVideo: false,
          mimeType: 'image/jpeg',
          sizeBytes: BigInt.from(100),
          mtimeMs: 0,
          dateKey: '2026-12-26',
          sha256: '',
          isFavorite: false,
          isCorrupt: false,
          thumbPath: '',
        );

    final state = LumenState(platform: PlatformBridge());
    final assets = [mk(1), mk(2), mk(3), mk(4)];

    // Starting Shift-range with no anchor selects target and sets anchor there.
    state.selectAssetRange(assets, 1);
    expect(state.selectedAssetIds, {2});
    state.selectAssetRange(assets, 3);
    expect(state.selectedAssetIds, {2, 3, 4});

    // Deselecting the anchor clears the anchor rather than leaving a removed ID anchored.
    state.toggleAssetSelection(2);
    expect(state.selectedAssetIds, {3, 4});
    state.selectAssetRange(assets, 0);
    expect(state.selectedAssetIds, {1, 3, 4});
  });

  test('LumenState syncs favorites, duplicate/viewer thumbs, and prunes stale selections', () {
    rust.FrbAsset mk(int id) => rust.FrbAsset(
          id: id,
          path: '/tmp/$id.jpg',
          filename: '$id.jpg',
          isVideo: false,
          mimeType: 'image/jpeg',
          sizeBytes: BigInt.from(100),
          mtimeMs: 0,
          dateKey: '2026-12-26',
          sha256: '',
          isFavorite: false,
          isCorrupt: false,
          thumbPath: '',
        );

    final a1 = mk(1);
    final a2 = mk(2);
    final state = LumenState(platform: PlatformBridge())
      ..timelineAssets = [a1, a2]
      ..personAssets = [a1]
      ..collectionAssets = [a1]
      ..viewerList = [a1, a2]
      ..viewerOpen = true
      ..viewerIndex = 1
      ..searchHits = [rust.FrbSearchHit(asset: a1, semanticScore: 0.5, channels: 'SEM')]
      ..duplicates = [
        rust.FrbDuplicateEntry(
          groupIndex: 0,
          groupLabel: 'G1',
          detail: 'Exact',
          isKeeper: true,
          asset: a1,
        ),
      ];

    // Thumb updates reach duplicates and viewerList as well.
    expect(state.applyThumbUpdateForTest(1, '/cache/1.jpg'), isTrue);
    expect(state.duplicates[0].asset.thumbPath, '/cache/1.jpg');
    expect(state.viewerList[0].thumbPath, '/cache/1.jpg');

    // Favorite updates sync across every cached list.
    state.applyFavoriteUpdateForTest(1, true);
    expect(state.personAssets[0].isFavorite, isTrue);
    expect(state.collectionAssets[0].isFavorite, isTrue);
    expect(state.searchHits[0].asset.isFavorite, isTrue);
    expect(state.duplicates[0].asset.isFavorite, isTrue);
    expect(state.viewerList[0].isFavorite, isTrue);

    // Deleting active viewer asset clamps viewerIndex and closes if empty.
    state.removePathsFromCachedLists({'/tmp/2.jpg'});
    expect(state.viewerList.map((a) => a.id), [1]);
    expect(state.viewerIndex, 0);
    expect(state.viewerOpen, isTrue);

    // Pruning selections drops stale IDs no longer in the active tab list.
    state.toggleAssetSelection(999);
    state.pruneSelectionsForTest();
    expect(state.selectedAssetIds, isEmpty);

    // Entering category settings resets collectionIsAlbum.
    state.setCategoriesMode(CategoriesMode.albumsGrid, isAlbum: true);
    expect(state.collectionIsAlbum, isTrue);
    state.setCategoriesMode(CategoriesMode.settings);
    expect(state.collectionIsAlbum, isFalse);
  });
}
