import 'dart:async';
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart' show Int64List;

import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../config/constants.dart';
import '../services/platform_bridge.dart';
import '../src/rust/api.dart' as rust;

enum LumenTab { timeline, search, people, albums, categories, duplicates, settings, library }

enum PeopleMode { grid, detail }

enum CategoriesMode { categoriesGrid, collectionDetail, settings, albumsGrid }

/// Returns true only on genuinely fresh installs so upgrades never interrupt
/// existing libraries with the welcome setup guide.
bool shouldShowOnboardingOnInit({
  required bool? prefCompleted,
  required bool hasWatchedDirs,
  required int totalAssets,
}) {
  if (prefCompleted == true) return false;
  if (hasWatchedDirs || totalAssets > 0) return false;
  return true;
}

class LumenState extends ChangeNotifier {
  LumenState({required this.platform});

  final PlatformBridge platform;
  StreamSubscription<rust.FrbEvent>? _eventSub;
  Timer? _thumbFlushTimer;
  final Map<int, String> _pendingThumbs = {};
  int _searchGen = 0;
  int _timelineGen = 0;
  int _refreshGen = 0;
  bool _androidSyncInFlight = false;
  bool _mergeInFlight = false;

  bool initialized = false;
  bool onboardingCompleted = true;
  bool mediaPermissionGranted = true;
  bool useDynamicColor = true;

  // Navigation
  LumenTab activeTab = LumenTab.timeline;
  PeopleMode peopleMode = PeopleMode.grid;
  CategoriesMode categoriesMode = CategoriesMode.categoriesGrid;
  bool collectionIsAlbum = false;

  // Config & Stats
  int themeMode = 0; // 0=System, 1=Dark, 2=Light, 3=AMOLED
  int activeEngineIndex = kEngineEmbeddingGemma2;
  int eg2MrlIndex = 0;
  int epPrefIndex = kEpAutoOrGpu;
  String activeFaceModel = 'face-balanced';
  bool d1VerifyEnabled = false;
  double d1Threshold = 0.30;
  int d1MaxCandidates = 40;
  int colqwenImageMaxTokens = 384;
  String activeVerifierModel = '';
  List<String> watchedDirs = [];
  String handoverUrl = '';
  String handoverSecret = '';
  bool handoverHmac = false;
  bool handoverRemoteSearch = false;
  String handoverStatus = '';
  int handoverStatusKind = 0;
  bool autoRunOnStartup = true;
  bool autoEmbedEnabled = true;
  bool autoFaceEnabled = true;
  bool autoOcrEnabled = true;
  int autoMaxPending = 0;
  String autoPausedSummary = '';

  int totalAssets = 0;
  int favoriteCount = 0;
  int duplicateCount = 0;
  int peopleCount = 0;
  int categoryCount = 0;
  int embeddedCount = 0;
  int totalEmbeddable = 0;
  int faceDone = 0;
  int faceTotal = 0;
  int ocrDone = 0;
  int ocrTotal = 0;
  String coverageText = '0 / 0 embedded';
  bool hasActiveEmbeddings = false;
  bool activeEngineInstalled = false;
  bool faceModelInstalled = false;
  bool ocrModelInstalled = false;
  bool d1ModelInstalled = false;

  // Progress & banners
  bool scanActive = false;
  bool scanStopping = false;
  String scanPhase = '';
  int scanDone = 0;
  int scanTotal = 0;
  double scanProgress = 0;
  String scanCurrentFile = '';
  bool downloadActive = false;
  double downloadProgress = 0;
  String downloadLabel = '';
  String watcherStatus = 'Watcher idle';
  String statusText = 'Ready';
  String errorBanner = '';
  String toastText = '';
  String toastActionLabel = '';
  VoidCallback? onToastAction;
  Timer? _toastTimer;
  Timer? _errorTimer;

  // Timeline
  int timelineFilter = 0; // 0=All, 1=Fav, 2=Photos, 3=Videos
  int timelineGroupMode = 0; // 0=Day, 1=Month, 2=Flat
  bool timelineGridMode = true;
  int timelineCompactCols = 4; // 2..6
  int? timelineDesktopCols; // null = auto M-equivalent until user zooms/steps
  bool timelineHasMore = false;
  bool timelineLoadingMore = false;
  List<rust.FrbAsset> timelineAssets = [];
  final Map<int, int> _timelineIndexById = {};

  // Multi-selection (shared across grids, cleared on navigation/filter changes)
  final Set<int> selectedAssetIds = {};
  int? _selectionAnchorId;
  bool get isSelectionMode => selectedAssetIds.isNotEmpty;

  // Search
  String searchQuery = '';
  bool searchFavoritesOnly = false;
  bool searchHasTextOnly = false;
  bool searchVideosOnly = false;
  bool searchGridMode = true;
  bool searchLoading = false;
  bool searchHasRun = false;
  bool searchModelMissing = false;
  bool searchVerifying = false;
  int searchVerifyDone = 0;
  int searchVerifyTotal = 0;
  int searchVerifyMatched = 0;
  BigInt _activeVerifyGen = BigInt.zero;
  BigInt _activeSearchGen = BigInt.zero;
  bool searchHasMore = false;
  bool searchLoadingMore = false;
  bool searchNextIsLowRelevance = false;
  int searchRemainingCount = 0;
  List<rust.FrbSearchHit> searchHits = [];

  bool isColQwenSearchHit(int assetId) {
    return (activeEngineIndex == kEngineColQwen35 ||
            activeEngineIndex == kEngineColQwen35Gguf ||
            activeEngineIndex == kEnginePplxEmbedV2LateGguf) &&
        searchQuery.isNotEmpty &&
        searchHits.any((h) => h.asset.id == assetId);
  }

  // People / Categories / Albums / Duplicates / Models
  List<rust.FrbPerson> people = [];
  List<rust.FrbPersonMergeSuggestion> mergeSuggestions = [];
  final Set<String> selectedPersonIds = {};
  bool get isPersonSelectionMode => selectedPersonIds.isNotEmpty;
  rust.FrbPerson? activePerson;
  List<rust.FrbAsset> personAssets = [];

  List<rust.FrbCategory> categories = [];
  List<rust.FrbAlbum> albums = [];
  String activeCollectionId = '';
  String activeCollectionName = '';
  List<rust.FrbAsset> collectionAssets = [];

  bool dupesNearMode = false;
  bool dupesLoading = false;
  int _dupesGen = 0;
  List<rust.FrbDuplicateEntry> duplicates = [];

  List<rust.FrbModelInfo> models = [];

  // Viewer
  bool viewerOpen = false;
  List<rust.FrbAsset> viewerList = [];
  int viewerIndex = 0;
  rust.FrbViewerDetail? viewerDetail;
  String viewerFeedback = '';
  bool viewerFeedbackError = false;
  Timer? _viewerFeedbackTimer;

  bool get isAndroid => platform.isAndroid;

  String get statsSummary =>
      '$totalAssets items • $favoriteCount fav • $duplicateCount dup';

  Future<void> init() async {
    try {
      final prefs = await SharedPreferences.getInstance();
      useDynamicColor = prefs.getBool('use_dynamic_color') ?? true;
      timelineCompactCols = (prefs.getInt('timeline_cols_compact') ?? 4).clamp(2, 6);
      timelineDesktopCols = prefs.getInt('timeline_cols_desktop')?.clamp(2, 12);

      final paths = await platform.getAppPaths();
      final snap = await rust.initService(
        dataDir: paths.dataDir,
        cacheDir: paths.cacheDir,
        configFile: paths.configFile,
      );
      _applyConfig(snap);

      mediaPermissionGranted = await platform.hasMediaPermission();
      platform.onMediaChanged = () {
        unawaited(_syncAndroidMediaStoreAndScan(isStartup: false));
      };

      _eventSub = rust.subscribeEvents().listen(_handleEvent);

      await refreshAll();
      final showOnboarding = shouldShowOnboardingOnInit(
        prefCompleted: prefs.getBool('onboarding_completed'),
        hasWatchedDirs: watchedDirs.isNotEmpty,
        totalAssets: totalAssets,
      );
      if (showOnboarding) {
        onboardingCompleted = false;
        initialized = true;
        notifyListeners();
        return;
      }

      if (prefs.getBool('onboarding_completed') != true) {
        await prefs.setBool('onboarding_completed', true);
      }
      onboardingCompleted = true;
      initialized = true;
      notifyListeners();

      if (isAndroid && mediaPermissionGranted) {
        unawaited(_syncAndroidMediaStoreAndScan(isStartup: true));
      } else {
        await rust.startBackgroundServices(runAutoScan: !isAndroid);
      }
    } catch (e) {
      _setError('Startup error: $e');
      onboardingCompleted = true;
      initialized = true;
      notifyListeners();
    }
  }

  void _applyConfig(rust.FrbConfigSnapshot s) {
    watchedDirs = List.of(s.watchedDirs);
    themeMode = s.themeMode;
    activeEngineIndex = s.activeEngineIndex;
    eg2MrlIndex = s.eg2MrlIndex;
    epPrefIndex = s.epPrefIndex;
    activeFaceModel = s.activeFaceModel;
    d1VerifyEnabled = s.d1VerifyEnabled;
    d1Threshold = s.d1Threshold;
    d1MaxCandidates = s.d1MaxCandidates;
    colqwenImageMaxTokens = s.colqwenImageMaxTokens;
    activeVerifierModel = s.activeVerifierModel;
    handoverUrl = s.handoverUrl;
    handoverSecret = s.handoverSecret;
    handoverHmac = s.handoverHmac;
    handoverRemoteSearch = s.handoverRemoteSearch;
    autoRunOnStartup = s.autoScan.runOnStartup;
    autoEmbedEnabled = s.autoScan.embedEnabled;
    autoFaceEnabled = s.autoScan.faceEnabled;
    autoOcrEnabled = s.autoScan.ocrEnabled;
    autoMaxPending = s.autoScan.maxAutoPending;
    autoPausedSummary = s.autoPausedSummary;
  }

  void _handleEvent(rust.FrbEvent event) {
    switch (event) {
      case rust.FrbEvent_StatsChanged(:final field0):
        _applyStats(field0);
        notifyListeners();
      case rust.FrbEvent_ThumbReady(:final assetId, :final path):
        _pendingThumbs[assetId] = path;
        _thumbFlushTimer ??= Timer(const Duration(milliseconds: 40), _flushThumbs);
      case rust.FrbEvent_ScanProgress(:final field0):
        if (!field0.active || !scanActive) {
          scanStopping = false;
        }
        scanActive = field0.active;
        scanPhase = field0.phase;
        scanDone = field0.done;
        scanTotal = field0.total;
        scanProgress = field0.progress;
        scanCurrentFile = field0.currentFile;
        notifyListeners();
      case rust.FrbEvent_DownloadProgress(:final field0):
        downloadActive = field0.active;
        downloadProgress = field0.progress;
        downloadLabel = field0.label;
        notifyListeners();
      case rust.FrbEvent_WatcherStatus(:final field0):
        watcherStatus = field0;
        notifyListeners();
      case rust.FrbEvent_Status(:final field0):
        statusText = field0;
        notifyListeners();
      case rust.FrbEvent_Toast(:final field0):
        _setToast(field0);
        statusText = field0;
        notifyListeners();
      case rust.FrbEvent_Error(:final field0):
        _setError(field0);
        statusText = field0;
        notifyListeners();
      case rust.FrbEvent_AutoPausedChanged(:final field0):
        autoPausedSummary = field0;
        notifyListeners();
      case rust.FrbEvent_HandoverStatus(:final field0):
        handoverStatus = field0.message;
        handoverStatusKind = field0.kind;
        notifyListeners();
      case rust.FrbEvent_RefreshNeeded(:final field0):
        unawaited(_refreshScope(field0));
      case rust.FrbEvent_SearchVerifyProgress(:final field0):
        if (field0.verifyGen == _activeVerifyGen) {
          searchVerifying = field0.active;
          searchVerifyDone = field0.done;
          searchVerifyTotal = field0.total;
          searchVerifyMatched = field0.matched;
          if (!field0.active) {
            statusText = 'Verified ${field0.done}/${field0.total} • ${field0.matched} match(es)';
          }
          notifyListeners();
        }
      case rust.FrbEvent_SearchVerifyHit(:final verifyGen, :final hit):
        if (verifyGen == _activeVerifyGen) {
          searchHits = [...searchHits, hit];
          notifyListeners();
        }
    }
  }

  void _applyStats(rust.FrbLibraryStats s) {
    totalAssets = s.totalAssets.toInt();
    favoriteCount = s.favorites.toInt();
    duplicateCount = s.duplicateGroups.toInt();
    peopleCount = s.peopleCount.toInt();
    categoryCount = s.categoryCount.toInt();
    embeddedCount = s.embeddedCount.toInt();
    totalEmbeddable = s.totalEmbeddable.toInt();
    faceDone = s.faceDone.toInt();
    faceTotal = s.faceTotal.toInt();
    ocrDone = s.ocrDone.toInt();
    ocrTotal = s.ocrTotal.toInt();
    coverageText = s.coverageText;
    hasActiveEmbeddings = s.hasActiveEmbeddings;
    activeEngineInstalled = s.activeEngineInstalled;
    faceModelInstalled = s.faceModelInstalled;
    ocrModelInstalled = s.ocrModelInstalled;
    d1ModelInstalled = s.d1ModelInstalled;
    autoPausedSummary = s.autoPausedSummary;
  }

  void _flushThumbs() {
    _thumbFlushTimer = null;
    if (_pendingThumbs.isEmpty) return;
    var changed = false;
    final updates = Map<int, String>.of(_pendingThumbs);
    _pendingThumbs.clear();
    for (final entry in updates.entries) {
      if (_applyThumbUpdate(entry.key, entry.value)) changed = true;
    }
    if (changed) notifyListeners();
  }

  @visibleForTesting
  bool applyThumbUpdateForTest(int assetId, String thumbPath) =>
      _applyThumbUpdate(assetId, thumbPath);

  bool _applyThumbUpdate(int assetId, String thumbPath) {
    var changed = false;
    final idx = _timelineIndexById[assetId];
    if (idx != null && idx < timelineAssets.length) {
      final a = timelineAssets[idx];
      if (a.thumbPath != thumbPath) {
        timelineAssets[idx] = _copyAssetThumb(a, thumbPath);
        changed = true;
      }
    }
    if (_patchListThumb(personAssets, assetId, thumbPath)) changed = true;
    if (_patchListThumb(collectionAssets, assetId, thumbPath)) changed = true;
    if (_patchSearchHitThumbs(assetId, thumbPath)) changed = true;
    if (_patchDuplicateThumbs(assetId, thumbPath)) changed = true;
    if (_patchListThumb(viewerList, assetId, thumbPath)) changed = true;
    return changed;
  }

  bool _patchDuplicateThumbs(int id, String path) {
    var changed = false;
    for (var i = 0; i < duplicates.length; i++) {
      final d = duplicates[i];
      if (d.asset.id == id && d.asset.thumbPath != path) {
        duplicates[i] = rust.FrbDuplicateEntry(
          groupIndex: d.groupIndex,
          groupLabel: d.groupLabel,
          asset: _copyAssetThumb(d.asset, path),
          detail: d.detail,
          isKeeper: d.isKeeper,
        );
        changed = true;
      }
    }
    return changed;
  }

  bool _patchSearchHitThumbs(int id, String path) {
    var changed = false;
    for (var i = 0; i < searchHits.length; i++) {
      final h = searchHits[i];
      if (h.asset.id == id && h.asset.thumbPath != path) {
        searchHits[i] = rust.FrbSearchHit(
          asset: _copyAssetThumb(h.asset, path),
          semanticScore: h.semanticScore,
          channels: h.channels,
        );
        changed = true;
      }
    }
    return changed;
  }

  @visibleForTesting
  void removePathsFromCachedLists(Set<String> paths) {
    if (paths.isEmpty) return;
    final removedIds = <int>{};
    for (final a in timelineAssets) {
      if (paths.contains(a.path)) removedIds.add(a.id);
    }
    for (final a in personAssets) {
      if (paths.contains(a.path)) removedIds.add(a.id);
    }
    for (final a in collectionAssets) {
      if (paths.contains(a.path)) removedIds.add(a.id);
    }
    for (final h in searchHits) {
      if (paths.contains(h.asset.path)) removedIds.add(h.asset.id);
    }
    for (final d in duplicates) {
      if (paths.contains(d.asset.path)) removedIds.add(d.asset.id);
    }

    timelineAssets.removeWhere((a) => paths.contains(a.path));
    _timelineIndexById
      ..clear()
      ..addEntries(
        List.generate(timelineAssets.length, (i) => MapEntry(timelineAssets[i].id, i)),
      );
    personAssets.removeWhere((a) => paths.contains(a.path));
    collectionAssets.removeWhere((a) => paths.contains(a.path));
    searchHits.removeWhere((h) => paths.contains(h.asset.path));
    duplicates.removeWhere((d) => paths.contains(d.asset.path));
    if (viewerList.isNotEmpty) {
      final prevLen = viewerList.length;
      viewerList.removeWhere((a) => paths.contains(a.path));
      if (viewerList.isEmpty && viewerOpen) {
        closeViewer();
      } else if (viewerList.length != prevLen && viewerIndex >= viewerList.length) {
        viewerIndex = viewerList.length - 1;
      }
    }
    selectedAssetIds.removeAll(removedIds);
    if (_selectionAnchorId != null && removedIds.contains(_selectionAnchorId)) {
      _selectionAnchorId = null;
    }
  }

  void _syncActivePersonFromList() {
    final cur = activePerson;
    if (cur == null) return;
    final updated = people.where((p) => p.id == cur.id).firstOrNull;
    if (updated != null) {
      activePerson = updated;
    } else if (peopleMode == PeopleMode.detail) {
      peopleMode = PeopleMode.grid;
      activePerson = null;
      personAssets = [];
      clearSelection(notify: false);
    }
  }

  void _pruneSelections() {
    if (selectedPersonIds.isNotEmpty) {
      final validPeople = people.map((p) => p.id).toSet();
      selectedPersonIds.removeWhere((id) => !validPeople.contains(id));
    }
    if (selectedAssetIds.isEmpty && _selectionAnchorId == null) return;
    final Iterable<int> validIds;
    if (activeTab == LumenTab.search) {
      validIds = searchHits.map((h) => h.asset.id);
    } else if (activeTab == LumenTab.people && peopleMode == PeopleMode.detail) {
      validIds = personAssets.map((a) => a.id);
    } else if ((activeTab == LumenTab.categories || activeTab == LumenTab.albums) &&
        categoriesMode == CategoriesMode.collectionDetail) {
      validIds = collectionAssets.map((a) => a.id);
    } else {
      validIds = timelineAssets.map((a) => a.id);
    }
    final validSet = validIds.toSet();
    selectedAssetIds.removeWhere((id) => !validSet.contains(id));
    if (_selectionAnchorId != null && !validSet.contains(_selectionAnchorId)) {
      _selectionAnchorId = null;
    }
  }

  @visibleForTesting
  void pruneSelectionsForTest() => _pruneSelections();

  @visibleForTesting
  void applyFavoriteUpdateForTest(int assetId, bool next) {
    final idx = _timelineIndexById[assetId];
    if (idx != null && idx < timelineAssets.length) {
      timelineAssets[idx] = _copyAssetFav(timelineAssets[idx], next);
    }
    _patchListFav(personAssets, assetId, next);
    _patchListFav(collectionAssets, assetId, next);
    for (var i = 0; i < searchHits.length; i++) {
      final h = searchHits[i];
      if (h.asset.id == assetId && h.asset.isFavorite != next) {
        searchHits[i] = rust.FrbSearchHit(
          asset: _copyAssetFav(h.asset, next),
          semanticScore: h.semanticScore,
          channels: h.channels,
        );
      }
    }
    for (var i = 0; i < duplicates.length; i++) {
      final d = duplicates[i];
      if (d.asset.id == assetId && d.asset.isFavorite != next) {
        duplicates[i] = rust.FrbDuplicateEntry(
          groupIndex: d.groupIndex,
          groupLabel: d.groupLabel,
          asset: _copyAssetFav(d.asset, next),
          detail: d.detail,
          isKeeper: d.isKeeper,
        );
      }
    }
    _patchListFav(viewerList, assetId, next);
  }

  bool _patchListFav(List<rust.FrbAsset> list, int id, bool isFavorite) {
    for (var i = 0; i < list.length; i++) {
      if (list[i].id == id && list[i].isFavorite != isFavorite) {
        list[i] = _copyAssetFav(list[i], isFavorite);
        return true;
      }
    }
    return false;
  }

  bool _patchListThumb(List<rust.FrbAsset> list, int id, String path) {
    for (var i = 0; i < list.length; i++) {
      if (list[i].id == id && list[i].thumbPath != path) {
        list[i] = _copyAssetThumb(list[i], path);
        return true;
      }
    }
    return false;
  }

  rust.FrbAsset _copyAssetThumb(rust.FrbAsset a, String thumbPath) {
    return rust.FrbAsset(
      id: a.id,
      path: a.path,
      filename: a.filename,
      isVideo: a.isVideo,
      mimeType: a.mimeType,
      sizeBytes: a.sizeBytes,
      mtimeMs: a.mtimeMs,
      capturedAt: a.capturedAt,
      dateKey: a.dateKey,
      width: a.width,
      height: a.height,
      durationMs: a.durationMs,
      orientation: a.orientation,
      sha256: a.sha256,
      isFavorite: a.isFavorite,
      isCorrupt: a.isCorrupt,
      thumbPath: thumbPath,
    );
  }

  rust.FrbAsset _copyAssetFav(rust.FrbAsset a, bool isFavorite) {
    return rust.FrbAsset(
      id: a.id,
      path: a.path,
      filename: a.filename,
      isVideo: a.isVideo,
      mimeType: a.mimeType,
      sizeBytes: a.sizeBytes,
      mtimeMs: a.mtimeMs,
      capturedAt: a.capturedAt,
      dateKey: a.dateKey,
      width: a.width,
      height: a.height,
      durationMs: a.durationMs,
      orientation: a.orientation,
      sha256: a.sha256,
      isFavorite: isFavorite,
      isCorrupt: a.isCorrupt,
      thumbPath: a.thumbPath,
    );
  }

  Future<void> _refreshScope(rust.FrbRefreshScope scope) async {
    switch (scope) {
      case rust.FrbRefreshScope.all:
        await refreshAll();
      case rust.FrbRefreshScope.timeline:
        await refreshTimeline();
        _pruneSelections();
      case rust.FrbRefreshScope.people:
        final results = await Future.wait([
          rust.listPeople(),
          rust.listMergeSuggestions(),
        ]);
        people = results[0] as List<rust.FrbPerson>;
        mergeSuggestions = results[1] as List<rust.FrbPersonMergeSuggestion>;
        _syncActivePersonFromList();
        _pruneSelections();
        notifyListeners();
      case rust.FrbRefreshScope.categories:
        categories = await rust.listCategories();
        notifyListeners();
      case rust.FrbRefreshScope.albums:
        albums = await rust.listAlbums();
        notifyListeners();
      case rust.FrbRefreshScope.duplicates:
        if (activeTab == LumenTab.duplicates || !dupesNearMode) {
          final gen = ++_dupesGen;
          final list = await rust.listDuplicates(nearMode: dupesNearMode);
          if (gen == _dupesGen) {
            duplicates = list;
            dupesLoading = false;
            notifyListeners();
          }
        }
      case rust.FrbRefreshScope.models:
        models = await rust.listModels();
        notifyListeners();
    }
  }

  Future<void> refreshAll() async {
    final gen = ++_refreshGen;
    final personId = activePerson?.id;
    final colId = activeCollectionId;
    final colIsAlbum = collectionIsAlbum;
    await Future.wait([
      rust.getLibraryStats().then((v) {
        if (gen == _refreshGen) _applyStats(v);
      }),
      refreshTimeline(notify: false),
      rust.listPeople().then((v) {
        if (gen == _refreshGen) people = v;
      }),
      rust.listMergeSuggestions().then((v) {
        if (gen == _refreshGen) mergeSuggestions = v;
      }),
      rust.listCategories().then((v) {
        if (gen == _refreshGen) categories = v;
      }),
      rust.listAlbums().then((v) {
        if (gen == _refreshGen) albums = v;
      }),
      if (activeTab == LumenTab.duplicates || !dupesNearMode)
        rust.listDuplicates(nearMode: dupesNearMode).then((v) {
          if (gen == _refreshGen) duplicates = v;
        }),
      rust.listModels().then((v) {
        if (gen == _refreshGen) models = v;
      }),
      if (personId != null)
        rust.listPersonAssets(personId: personId).then((v) {
          if (gen == _refreshGen && activePerson?.id == personId) {
            personAssets = v;
          }
        }),
      if (colId.isNotEmpty)
        rust.listCollectionAssets(id: colId, isAlbum: colIsAlbum).then((v) {
          if (gen == _refreshGen &&
              activeCollectionId == colId &&
              collectionIsAlbum == colIsAlbum) {
            collectionAssets = v;
          }
        }),
    ]);
    if (gen != _refreshGen) return;
    _syncActivePersonFromList();
    if (viewerOpen && viewerList.isNotEmpty && timelineFilter == 0) {
      final validTimelineIds = timelineAssets.map((a) => a.id).toSet();
      if (timelineAssets.length >= totalAssets) {
        viewerList.removeWhere((a) => !validTimelineIds.contains(a.id));
        if (viewerList.isEmpty) {
          closeViewer();
        } else if (viewerIndex >= viewerList.length) {
          viewerIndex = viewerList.length - 1;
        }
      }
    }
    _pruneSelections();
    notifyListeners();
  }

  Future<void> refreshTimeline({bool notify = true}) async {
    final gen = ++_timelineGen;
    final filter = timelineFilter;
    final pageLimit = timelineAssets.length > kTimelinePageSize
        ? timelineAssets.length
        : kTimelinePageSize;
    timelineLoadingMore = false;
    final page = await rust.listTimeline(
      filter: filter,
      limit: pageLimit,
      offset: 0,
    );
    if (gen != _timelineGen) return;
    timelineAssets = page;
    timelineHasMore = page.length >= pageLimit;
    _timelineIndexById
      ..clear()
      ..addEntries(
        List.generate(page.length, (i) => MapEntry(page[i].id, i)),
      );
    if (notify) notifyListeners();
  }

  void requestThumbsFor(List<rust.FrbAsset> assets) {
    final missing = assets
        .where((a) => a.thumbPath.isEmpty)
        .map(
          (a) => rust.FrbThumbRequest(
            assetId: a.id,
            path: a.path,
            sha256: a.sha256,
            sizeBytes: a.sizeBytes,
            mtimeMs: a.mtimeMs,
            isVideo: a.isVideo,
            orientation: a.orientation,
            maxEdge: kGridThumbEdge,
          ),
        )
        .toList();
    if (missing.isNotEmpty) {
      unawaited(rust.requestVisibleThumbs(requests: missing));
    }
  }

  Future<void> requestAndroidMediaPermission() async {
    final granted = await platform.requestMediaPermission();
    mediaPermissionGranted = granted;
    if (granted) {
      _setToast('Loading your gallery...', autoDismiss: false);
      notifyListeners();
      await _syncAndroidMediaStoreAndScan(isStartup: false);
      if (toastText == 'Loading your gallery...') {
        _setToast('');
      }
      notifyListeners();
    } else {
      _setToast('Enable Photos & Videos permission to load your gallery.');
      notifyListeners();
    }
  }

  Future<void> syncPermissionOnResume() async {
    if (!isAndroid || !initialized) return;
    final granted = await platform.hasMediaPermission();
    if (granted && !mediaPermissionGranted) {
      mediaPermissionGranted = true;
      _setToast('Loading your gallery...', autoDismiss: false);
      notifyListeners();
      await _syncAndroidMediaStoreAndScan(isStartup: false);
      if (toastText == 'Loading your gallery...') {
        _setToast('');
      }
      notifyListeners();
    } else if (granted != mediaPermissionGranted) {
      mediaPermissionGranted = granted;
      notifyListeners();
    }
  }

  Future<void> _syncAndroidMediaStoreAndScan({required bool isStartup}) async {
    if (_androidSyncInFlight) return;
    _androidSyncInFlight = true;
    try {
      if (isStartup && watchedDirs.isEmpty) {
        final dirs = await platform.getPublicMediaDirs();
        if (dirs.isNotEmpty) {
          watchedDirs = await rust.addWatchedDirs(dirs: dirs, triggerScan: false);
        }
      }
      final entries = await platform.queryMediaStoreAssets();
      if (entries == null) {
        // Another MediaStore query is already in flight; skip fallback scan.
        return;
      }
      if (entries.isNotEmpty) {
        final perms = await platform.getMediaPermissionFlags();
        final changed = await rust.ingestMediastoreEntries(
          entries: entries,
          pruneImages: perms.images,
          pruneVideos: perms.videos,
        );
        if (changed > 0) {
          await refreshAll();
        }
      } else if (!isStartup) {
        await rust.runScanAll(isStartup: false);
      }
    } finally {
      _androidSyncInFlight = false;
    }
  }

  void _setToast(
    String msg, {
    String actionLabel = '',
    VoidCallback? onAction,
    bool autoDismiss = true,
  }) {
    _toastTimer?.cancel();
    _toastTimer = null;
    toastText = msg;
    toastActionLabel = actionLabel;
    onToastAction = onAction;
    if (autoDismiss && msg.isNotEmpty) {
      final dur = Duration(seconds: actionLabel.isNotEmpty ? 6 : 4);
      _toastTimer = Timer(dur, () {
        if (toastText == msg) {
          clearToast();
        }
      });
    }
  }

  void _setError(String msg, {bool autoDismiss = true}) {
    _errorTimer?.cancel();
    _errorTimer = null;
    errorBanner = msg;
    if (autoDismiss && msg.isNotEmpty) {
      _errorTimer = Timer(const Duration(seconds: 8), () {
        if (errorBanner == msg) {
          dismissError();
        }
      });
    }
  }

  void dismissError() {
    _errorTimer?.cancel();
    _errorTimer = null;
    errorBanner = '';
    notifyListeners();
  }

  void clearToast() {
    _toastTimer?.cancel();
    _toastTimer = null;
    toastText = '';
    toastActionLabel = '';
    onToastAction = null;
    notifyListeners();
  }

  void showToast(String msg, {bool autoDismiss = true}) {
    _setToast(msg, autoDismiss: autoDismiss);
    notifyListeners();
  }

  void showError(String msg, {bool autoDismiss = true}) {
    _setError(msg, autoDismiss: autoDismiss);
    notifyListeners();
  }

  void setPeopleMode(PeopleMode mode) {
    clearSelection(notify: false);
    peopleMode = mode;
    notifyListeners();
  }

  void setCategoriesMode(CategoriesMode mode, {bool? isAlbum}) {
    clearSelection(notify: false);
    if (mode == CategoriesMode.settings) {
      collectionIsAlbum = false;
    } else if (isAlbum != null) {
      collectionIsAlbum = isAlbum;
    }
    categoriesMode = mode;
    activeTab = (mode == CategoriesMode.albumsGrid ||
            (mode == CategoriesMode.collectionDetail && collectionIsAlbum))
        ? LumenTab.albums
        : LumenTab.categories;
    notifyListeners();
  }

  void toggleSearchGridMode() {
    searchGridMode = !searchGridMode;
    notifyListeners();
  }

  Future<void> renameActivePerson(rust.FrbPerson p, String name) async {
    await rust.renamePerson(personId: p.id, name: name);
    activePerson = rust.FrbPerson(
      id: p.id,
      name: name.trim().isEmpty ? 'Unnamed' : name.trim(),
      subtitle: p.subtitle,
      faceCount: p.faceCount,
      isHidden: p.isHidden,
      coverPath: p.coverPath,
    );
    notifyListeners();
  }

  Future<void> toggleActivePersonHidden(rust.FrbPerson p) async {
    await rust.setPersonHidden(personId: p.id, hidden: !p.isHidden);
    activePerson = rust.FrbPerson(
      id: p.id,
      name: p.name,
      subtitle: p.subtitle,
      faceCount: p.faceCount,
      isHidden: !p.isHidden,
      coverPath: p.coverPath,
    );
    notifyListeners();
  }

  Future<void> deleteActivePerson(rust.FrbPerson p) async {
    await rust.deletePerson(personId: p.id);
    selectedPersonIds.remove(p.id);
    peopleMode = PeopleMode.grid;
    activePerson = null;
    personAssets = [];
    notifyListeners();
  }

  void togglePersonSelection(String personId) {
    if (!selectedPersonIds.remove(personId)) {
      selectedPersonIds.add(personId);
    }
    notifyListeners();
  }

  void clearPersonSelection({bool notify = true}) {
    if (selectedPersonIds.isEmpty) return;
    selectedPersonIds.clear();
    if (notify) notifyListeners();
  }

  Future<void> mergePeople({
    required String dstId,
    required List<String> srcIds,
    String? newName,
  }) async {
    if (_mergeInFlight) return;
    final sources = srcIds.where((id) => id != dstId).toList();
    if (sources.isEmpty) return;
    _mergeInFlight = true;
    try {
      await rust.mergePeople(
        dstId: dstId,
        srcIds: sources,
        newName: newName,
      );
      clearPersonSelection(notify: false);
      final totalMerged = sources.length + 1;
      _setToast(
        'Merged $totalMerged face groups',
        actionLabel: 'Undo',
        onAction: () => unawaited(undoLastMerge()),
      );
      if (peopleMode == PeopleMode.detail && activePerson != null) {
        final refreshed = await rust.listPersonAssets(personId: dstId);
        personAssets = refreshed;
        requestThumbsFor(personAssets);
      }
      notifyListeners();
    } catch (e) {
      _setError('Merge failed: $e');
      notifyListeners();
    } finally {
      _mergeInFlight = false;
    }
  }

  Future<void> undoLastMerge() async {
    try {
      await rust.undoLastMerge();
      _setToast('Undid last merge');
      if (peopleMode == PeopleMode.detail && activePerson != null) {
        final refreshed = await rust.listPersonAssets(personId: activePerson!.id);
        personAssets = refreshed;
        requestThumbsFor(personAssets);
      }
      notifyListeners();
    } catch (e) {
      _setError('Undo failed: $e');
      notifyListeners();
    }
  }

  Future<void> excludeSelectedFromActivePerson() async {
    final p = activePerson;
    if (p == null || selectedAssetIds.isEmpty) return;
    final ids = selectedAssetIds.toList();
    try {
      final removed = await rust.excludeAssetsFromPerson(
        personId: p.id,
        assetIds: Int64List.fromList(ids),
      );
      clearSelection(notify: false);
      personAssets.removeWhere((a) => ids.contains(a.id));
      _setToast(
        removed == 1
            ? 'Removed 1 face from ${p.name}'
            : 'Removed $removed faces from ${p.name}',
      );
      notifyListeners();
    } catch (e) {
      _setError('Could not remove from person: $e');
      notifyListeners();
    }
  }

  Future<void> rejectPersonPair(String firstId, String secondId) async {
    try {
      await rust.rejectPersonPair(firstId: firstId, secondId: secondId);
      mergeSuggestions = await rust.listMergeSuggestions();
      notifyListeners();
    } catch (e) {
      _setError('Could not update suggestion: $e');
      notifyListeners();
    }
  }

  Future<void> reclusterPeople() async {
    try {
      _setToast(await rust.reclusterPeople());
    } catch (e) {
      _setError('$e');
    }
    notifyListeners();
  }

  bool _rescorePending = false;

  Future<void> rescoreCategories() async {
    if (scanActive || _rescorePending) return;
    _rescorePending = true;
    notifyListeners();
    try {
      _setToast(await rust.rescoreCategories());
    } catch (e) {
      _setError('$e');
    } finally {
      _rescorePending = false;
      notifyListeners();
    }
  }

  Future<bool> saveCustomCategory({
    String? id,
    required String name,
    required String terms,
    required double sensitivity,
    required bool isCustom,
  }) async {
    try {
      await rust.saveCustomCategory(
        id: id,
        name: name,
        terms: terms,
        sensitivity: sensitivity,
        isCustom: isCustom,
      );
      return true;
    } catch (e) {
      _setError('$e');
      notifyListeners();
      return false;
    }
  }

  // ---- Navigation & Back ----

  void navigate(LumenTab tab, {bool resetTimelineFilter = true}) {
    clearSelection(notify: false);
    clearPersonSelection(notify: false);
    if (resetTimelineFilter && tab == LumenTab.timeline && timelineFilter == 1) {
      timelineFilter = 0;
      unawaited(refreshTimeline());
    }
    if (tab == LumenTab.people) peopleMode = PeopleMode.grid;
    if (tab == LumenTab.albums) {
      collectionIsAlbum = true;
      categoriesMode = CategoriesMode.albumsGrid;
    }
    if (tab == LumenTab.categories) {
      collectionIsAlbum = false;
      categoriesMode = CategoriesMode.categoriesGrid;
    }
    if (tab == LumenTab.duplicates && dupesNearMode && duplicates.isEmpty) {
      unawaited(setDupesNearMode(true));
    }
    activeTab = tab;
    notifyListeners();
  }

  /// Returns true if Back was consumed inside the app, false if Android may exit.
  bool handleBack() {
    if (viewerOpen) {
      closeViewer();
      return true;
    }
    if (isSelectionMode) {
      clearSelection();
      return true;
    }
    if (isPersonSelectionMode) {
      clearPersonSelection();
      return true;
    }
    if (activeTab == LumenTab.people && peopleMode != PeopleMode.grid) {
      peopleMode = PeopleMode.grid;
      notifyListeners();
      return true;
    }
    if ((activeTab == LumenTab.categories || activeTab == LumenTab.albums) &&
        categoriesMode != CategoriesMode.categoriesGrid &&
        categoriesMode != CategoriesMode.albumsGrid) {
      categoriesMode = collectionIsAlbum
          ? CategoriesMode.albumsGrid
          : CategoriesMode.categoriesGrid;
      activeTab = collectionIsAlbum ? LumenTab.albums : LumenTab.categories;
      notifyListeners();
      return true;
    }
    if (activeTab == LumenTab.people ||
        activeTab == LumenTab.albums ||
        activeTab == LumenTab.categories ||
        activeTab == LumenTab.duplicates ||
        activeTab == LumenTab.settings) {
      activeTab = LumenTab.library;
      notifyListeners();
      return true;
    }
    if (activeTab == LumenTab.search || activeTab == LumenTab.library) {
      activeTab = LumenTab.timeline;
      notifyListeners();
      return true;
    }
    if (activeTab == LumenTab.timeline && timelineFilter != 0) {
      unawaited(setTimelineFilter(0));
      return true;
    }
    return false;
  }

  // ---- Timeline actions ----

  Future<void> setTimelineFilter(int filter) async {
    clearSelection(notify: false);
    timelineFilter = filter;
    timelineAssets = [];
    _timelineIndexById.clear();
    timelineHasMore = false;
    await refreshTimeline();
  }

  void setTimelineGroupMode(int mode) {
    timelineGroupMode = mode;
    notifyListeners();
  }

  void toggleTimelineGridMode() {
    timelineGridMode = !timelineGridMode;
    notifyListeners();
  }

  Future<void> setTimelineColumnCount(
    int cols, {
    required bool isCompact,
    int minCols = 2,
    int maxCols = 12,
  }) async {
    final clamped = cols.clamp(minCols, maxCols);
    if (isCompact) {
      if (timelineCompactCols == clamped) return;
      timelineCompactCols = clamped;
    } else {
      if (timelineDesktopCols == clamped) return;
      timelineDesktopCols = clamped;
    }
    notifyListeners();
    final prefs = await SharedPreferences.getInstance();
    await prefs.setInt(
      isCompact ? 'timeline_cols_compact' : 'timeline_cols_desktop',
      clamped,
    );
  }

  // ---- Multi-selection ----

  void toggleAssetSelection(int assetId, {bool setAnchor = true}) {
    final added = !selectedAssetIds.remove(assetId);
    if (added) {
      selectedAssetIds.add(assetId);
      if (setAnchor) {
        _selectionAnchorId = assetId;
      }
    } else if (_selectionAnchorId == assetId) {
      _selectionAnchorId = null;
    }
    if (selectedAssetIds.isEmpty) {
      _selectionAnchorId = null;
    }
    notifyListeners();
  }

  void selectAssetRange(List<rust.FrbAsset> list, int targetIndex) {
    if (list.isEmpty || targetIndex < 0 || targetIndex >= list.length) return;
    final anchorId = _selectionAnchorId;
    if (anchorId == null) {
      _selectionAnchorId = list[targetIndex].id;
      selectedAssetIds.add(list[targetIndex].id);
      notifyListeners();
      return;
    }
    final anchorIdx = list.indexWhere((a) => a.id == anchorId);
    if (anchorIdx < 0) {
      toggleAssetSelection(list[targetIndex].id);
      return;
    }
    final start = anchorIdx < targetIndex ? anchorIdx : targetIndex;
    final end = anchorIdx > targetIndex ? anchorIdx : targetIndex;
    for (var i = start; i <= end; i++) {
      selectedAssetIds.add(list[i].id);
    }
    notifyListeners();
  }

  void selectAllAssets(List<rust.FrbAsset> list) {
    if (list.isEmpty) return;
    for (final a in list) {
      selectedAssetIds.add(a.id);
    }
    _selectionAnchorId ??= list.first.id;
    notifyListeners();
  }

  void clearSelection({bool notify = true}) {
    if (selectedAssetIds.isEmpty && _selectionAnchorId == null) return;
    selectedAssetIds.clear();
    _selectionAnchorId = null;
    if (notify) notifyListeners();
  }

  Future<void> shareSelected(List<rust.FrbAsset> list) async {
    final paths = list
        .where((a) => selectedAssetIds.contains(a.id))
        .map((a) => a.path)
        .toList();
    if (paths.isEmpty) return;
    try {
      final msg = await platform.shareFiles(paths);
      if (msg != null && msg.isNotEmpty) {
        _setToast(msg);
        notifyListeners();
      }
    } catch (e) {
      _setError('Share failed: $e');
      notifyListeners();
    }
  }

  Future<void> trashSelected(List<rust.FrbAsset> list) async {
    final paths = list
        .where((a) => selectedAssetIds.contains(a.id))
        .map((a) => a.path)
        .toList();
    if (paths.isEmpty) return;
    try {
      final confirmed = await platform.moveManyToTrash(paths);
      if (confirmed.isEmpty) {
        _setToast('Trash canceled');
        notifyListeners();
        return;
      }
      await rust.removeAssetRecords(paths: confirmed);
      removePathsFromCachedLists(confirmed.toSet());
      clearSelection(notify: false);
      if (confirmed.length < paths.length) {
        final failed = paths.length - confirmed.length;
        _setToast(
          'Moved ${confirmed.length} of ${paths.length} items to Trash ($failed failed)',
        );
      } else {
        _setToast(
          confirmed.length == 1
              ? 'Moved 1 item to Trash'
              : 'Moved ${confirmed.length} items to Trash',
        );
      }
      notifyListeners();
    } catch (e) {
      _setError('Trash error: $e');
      notifyListeners();
    }
  }

  Future<void> loadMoreTimeline() async {
    if (timelineLoadingMore || !timelineHasMore) return;
    final gen = _timelineGen;
    final filter = timelineFilter;
    final offset = timelineAssets.length;
    timelineLoadingMore = true;
    try {
      final page = await rust.listTimeline(
        filter: filter,
        limit: kTimelinePageSize,
        offset: offset,
      );
      if (gen != _timelineGen) return;
      for (final asset in page) {
        if (!_timelineIndexById.containsKey(asset.id)) {
          _timelineIndexById[asset.id] = timelineAssets.length;
          timelineAssets.add(asset);
        }
      }
      timelineHasMore = page.length >= kTimelinePageSize;
      notifyListeners();
    } finally {
      if (gen == _timelineGen) {
        timelineLoadingMore = false;
      }
    }
  }

  // ---- Search ----

  Future<void> runSearch(String query) async {
    clearSelection(notify: false);
    final gen = ++_searchGen;
    searchQuery = query.trim();
    searchLoading = true;
    searchHasRun = true;
    searchVerifying = false;
    searchVerifyDone = 0;
    searchVerifyTotal = 0;
    searchVerifyMatched = 0;
    _activeVerifyGen = BigInt.zero;
    _activeSearchGen = BigInt.zero;
    searchHasMore = false;
    searchLoadingMore = false;
    searchNextIsLowRelevance = false;
    searchRemainingCount = 0;
    notifyListeners();
    try {
      final resp = await rust.searchHybrid(
        query: searchQuery,
        favoritesOnly: searchFavoritesOnly,
        hasTextOnly: searchHasTextOnly,
        videosOnly: searchVideosOnly,
      );
      if (gen != _searchGen) return;
      searchHits = List.of(resp.hits);
      searchModelMissing = resp.searchModelMissing;
      statusText = resp.statusMessage;
      _activeSearchGen = resp.searchGen;
      searchHasMore = resp.hasMore;
      searchNextIsLowRelevance = resp.nextIsLowRelevance;
      searchRemainingCount = resp.remainingCount;
      if (resp.verifyActive) {
        _activeVerifyGen = resp.verifyGen;
        searchVerifying = true;
      }
    } catch (e) {
      if (gen != _searchGen) return;
      _setError('Search error: $e');
    } finally {
      if (gen == _searchGen) {
        searchLoading = false;
        notifyListeners();
      }
    }
  }

  Future<void> loadMoreSearch() async {
    if (searchLoadingMore || !searchHasMore || searchLoading || searchVerifying) {
      return;
    }
    final gen = _searchGen;
    final token = _activeSearchGen;
    searchLoadingMore = true;
    notifyListeners();
    try {
      final resp = await rust.loadMoreSearch(searchGen: token);
      if (gen != _searchGen) return;
      if (resp.hits.isNotEmpty) {
        final seen = searchHits.map((h) => h.asset.id).toSet();
        final appended = [
          ...searchHits,
          for (final h in resp.hits)
            if (seen.add(h.asset.id)) h,
        ];
        searchHits = appended;
      }
      searchHasMore = resp.hasMore;
      searchNextIsLowRelevance = resp.nextIsLowRelevance;
      searchRemainingCount = resp.remainingCount;
      statusText = resp.statusMessage;
      if (resp.verifyActive) {
        _activeVerifyGen = resp.verifyGen;
        searchVerifying = true;
      }
    } catch (e) {
      if (gen != _searchGen) return;
      _setError('Load more error: $e');
    } finally {
      if (gen == _searchGen) {
        searchLoadingMore = false;
        notifyListeners();
      }
    }
  }

  void cancelSearchVerify() {
    _activeVerifyGen = BigInt.zero;
    searchVerifying = false;
    statusText = 'Verification stopped (${searchHits.length} matched)';
    notifyListeners();
    unawaited(rust.cancelSearchVerify());
  }

  Future<rust.FrbHeatmap?> fetchSearchHeatmap(int assetId) async {
    if (searchQuery.trim().isEmpty) return null;
    try {
      return await rust.getSearchHeatmap(assetId: assetId, query: searchQuery);
    } catch (_) {
      return null;
    }
  }

  Future<void> setD1Config({
    required bool enabled,
    required double threshold,
    required int maxCandidates,
  }) async {
    d1VerifyEnabled = enabled;
    d1Threshold = threshold;
    d1MaxCandidates = maxCandidates;
    notifyListeners();
    await rust.setD1Config(
      enabled: enabled,
      threshold: threshold,
      maxCandidates: maxCandidates,
    );
  }

  Future<void> setColQwenMaxTokens(int tokens) async {
    colqwenImageMaxTokens = tokens;
    notifyListeners();
    await rust.setColqwenMaxTokens(tokens: tokens);
  }

  Future<void> setVerifierModel(String modelId) async {
    activeVerifierModel = modelId;
    notifyListeners();
    await rust.setVerifierModel(modelId: modelId);
  }

  void clearSearch() {
    clearSelection(notify: false);
    if (searchVerifying) {
      unawaited(rust.cancelSearchVerify());
    }
    ++_searchGen;
    _activeVerifyGen = BigInt.zero;
    _activeSearchGen = BigInt.zero;
    searchVerifying = false;
    searchVerifyDone = 0;
    searchVerifyTotal = 0;
    searchVerifyMatched = 0;
    searchQuery = '';
    searchHits = [];
    searchHasRun = false;
    searchModelMissing = false;
    searchLoading = false;
    searchHasMore = false;
    searchLoadingMore = false;
    searchNextIsLowRelevance = false;
    searchRemainingCount = 0;
    notifyListeners();
  }

  // ---- Viewer ----

  Future<void> openViewer(List<rust.FrbAsset> list, int index) async {
    if (list.isEmpty || index < 0 || index >= list.length) return;
    viewerList = List.of(list);
    viewerIndex = index;
    viewerOpen = true;
    viewerDetail = null;
    viewerFeedback = '';
    notifyListeners();
    await _loadViewerDetail(list[index].id);
  }

  Future<void> stepViewerTo(int index) async {
    if (index < 0 || index >= viewerList.length) return;
    viewerIndex = index;
    viewerDetail = null;
    viewerFeedback = '';
    notifyListeners();
    await _loadViewerDetail(viewerList[index].id);
  }

  Future<void> _loadViewerDetail(int id) async {
    try {
      final d = await rust.getViewerDetail(assetId: id);
      if (viewerOpen && viewerIndex < viewerList.length && viewerList[viewerIndex].id == id) {
        viewerDetail = d;
        notifyListeners();
      }
    } catch (e) {
      showViewerFeedback('Preview error: $e', error: true);
    }
  }

  void closeViewer() {
    viewerOpen = false;
    viewerDetail = null;
    _viewerFeedbackTimer?.cancel();
    viewerFeedback = '';
    notifyListeners();
  }

  void showViewerFeedback(String msg, {bool error = false}) {
    viewerFeedback = msg;
    viewerFeedbackError = error;
    notifyListeners();
    _viewerFeedbackTimer?.cancel();
    _viewerFeedbackTimer = Timer(const Duration(milliseconds: 2500), () {
      viewerFeedback = '';
      notifyListeners();
    });
  }

  Future<void> toggleFavorite(int assetId) async {
    try {
      final next = await rust.toggleFavorite(assetId: assetId);
      applyFavoriteUpdateForTest(assetId, next);
      notifyListeners();
    } catch (e) {
      _setError('Favorite failed: $e');
      notifyListeners();
    }
  }

  Future<void> copyImage(String path, {bool isVideo = false}) async {
    try {
      await platform.copyImageToClipboard(path);
      showViewerFeedback(isVideo ? 'Copied video to clipboard' : 'Copied image to clipboard');
    } catch (e) {
      showViewerFeedback('Copy failed: $e', error: true);
    }
  }

  Future<void> shareFile(String path) async {
    try {
      final msg = await platform.shareFile(path);
      showViewerFeedback(msg != null && msg.isNotEmpty ? msg : 'Opened share sheet');
    } catch (e) {
      showViewerFeedback('Share failed: $e', error: true);
    }
  }

  Future<void> openExternal(String path) async {
    try {
      await platform.openExternal(path);
    } catch (e) {
      _setError('Open failed: $e');
      notifyListeners();
    }
  }

  Future<void> trashAsset(rust.FrbAsset asset) async {
    try {
      final ok = await platform.moveToTrash(asset.path);
      if (!ok) {
        _setToast('Trash canceled');
        notifyListeners();
        return;
      }
      await rust.removeAssetRecord(path: asset.path);
      removePathsFromCachedLists({asset.path});
      if (viewerOpen) closeViewer();
      _setToast('Moved ${asset.filename} to Trash');
      notifyListeners();
    } catch (e) {
      _setError('Trash error: $e');
      notifyListeners();
    }
  }

  // ---- People / Categories / Albums / Duplicates ----

  Future<void> openPerson(rust.FrbPerson p) async {
    clearSelection(notify: false);
    activePerson = p;
    peopleMode = PeopleMode.detail;
    personAssets = await rust.listPersonAssets(personId: p.id);
    activeTab = LumenTab.people;
    notifyListeners();
    requestThumbsFor(personAssets);
  }

  Future<void> openCategory(rust.FrbCategory c) async {
    clearSelection(notify: false);
    collectionIsAlbum = false;
    activeCollectionId = c.id;
    activeCollectionName = c.name;
    categoriesMode = CategoriesMode.collectionDetail;
    collectionAssets = await rust.listCollectionAssets(id: c.id, isAlbum: false);
    activeTab = LumenTab.categories;
    notifyListeners();
    requestThumbsFor(collectionAssets);
  }

  Future<void> openAlbum(rust.FrbAlbum a) async {
    clearSelection(notify: false);
    collectionIsAlbum = true;
    activeCollectionId = a.dirPath;
    activeCollectionName = a.name;
    categoriesMode = CategoriesMode.collectionDetail;
    collectionAssets = await rust.listCollectionAssets(id: a.dirPath, isAlbum: true);
    activeTab = LumenTab.albums;
    notifyListeners();
    requestThumbsFor(collectionAssets);
  }

  Future<void> excludeFromCurrentCategory(int assetId) async {
    if (collectionIsAlbum || activeCollectionId.isEmpty) return;
    await rust.excludeFromCategory(
      categoryId: activeCollectionId,
      assetId: assetId,
    );
    if (viewerOpen) closeViewer();
    collectionAssets = await rust.listCollectionAssets(
      id: activeCollectionId,
      isAlbum: false,
    );
    _setToast("Removed from '$activeCollectionName' (excluded)");
    notifyListeners();
  }

  Future<void> setDupesNearMode(bool near) async {
    final gen = ++_dupesGen;
    dupesNearMode = near;
    dupesLoading = true;
    notifyListeners();
    try {
      final list = await rust.listDuplicates(nearMode: near);
      if (gen != _dupesGen) return;
      duplicates = list;
    } finally {
      if (gen == _dupesGen) {
        dupesLoading = false;
        notifyListeners();
      }
    }
  }

  // ---- Settings / Models / Scanning ----

  Future<void> setThemeMode(int mode) async {
    themeMode = mode;
    notifyListeners();
    await rust.setThemeMode(modeIdx: mode);
  }

  Future<void> setUseDynamicColor(bool value) async {
    useDynamicColor = value;
    notifyListeners();
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool('use_dynamic_color', value);
  }

  Future<void> setEngineConfig(int eng, int mrl, int ep) async {
    activeEngineIndex = eng;
    eg2MrlIndex = mrl;
    epPrefIndex = ep;
    notifyListeners();
    await rust.setEngineConfig(engIdx: eng, mrlIdx: mrl, epIdx: ep);
  }

  Future<void> setFaceModel(String id) async {
    activeFaceModel = id;
    notifyListeners();
    await rust.setFaceModel(modelId: id);
  }

  Future<void> setAutoScanConfig({
    required bool runOnStartup,
    required bool embedEnabled,
    required bool faceEnabled,
    required bool ocrEnabled,
    required int maxPending,
  }) async {
    autoRunOnStartup = runOnStartup;
    autoEmbedEnabled = embedEnabled;
    autoFaceEnabled = faceEnabled;
    autoOcrEnabled = ocrEnabled;
    autoMaxPending = maxPending;
    notifyListeners();
    autoPausedSummary = await rust.setAutoScanConfig(
      settings: rust.FrbAutoScanSettings(
        runOnStartup: runOnStartup,
        embedEnabled: embedEnabled,
        faceEnabled: faceEnabled,
        ocrEnabled: ocrEnabled,
        maxAutoPending: maxPending,
      ),
    );
    notifyListeners();
  }

  Future<void> addWatchedDir(String dir) async {
    if (dir.trim().isEmpty) return;
    watchedDirs = await rust.addWatchedDirs(dirs: [dir.trim()], triggerScan: true);
    notifyListeners();
  }

  Future<void> browseAndAddFolder() async {
    final picked = await platform.pickFolder();
    if (picked != null) {
      await addWatchedDir(picked);
    }
  }

  Future<void> removeWatchedDir(String dir) async {
    watchedDirs = await rust.removeWatchedDir(dir: dir);
    notifyListeners();
  }

  Future<void> runScanAll() => rust.runScanAll(isStartup: false);
  Future<void> runScanNow() => rust.runScanNow();
  Future<void> runPipeline(rust.FrbPipelineKind kind) => rust.runPipeline(kind: kind);
  Future<void> clearEmbeddings({required bool allModels}) async {
    try {
      final removed = (await rust.clearEmbeddings(allModels: allModels)).toInt();
      if (searchQuery.isNotEmpty) {
        searchHits = [];
        searchHasMore = false;
        searchRemainingCount = 0;
      }
      await refreshAll();
      _setToast(
        allModels
            ? 'Cleared $removed stored embedding(s) across all models'
            : 'Cleared $removed stored embedding(s) for the current model',
      );
    } catch (e) {
      _setError('Clear embeddings failed: $e');
    }
    notifyListeners();
  }
  Future<void> cancelScan() {
    if (scanStopping) return Future.value();
    scanStopping = true;
    notifyListeners();
    return rust.cancelScan();
  }
  Future<void> completeOnboarding({List<String> modelGroupIds = const []}) async {
    onboardingCompleted = true;
    activeTab = LumenTab.timeline;
    notifyListeners();
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool('onboarding_completed', true);

    if (isAndroid && mediaPermissionGranted) {
      unawaited(_syncAndroidMediaStoreAndScan(isStartup: true));
    } else if (!isAndroid) {
      await rust.startBackgroundServices(runAutoScan: true);
    }

    if (modelGroupIds.isNotEmpty) {
      unawaited(downloadModelsQueue(modelGroupIds));
    }
  }

  Future<void> reopenOnboarding() async {
    onboardingCompleted = false;
    notifyListeners();
  }

  Future<void> downloadModelsQueue(List<String> groupIds) async {
    for (final id in groupIds) {
      final already = models.any((m) => m.id == id && m.installed);
      if (already) continue;
      try {
        await rust.downloadModel(groupId: id);
      } catch (e) {
        _setError('Download failed for $id: $e');
        notifyListeners();
      }
    }
  }

  Future<void> downloadModel(String id) => rust.downloadModel(groupId: id);

  Future<void> importModel(String id) async {
    final dir = await platform.pickFolder();
    if (dir == null) return;
    try {
      _setToast(await rust.importModel(groupId: id, dir: dir));
      models = await rust.listModels();
    } catch (e) {
      _setError('Import error: $e');
    }
    notifyListeners();
  }

  Future<void> removeModel(String id) async {
    await rust.removeModel(groupId: id);
    models = await rust.listModels();
    notifyListeners();
  }

  Future<void> saveHandover(String url, String secret, bool hmac, bool remoteSearch) async {
    handoverUrl = url;
    handoverSecret = secret;
    handoverHmac = hmac;
    handoverRemoteSearch = remoteSearch;
    final res = await rust.saveHandoverConfig(
      url: url,
      secret: secret,
      hmac: hmac,
      remoteSearch: remoteSearch,
    );
    handoverStatus = res.message;
    handoverStatusKind = res.kind;
    notifyListeners();
  }

  Future<void> testHandover() => rust.testHandover();

  @override
  void dispose() {
    _toastTimer?.cancel();
    _errorTimer?.cancel();
    _eventSub?.cancel();
    _thumbFlushTimer?.cancel();
    _viewerFeedbackTimer?.cancel();
    unawaited(rust.shutdownService());
    super.dispose();
  }
}
