import 'dart:io';

import 'package:flutter/foundation.dart';

import '../src/rust/api.dart' as rust;
import 'platform/android_platform_adapter.dart';
import 'platform/desktop_platform_adapter.dart';
import 'platform/platform_adapter.dart';

export 'platform/platform_adapter.dart' show AppPaths, PlatformAdapter;

/// Thin facade delegating platform-specific behavior to [PlatformAdapter].
class PlatformBridge {
  PlatformBridge({PlatformAdapter? adapter})
      : _adapter = adapter ??
            (Platform.isAndroid ? AndroidPlatformAdapter() : DesktopPlatformAdapter());

  final PlatformAdapter _adapter;

  set onMediaChanged(VoidCallback? callback) => _adapter.onMediaChanged = callback;

  bool get isAndroid => _adapter.isAndroid;

  Future<AppPaths> getAppPaths() => _adapter.getAppPaths();

  Future<bool> hasMediaPermission() => _adapter.hasMediaPermission();

  Future<({bool images, bool videos})> getMediaPermissionFlags() =>
      _adapter.getMediaPermissionFlags();

  Future<bool> requestMediaPermission() => _adapter.requestMediaPermission();

  Future<List<String>> getPublicMediaDirs() => _adapter.getPublicMediaDirs();

  Future<List<rust.FrbMediaStoreEntry>?> queryMediaStoreAssets() =>
      _adapter.queryMediaStoreAssets();

  Future<String?> pickFolder() => _adapter.pickFolder();

  Future<void> copyImageToClipboard(String path) => _adapter.copyImageToClipboard(path);

  Future<String?> shareFile(String path) => _adapter.shareFile(path);

  Future<String?> shareFiles(List<String> paths) => _adapter.shareFiles(paths);

  Future<void> openExternal(String path) => _adapter.openExternal(path);

  Future<void> openUrl(String url) => _adapter.openUrl(url);

  Future<bool> moveToTrash(String path) => _adapter.moveToTrash(path);

  Future<List<String>> moveManyToTrash(List<String> paths) =>
      _adapter.moveManyToTrash(paths);
}
