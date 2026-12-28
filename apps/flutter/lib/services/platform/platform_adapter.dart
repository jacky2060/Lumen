import 'package:flutter/foundation.dart';

import '../../src/rust/api.dart' as rust;

class AppPaths {
  const AppPaths({this.dataDir, this.cacheDir, this.configFile});
  final String? dataDir;
  final String? cacheDir;
  final String? configFile;
}

/// Platform-agnostic adapter implemented separately for Android and desktop targets
/// (Linux today; macOS/Windows delegate directly through Rust `desktop_platform`).
abstract class PlatformAdapter {
  bool get isAndroid;
  set onMediaChanged(VoidCallback? callback);

  Future<AppPaths> getAppPaths();
  Future<bool> hasMediaPermission();
  Future<({bool images, bool videos})> getMediaPermissionFlags();
  Future<bool> requestMediaPermission();
  Future<List<String>> getPublicMediaDirs();
  Future<List<rust.FrbMediaStoreEntry>?> queryMediaStoreAssets();
  Future<String?> pickFolder();
  Future<void> copyImageToClipboard(String path);
  Future<String?> shareFile(String path);
  Future<String?> shareFiles(List<String> paths);
  Future<void> openExternal(String path);
  Future<void> openUrl(String url);
  Future<bool> moveToTrash(String path);
  Future<List<String>> moveManyToTrash(List<String> paths);
}
