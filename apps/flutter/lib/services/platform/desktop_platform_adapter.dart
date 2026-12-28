import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart';

import '../../src/rust/api.dart' as rust;
import 'platform_adapter.dart';

/// Shared desktop adapter for Linux, macOS, and Windows.
/// OS-specific commands live in `crates/lumen-ffi/src/desktop_platform/<os>.rs`.
class DesktopPlatformAdapter implements PlatformAdapter {
  @override
  bool get isAndroid => false;

  @override
  set onMediaChanged(VoidCallback? callback) {}

  @override
  Future<AppPaths> getAppPaths() async => const AppPaths();

  @override
  Future<bool> hasMediaPermission() async => true;

  @override
  Future<({bool images, bool videos})> getMediaPermissionFlags() async =>
      (images: true, videos: true);

  @override
  Future<bool> requestMediaPermission() async => true;

  @override
  Future<List<String>> getPublicMediaDirs() async => const [];

  @override
  Future<List<rust.FrbMediaStoreEntry>?> queryMediaStoreAssets() async => const [];

  @override
  Future<String?> pickFolder() async {
    final viaRust = await rust.desktopPickFolder();
    if (viaRust != null) return viaRust;
    // ignore: deprecated_member_use
    return FilePicker.getDirectoryPath(dialogTitle: 'Select Media Folder');
  }

  @override
  Future<void> copyImageToClipboard(String path) => rust.desktopCopyImage(path: path);

  @override
  Future<String?> shareFile(String path) => rust.desktopShareFile(path: path);

  @override
  Future<String?> shareFiles(List<String> paths) async {
    if (paths.isEmpty) return null;
    return rust.desktopShareFiles(paths: paths);
  }

  @override
  Future<void> openExternal(String path) => rust.desktopOpenExternal(path: path);

  @override
  Future<void> openUrl(String url) => rust.desktopOpenUrl(url: url);

  @override
  Future<bool> moveToTrash(String path) async {
    await rust.desktopTrashFile(path: path);
    return true;
  }

  @override
  Future<List<String>> moveManyToTrash(List<String> paths) async {
    if (paths.isEmpty) return const [];
    return rust.desktopTrashFiles(paths: paths);
  }
}
