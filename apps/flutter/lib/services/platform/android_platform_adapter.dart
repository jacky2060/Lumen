import 'dart:convert';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/services.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:share_plus/share_plus.dart';

import '../../src/rust/api.dart' as rust;
import 'platform_adapter.dart';

class AndroidPlatformAdapter implements PlatformAdapter {
  static const MethodChannel _channel = MethodChannel('io.github.jacky2060.lumen/platform');

  VoidCallback? _onMediaChanged;

  AndroidPlatformAdapter() {
    _channel.setMethodCallHandler((call) async {
      if (call.method == 'onMediaChanged') {
        _onMediaChanged?.call();
      }
    });
  }

  @override
  bool get isAndroid => true;

  @override
  set onMediaChanged(VoidCallback? callback) {
    _onMediaChanged = callback;
  }

  @override
  Future<AppPaths> getAppPaths() async {
    final res = await _channel.invokeMapMethod<String, String>('getAppPaths');
    return AppPaths(
      dataDir: res?['dataDir'],
      cacheDir: res?['cacheDir'],
      configFile: res?['configFile'],
    );
  }

  @override
  Future<bool> hasMediaPermission() async {
    final ok = await _channel.invokeMethod<bool>('hasMediaPermission');
    return ok ?? false;
  }

  @override
  Future<({bool images, bool videos})> getMediaPermissionFlags() async {
    final res = await _channel.invokeMapMethod<String, bool>('getMediaPermissionFlags');
    return (
      images: res?['images'] ?? false,
      videos: res?['videos'] ?? false,
    );
  }

  @override
  Future<bool> requestMediaPermission() async {
    final statuses = await [
      Permission.photos,
      Permission.videos,
    ].request();
    final anyGranted = statuses.values.any((s) => s.isGranted || s.isLimited);
    if (anyGranted) return true;
    if (await hasMediaPermission()) return true;

    // Android 12 and below use READ_EXTERNAL_STORAGE.
    final storage = await Permission.storage.request();
    if (storage.isGranted || storage.isLimited) return true;
    if (await hasMediaPermission()) return true;

    final permanentlyDenied = statuses.values.any((s) => s.isPermanentlyDenied) ||
        storage.isPermanentlyDenied;
    if (permanentlyDenied) {
      await openAppSettings();
    }
    return false;
  }

  @override
  Future<List<String>> getPublicMediaDirs() async {
    final dirs = await _channel.invokeListMethod<String>('getPublicMediaDirs');
    return dirs ?? const [];
  }

  @override
  Future<List<rust.FrbMediaStoreEntry>?> queryMediaStoreAssets() async {
    final jsonStr = await _channel.invokeMethod<String>('queryMediaStoreAssets');
    if (jsonStr == null) return null;
    if (jsonStr.isEmpty || jsonStr == '[]') return const [];
    final decoded = jsonDecode(jsonStr);
    if (decoded is! List) return const [];
    final out = <rust.FrbMediaStoreEntry>[];
    for (final raw in decoded) {
      if (raw is! Map) continue;
      final path = raw['path'] as String?;
      if (path == null || path.isEmpty) continue;
      out.add(
        rust.FrbMediaStoreEntry(
          path: path,
          mimeType: (raw['mimeType'] as String?) ?? 'image/jpeg',
          sizeBytes: BigInt.from((raw['sizeBytes'] as num?)?.toInt() ?? 0),
          mtimeMs: (raw['mtimeMs'] as num?)?.toInt() ?? 0,
          capturedAt: (raw['capturedAt'] as num?)?.toInt(),
          width: (raw['width'] as num?)?.toInt(),
          height: (raw['height'] as num?)?.toInt(),
          durationMs: raw['durationMs'] != null
              ? BigInt.from((raw['durationMs'] as num).toInt())
              : null,
          orientation: (raw['orientation'] as num?)?.toInt(),
        ),
      );
    }
    return out;
  }

  @override
  Future<String?> pickFolder() {
    // Lumen indexes filesystem paths (not content:// URIs), so keep getDirectoryPath until SAF support exists.
    // ignore: deprecated_member_use
    return FilePicker.getDirectoryPath(dialogTitle: 'Select Media Folder');
  }

  @override
  Future<void> copyImageToClipboard(String path) async {
    await _channel.invokeMethod('copyImageToClipboard', {'path': path});
  }

  @override
  Future<String?> shareFile(String path) async {
    await shareFiles([path]);
    return null;
  }

  @override
  Future<String?> shareFiles(List<String> paths) async {
    if (paths.isEmpty) return null;
    await SharePlus.instance.share(
      ShareParams(files: paths.map(XFile.new).toList()),
    );
    return null;
  }

  @override
  Future<void> openExternal(String path) async {
    await _channel.invokeMethod('openExternal', {'path': path});
  }

  @override
  Future<void> openUrl(String url) async {
    await _channel.invokeMethod('openUrl', {'url': url});
  }

  @override
  Future<bool> moveToTrash(String path) async {
    final ok = await _channel.invokeMethod<bool>('moveToTrash', {'path': path});
    return ok ?? false;
  }

  @override
  Future<List<String>> moveManyToTrash(List<String> paths) async {
    if (paths.isEmpty) return const [];
    final trashed = await _channel.invokeListMethod<String>(
      'moveManyToTrash',
      {'paths': paths},
    );
    return trashed ?? const [];
  }
}
