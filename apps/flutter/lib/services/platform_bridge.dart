import 'dart:convert';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/services.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:share_plus/share_plus.dart';

import '../src/rust/api.dart' as rust;

class AppPaths {
  const AppPaths({this.dataDir, this.cacheDir, this.configFile});
  final String? dataDir;
  final String? cacheDir;
  final String? configFile;
}

class PlatformBridge {
  static const MethodChannel _channel = MethodChannel('io.github.jacky2060.lumen/platform');

  VoidCallback? onMediaChanged;

  PlatformBridge() {
    if (Platform.isAndroid) {
      _channel.setMethodCallHandler((call) async {
        if (call.method == 'onMediaChanged') {
          onMediaChanged?.call();
        }
      });
    }
  }

  bool get isAndroid => Platform.isAndroid;

  Future<AppPaths> getAppPaths() async {
    if (!Platform.isAndroid) {
      return const AppPaths(); // Rust uses XDG ~/.local/share/lumen, ~/.cache/lumen, ~/.config/lumen
    }
    final res = await _channel.invokeMapMethod<String, String>('getAppPaths');
    return AppPaths(
      dataDir: res?['dataDir'],
      cacheDir: res?['cacheDir'],
      configFile: res?['configFile'],
    );
  }

  Future<bool> hasMediaPermission() async {
    if (!Platform.isAndroid) return true;
    final ok = await _channel.invokeMethod<bool>('hasMediaPermission');
    return ok ?? false;
  }

  Future<({bool images, bool videos})> getMediaPermissionFlags() async {
    if (!Platform.isAndroid) return (images: true, videos: true);
    final res = await _channel.invokeMapMethod<String, bool>('getMediaPermissionFlags');
    return (
      images: res?['images'] ?? false,
      videos: res?['videos'] ?? false,
    );
  }

  Future<bool> requestMediaPermission() async {
    if (!Platform.isAndroid) return true;
    final statuses = await [
      Permission.photos,
      Permission.videos,
    ].request();
    var anyGranted = statuses.values.any((s) => s.isGranted || s.isLimited);
    if (anyGranted) return true;
    if (await hasMediaPermission()) return true;

    // Android 12 and below use READ_EXTERNAL_STORAGE.
    final storage = await Permission.storage.request();
    if (storage.isGranted || storage.isLimited) return true;
    if (await hasMediaPermission()) return true;

    // If permanently denied, system won't show a dialog — open App Settings so the button works.
    final permanentlyDenied = statuses.values.any((s) => s.isPermanentlyDenied) ||
        storage.isPermanentlyDenied;
    if (permanentlyDenied) {
      await openAppSettings();
    }
    return false;
  }

  Future<List<String>> getPublicMediaDirs() async {
    if (!Platform.isAndroid) return const [];
    final dirs = await _channel.invokeListMethod<String>('getPublicMediaDirs');
    return dirs ?? const [];
  }

  Future<List<rust.FrbMediaStoreEntry>?> queryMediaStoreAssets() async {
    if (!Platform.isAndroid) return const [];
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

  Future<String?> pickFolder() async {
    if (!Platform.isAndroid) {
      final viaRust = await rust.desktopPickFolder();
      if (viaRust != null) return viaRust;
    }
    // Lumen indexes filesystem paths (not content:// URIs), so keep getDirectoryPath until SAF support exists.
    // ignore: deprecated_member_use
    return FilePicker.getDirectoryPath(dialogTitle: 'Select Media Folder');
  }

  Future<void> copyImageToClipboard(String path) async {
    if (Platform.isAndroid) {
      await _channel.invokeMethod('copyImageToClipboard', {'path': path});
    } else {
      await rust.desktopCopyImage(path: path);
    }
  }

  Future<String?> shareFile(String path) async {
    if (Platform.isAndroid) {
      await shareFiles([path]);
      return null;
    } else {
      return rust.desktopShareFile(path: path);
    }
  }

  Future<String?> shareFiles(List<String> paths) async {
    if (paths.isEmpty) return null;
    if (Platform.isAndroid) {
      await SharePlus.instance.share(
        ShareParams(files: paths.map(XFile.new).toList()),
      );
      return null;
    } else {
      return rust.desktopShareFiles(paths: paths);
    }
  }

  Future<void> openExternal(String path) async {
    if (Platform.isAndroid) {
      await _channel.invokeMethod('openExternal', {'path': path});
    } else {
      await rust.desktopOpenExternal(path: path);
    }
  }

  Future<void> openUrl(String url) async {
    if (Platform.isAndroid) {
      await _channel.invokeMethod('openUrl', {'url': url});
    } else {
      await Process.start('xdg-open', [url]);
    }
  }

  Future<bool> moveToTrash(String path) async {
    if (Platform.isAndroid) {
      final ok = await _channel.invokeMethod<bool>('moveToTrash', {'path': path});
      return ok ?? false;
    } else {
      await rust.desktopTrashFile(path: path);
      return true;
    }
  }

  Future<List<String>> moveManyToTrash(List<String> paths) async {
    if (paths.isEmpty) return const [];
    if (Platform.isAndroid) {
      final trashed = await _channel.invokeListMethod<String>(
        'moveManyToTrash',
        {'paths': paths},
      );
      return trashed ?? const [];
    } else {
      return rust.desktopTrashFiles(paths: paths);
    }
  }
}
