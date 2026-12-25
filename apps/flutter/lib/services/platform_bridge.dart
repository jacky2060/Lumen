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

  Future<bool> requestMediaPermission() async {
    if (!Platform.isAndroid) return true;
    final statuses = await [
      Permission.photos,
      Permission.videos,
      Permission.storage,
    ].request();
    final anyGranted = statuses.values.any(
      (s) => s.isGranted || s.isLimited,
    );
    if (anyGranted) return true;
    return await hasMediaPermission();
  }

  Future<List<String>> getPublicMediaDirs() async {
    if (!Platform.isAndroid) return const [];
    final dirs = await _channel.invokeListMethod<String>('getPublicMediaDirs');
    return dirs ?? const [];
  }

  Future<List<rust.FrbMediaStoreEntry>> queryMediaStoreAssets() async {
    if (!Platform.isAndroid) return const [];
    final raw = await _channel.invokeListMethod<Map>('queryMediaStoreAssets');
    if (raw == null) return const [];
    final out = <rust.FrbMediaStoreEntry>[];
    for (final m in raw) {
      final path = m['path'] as String?;
      if (path == null || path.isEmpty) continue;
      out.add(
        rust.FrbMediaStoreEntry(
          path: path,
          mimeType: (m['mimeType'] as String?) ?? 'image/jpeg',
          sizeBytes: BigInt.from((m['sizeBytes'] as num?)?.toInt() ?? 0),
          mtimeMs: (m['mtimeMs'] as num?)?.toInt() ?? 0,
          capturedAt: (m['capturedAt'] as num?)?.toInt(),
          width: (m['width'] as num?)?.toInt(),
          height: (m['height'] as num?)?.toInt(),
          durationMs: m['durationMs'] != null
              ? BigInt.from((m['durationMs'] as num).toInt())
              : null,
          orientation: (m['orientation'] as num?)?.toInt(),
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
    return FilePicker.platform.getDirectoryPath(dialogTitle: 'Select Media Folder');
  }

  Future<void> copyImageToClipboard(String path) async {
    if (Platform.isAndroid) {
      await _channel.invokeMethod('copyImageToClipboard', {'path': path});
    } else {
      await rust.desktopCopyImage(path: path);
    }
  }

  Future<void> shareFile(String path) async {
    if (Platform.isAndroid) {
      await SharePlus.instance.share(ShareParams(files: [XFile(path)]));
    } else {
      await rust.desktopShareFile(path: path);
    }
  }

  Future<void> openExternal(String path) async {
    if (Platform.isAndroid) {
      await _channel.invokeMethod('openExternal', {'path': path});
    } else {
      await rust.desktopOpenExternal(path: path);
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
}
