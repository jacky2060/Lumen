import 'package:flutter_test/flutter_test.dart';
import 'package:lumen_app/src/rust/api.dart' as rust;
import 'package:lumen_app/theme/lumen_theme.dart';
import 'package:lumen_app/widgets/asset_grid.dart';
import 'package:lumen_app/widgets/video_player_surface.dart';

void main() {
  test('computeGridCrossAxisCount honors compact and desktop densities', () {
    expect(computeGridCrossAxisCount(360, density: 0, isCompact: true), greaterThanOrEqualTo(3));
    expect(computeGridCrossAxisCount(360, density: 2, isCompact: true), greaterThanOrEqualTo(3));
    expect(
      computeGridCrossAxisCount(1200, density: 0, isCompact: false),
      greaterThan(computeGridCrossAxisCount(1200, density: 2, isCompact: false)),
    );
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
}
