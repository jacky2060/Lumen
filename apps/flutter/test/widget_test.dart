import 'package:flutter_test/flutter_test.dart';
import 'package:lumen_app/theme/lumen_theme.dart';
import 'package:lumen_app/widgets/asset_grid.dart';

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
}
