import 'package:material_ui/material_ui.dart';

/// Lumen cool Material Design 3 theme supporting System (0), Dark (1), Light (2), AMOLED (3),
/// plus optional Android 12+ Material You dynamic wallpaper color schemes.
class LumenTheme {
  static const Color seedColor = Color(0xFF4A58A9);

  static ThemeMode themeModeFromIndex(int idx) {
    return switch (idx) {
      1 => ThemeMode.dark,
      2 => ThemeMode.light,
      3 => ThemeMode.dark,
      _ => ThemeMode.system,
    };
  }

  static ThemeData buildLight({ColorScheme? dynamicScheme}) {
    final scheme = dynamicScheme != null
        ? _harmonizeLight(dynamicScheme)
        : ColorScheme.fromSeed(
            seedColor: seedColor,
            brightness: Brightness.light,
          ).copyWith(
            primary: const Color(0xFF4A58A9),
            onPrimary: Colors.white,
            primaryContainer: const Color(0xFFDDE1FF),
            onPrimaryContainer: const Color(0xFF00115A),
            secondaryContainer: const Color(0xFFDCE1F8),
            onSecondaryContainer: const Color(0xFF151B2D),
            surface: const Color(0xFFF8F9FD),
            surfaceContainerLowest: Colors.white,
            surfaceContainerLow: const Color(0xFFF2F3F9),
            surfaceContainer: const Color(0xFFECEEF6),
            surfaceContainerHigh: const Color(0xFFE6E8F1),
            surfaceContainerHighest: const Color(0xFFE0E2EC),
            onSurface: const Color(0xFF191B22),
            onSurfaceVariant: const Color(0xFF45464F),
            outline: const Color(0xFF757681),
            outlineVariant: const Color(0xFFC5C6D2),
            error: const Color(0xFFBA1A1A),
            errorContainer: const Color(0xFFFFDAD6),
            onErrorContainer: const Color(0xFF410002),
          );
    return _baseTheme(scheme, isAmoled: false);
  }

  static ThemeData buildDark({
    ColorScheme? dynamicScheme,
    bool isAmoled = false,
  }) {
    final base = dynamicScheme != null
        ? _harmonizeDark(dynamicScheme)
        : ColorScheme.fromSeed(
            seedColor: seedColor,
            brightness: Brightness.dark,
          ).copyWith(
            primary: const Color(0xFFB9C3FF),
            onPrimary: const Color(0xFF182778),
            primaryContainer: const Color(0xFF313F90),
            onPrimaryContainer: const Color(0xFFDDE1FF),
            secondaryContainer: const Color(0xFF3E455B),
            onSecondaryContainer: const Color(0xFFDCE1F8),
            surface: const Color(0xFF111318),
            surfaceContainerLowest: const Color(0xFF0C0E13),
            surfaceContainerLow: const Color(0xFF191C22),
            surfaceContainer: const Color(0xFF1D2027),
            surfaceContainerHigh: const Color(0xFF282A31),
            surfaceContainerHighest: const Color(0xFF33353D),
            onSurface: const Color(0xFFE3E2EA),
            onSurfaceVariant: const Color(0xFFC5C6D2),
            outline: const Color(0xFF8E909C),
            outlineVariant: const Color(0xFF444650),
            error: const Color(0xFFFFB4AB),
            errorContainer: const Color(0xFF5B1B19),
            onErrorContainer: const Color(0xFFFFDAD6),
          );

    final scheme = isAmoled
        ? base.copyWith(
            surface: Colors.black,
            surfaceContainerLowest: Colors.black,
            surfaceContainerLow: const Color(0xFF0A0B0F),
            surfaceContainer: const Color(0xFF111318),
            surfaceContainerHigh: const Color(0xFF191C22),
            surfaceContainerHighest: const Color(0xFF23262E),
            outlineVariant: const Color(0xFF24262E),
          )
        : base;
    return _baseTheme(scheme, isAmoled: isAmoled);
  }

  /// Builds a Material 3 [ColorScheme] directly from tonal lookup functions
  /// (e.g. Android 12+ `DynamicColorPlugin.getCorePalette()`), avoiding legacy
  /// `flutter/material.dart` type mismatches with `package:material_ui`.
  static ColorScheme schemeFromTones({
    required int Function(int tone) primary,
    required int Function(int tone) secondary,
    required int Function(int tone) tertiary,
    required int Function(int tone) neutral,
    required int Function(int tone) neutralVariant,
    required Brightness brightness,
    bool isAmoled = false,
  }) {
    final seed = Color(primary(40));
    final base = ColorScheme.fromSeed(seedColor: seed, brightness: brightness);
    if (brightness == Brightness.light) {
      return base.copyWith(
        primary: Color(primary(40)),
        onPrimary: Color(primary(100)),
        primaryContainer: Color(primary(90)),
        onPrimaryContainer: Color(primary(10)),
        secondary: Color(secondary(40)),
        onSecondary: Color(secondary(100)),
        secondaryContainer: Color(secondary(90)),
        onSecondaryContainer: Color(secondary(10)),
        tertiary: Color(tertiary(40)),
        onTertiary: Color(tertiary(100)),
        tertiaryContainer: Color(tertiary(90)),
        onTertiaryContainer: Color(tertiary(10)),
        surface: Color(neutral(98)),
        surfaceContainerLowest: Color(neutral(100)),
        surfaceContainerLow: Color(neutral(96)),
        surfaceContainer: Color(neutral(94)),
        surfaceContainerHigh: Color(neutral(92)),
        surfaceContainerHighest: Color(neutral(90)),
        onSurface: Color(neutral(10)),
        onSurfaceVariant: Color(neutralVariant(30)),
        outline: Color(neutralVariant(50)),
        outlineVariant: Color(neutralVariant(80)),
      );
    }
    final dark = base.copyWith(
      primary: Color(primary(80)),
      onPrimary: Color(primary(20)),
      primaryContainer: Color(primary(30)),
      onPrimaryContainer: Color(primary(90)),
      secondary: Color(secondary(80)),
      onSecondary: Color(secondary(20)),
      secondaryContainer: Color(secondary(30)),
      onSecondaryContainer: Color(secondary(90)),
      tertiary: Color(tertiary(80)),
      onTertiary: Color(tertiary(20)),
      tertiaryContainer: Color(tertiary(30)),
      onTertiaryContainer: Color(tertiary(90)),
      surface: Color(neutral(6)),
      surfaceContainerLowest: Color(neutral(4)),
      surfaceContainerLow: Color(neutral(10)),
      surfaceContainer: Color(neutral(12)),
      surfaceContainerHigh: Color(neutral(17)),
      surfaceContainerHighest: Color(neutral(22)),
      onSurface: Color(neutral(90)),
      onSurfaceVariant: Color(neutralVariant(80)),
      outline: Color(neutralVariant(60)),
      outlineVariant: Color(neutralVariant(30)),
    );
    if (!isAmoled) return dark;
    return dark.copyWith(
      surface: Colors.black,
      surfaceContainerLowest: Colors.black,
      surfaceContainerLow: const Color(0xFF0A0B0F),
      surfaceContainer: const Color(0xFF111318),
      surfaceContainerHigh: const Color(0xFF191C22),
      surfaceContainerHighest: const Color(0xFF23262E),
    );
  }

  static ColorScheme _harmonizeLight(ColorScheme s) =>
      s.copyWith(brightness: Brightness.light);

  static ColorScheme _harmonizeDark(ColorScheme s) =>
      s.copyWith(brightness: Brightness.dark);

  static ThemeData _baseTheme(ColorScheme scheme, {required bool isAmoled}) {
    return ThemeData(
      useMaterial3: true,
      colorScheme: scheme,
      scaffoldBackgroundColor: scheme.surface,
      cardTheme: CardThemeData(
        color: scheme.surfaceContainerLow,
        elevation: 0,
        margin: EdgeInsets.zero,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: BorderSide(color: scheme.outlineVariant.withValues(alpha: 0.45)),
        ),
      ),
      chipTheme: ChipThemeData(
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(999)),
        side: BorderSide(color: scheme.outlineVariant.withValues(alpha: 0.5)),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: scheme.surfaceContainer,
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: BorderSide(color: scheme.outlineVariant),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: BorderSide(color: scheme.outlineVariant.withValues(alpha: 0.6)),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: BorderSide(color: scheme.primary, width: 1.5),
        ),
        contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      ),
      tooltipTheme: TooltipThemeData(
        decoration: BoxDecoration(
          color: scheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(8),
          border: Border.all(color: scheme.outlineVariant),
        ),
        textStyle: TextStyle(color: scheme.onSurface, fontSize: 12),
        waitDuration: const Duration(milliseconds: 350),
      ),
      dialogTheme: DialogThemeData(
        backgroundColor: isAmoled ? const Color(0xFF111318) : scheme.surfaceContainerHigh,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
      ),
      snackBarTheme: SnackBarThemeData(
        behavior: SnackBarBehavior.floating,
        backgroundColor: scheme.surfaceContainerHighest,
        contentTextStyle: TextStyle(color: scheme.onSurface, fontSize: 13),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      ),
      navigationBarTheme: NavigationBarThemeData(
        height: 64,
        elevation: 0,
        backgroundColor: isAmoled ? const Color(0xFF0A0B0F) : scheme.surfaceContainerLow,
        indicatorColor: scheme.secondaryContainer,
        surfaceTintColor: Colors.transparent,
        labelBehavior: NavigationDestinationLabelBehavior.alwaysShow,
        iconTheme: WidgetStateProperty.resolveWith((states) {
          final selected = states.contains(WidgetState.selected);
          return IconThemeData(
            color: selected ? scheme.onSecondaryContainer : scheme.onSurfaceVariant,
          );
        }),
        labelTextStyle: WidgetStateProperty.resolveWith((states) {
          final selected = states.contains(WidgetState.selected);
          return TextStyle(
            fontSize: 12,
            fontWeight: selected ? FontWeight.w600 : FontWeight.w500,
            color: selected ? scheme.onSurface : scheme.onSurfaceVariant,
          );
        }),
      ),
    );
  }
}

class AppBreakpoints {
  static const double compactMax = 600;
  static const double mediumMax = 840;
  static const double railMediumWidth = 76;
  static const double railExpandedWidth = 228;
}
