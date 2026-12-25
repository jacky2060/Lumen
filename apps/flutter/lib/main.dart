import 'dart:io';

import 'package:dynamic_color/dynamic_color.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import 'services/platform_bridge.dart';
import 'src/rust/frb_generated.dart';
import 'state/lumen_state.dart';
import 'theme/lumen_theme.dart';
import 'widgets/adaptive_shell.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await RustLib.init();
  final state = LumenState(platform: PlatformBridge());
  runApp(
    ChangeNotifierProvider.value(
      value: state,
      child: const LumenApp(),
    ),
  );
  await state.init();
}

class LumenApp extends StatefulWidget {
  const LumenApp({super.key});

  @override
  State<LumenApp> createState() => _LumenAppState();
}

class _LumenAppState extends State<LumenApp> {
  ColorScheme? _lightDynamic;
  ColorScheme? _darkDynamic;
  late final AppLifecycleListener _lifecycle;

  @override
  void initState() {
    super.initState();
    _lifecycle = AppLifecycleListener(
      onResume: () {
        if (Platform.isAndroid && mounted) {
          context.read<LumenState>().syncPermissionOnResume();
        }
      },
    );
    if (Platform.isAndroid) {
      _loadDynamicPalette();
    }
  }

  @override
  void dispose() {
    _lifecycle.dispose();
    super.dispose();
  }

  Future<void> _loadDynamicPalette() async {
    try {
      // Android 12+ implements getCorePalette() (getAccentColor() throws MissingPluginException).
      final palette = await DynamicColorPlugin.getCorePalette();
      if (palette != null && mounted) {
        setState(() {
          _lightDynamic = LumenTheme.schemeFromTones(
            primary: palette.primary.get,
            secondary: palette.secondary.get,
            tertiary: palette.tertiary.get,
            neutral: palette.neutral.get,
            neutralVariant: palette.neutralVariant.get,
            brightness: Brightness.light,
          );
          _darkDynamic = LumenTheme.schemeFromTones(
            primary: palette.primary.get,
            secondary: palette.secondary.get,
            tertiary: palette.tertiary.get,
            neutral: palette.neutral.get,
            neutralVariant: palette.neutralVariant.get,
            brightness: Brightness.dark,
          );
        });
      }
    } catch (_) {
      // Platform has no dynamic palette; Lumen cool M3 palette is used.
    }
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final useDyn = s.useDynamicColor;
    return MaterialApp(
      title: 'Lumen',
      debugShowCheckedModeBanner: false,
      themeMode: LumenTheme.themeModeFromIndex(s.themeMode),
      theme: LumenTheme.buildLight(
        dynamicScheme: useDyn ? _lightDynamic : null,
      ),
      darkTheme: LumenTheme.buildDark(
        dynamicScheme: useDyn ? _darkDynamic : null,
        isAmoled: s.themeMode == 3,
      ),
      home: const AdaptiveShell(),
    );
  }
}
