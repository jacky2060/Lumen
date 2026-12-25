import 'dart:io';

import 'package:dynamic_color/dynamic_color.dart';
import 'package:material_ui/material_ui.dart';
import 'package:media_kit/media_kit.dart';
import 'package:provider/provider.dart';

import 'services/platform_bridge.dart';
import 'src/rust/frb_generated.dart';
import 'state/lumen_state.dart';
import 'theme/lumen_theme.dart';
import 'widgets/adaptive_shell.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  MediaKit.ensureInitialized();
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

  @override
  void initState() {
    super.initState();
    if (Platform.isAndroid) {
      _loadDynamicPalette();
    }
  }

  Future<void> _loadDynamicPalette() async {
    try {
      final accent = await DynamicColorPlugin.getAccentColor();
      if (accent != null && mounted) {
        setState(() {
          _lightDynamic = ColorScheme.fromSeed(
            seedColor: accent,
            brightness: Brightness.light,
          );
          _darkDynamic = ColorScheme.fromSeed(
            seedColor: accent,
            brightness: Brightness.dark,
          );
        });
      }
    } catch (_) {
      // Platform has no dynamic accent color; Lumen cool M3 palette is used.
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
