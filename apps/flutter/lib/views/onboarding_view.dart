import 'dart:io';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../src/rust/api.dart' as rust;
import '../state/lumen_state.dart';

class OnboardingView extends StatefulWidget {
  const OnboardingView({super.key});

  @override
  State<OnboardingView> createState() => _OnboardingViewState();
}

class _OnboardingViewState extends State<OnboardingView> {
  final _pageCtrl = PageController();
  final _dirCtrl = TextEditingController();
  int _step = 0;

  // Step 3 selections: EG2 pre-checked by default (unless already installed).
  bool _enableSearch = true;
  String _selectedSearchId = 'embeddinggemma-2';
  bool _enableFaces = false;
  String _selectedFaceId = 'face-balanced';
  bool _enableOcr = false;

  String? _linuxDefaultPictures;

  @override
  void initState() {
    super.initState();
    if (!Platform.isAndroid) {
      final home = Platform.environment['HOME'];
      if (home != null && home.isNotEmpty) {
        final pic = Directory('$home/Pictures');
        if (pic.existsSync()) {
          _linuxDefaultPictures = pic.path;
        }
      }
    }
  }

  @override
  void dispose() {
    _pageCtrl.dispose();
    _dirCtrl.dispose();
    super.dispose();
  }

  void _goTo(int next) {
    final target = next.clamp(0, 2);
    setState(() => _step = target);
    _pageCtrl.animateToPage(
      target,
      duration: const Duration(milliseconds: 260),
      curve: Curves.easeOutCubic,
    );
  }

  rust.FrbModelInfo? _findModel(List<rust.FrbModelInfo> models, String id) {
    for (final m in models) {
      if (m.id == id) return m;
    }
    return null;
  }

  double _parseSizeMb(String label) {
    final lower = label.toLowerCase().trim();
    final match = RegExp(r'([\d.]+)\s*(gb|mb|kb)').firstMatch(lower);
    if (match == null) return 0;
    final val = double.tryParse(match.group(1) ?? '') ?? 0;
    return switch (match.group(2)) {
      'gb' => val * 1024,
      'kb' => val / 1024,
      _ => val,
    };
  }

  List<String> _selectedModelIds(LumenState s) {
    final ids = <String>[];
    if (_enableSearch) {
      final m = _findModel(s.models, _selectedSearchId);
      if (m != null && !m.installed) ids.add(m.id);
    }
    if (_enableFaces) {
      final m = _findModel(s.models, _selectedFaceId);
      if (m != null && !m.installed) ids.add(m.id);
    }
    if (_enableOcr) {
      final m = _findModel(s.models, 'ocr-core');
      if (m != null && !m.installed) ids.add(m.id);
    }
    return ids;
  }

  double _totalSelectedMb(LumenState s) {
    var total = 0.0;
    for (final id in _selectedModelIds(s)) {
      final m = _findModel(s.models, id);
      if (m != null) total += _parseSizeMb(m.sizeLabel);
    }
    return total;
  }

  Future<void> _finish(LumenState s, {required bool skipModels}) async {
    final ids = skipModels ? const <String>[] : _selectedModelIds(s);
    if (!skipModels && _enableSearch) {
      final m = _findModel(s.models, _selectedSearchId);
      if (m != null) {
        await s.setEngineConfig(m.engineIndex, s.eg2MrlIndex, s.epPrefIndex);
      }
    }
    if (!skipModels && _enableFaces) {
      await s.setFaceModel(_selectedFaceId);
    }
    await s.completeOnboarding(modelGroupIds: ids);
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final selectedIds = _selectedModelIds(s);
    final totalMb = _totalSelectedMb(s);

    return PopScope(
      canPop: false,
      onPopInvokedWithResult: (didPop, _) {
        if (didPop) return;
        if (_step > 0) {
          _goTo(_step - 1);
        } else {
          SystemNavigator.pop();
        }
      },
      child: Scaffold(
        body: SafeArea(
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 580),
              child: Column(
                children: [
                  Expanded(
                    child: PageView(
                      controller: _pageCtrl,
                      physics: const NeverScrollableScrollPhysics(),
                      children: [
                        _buildWelcomeStep(context, s),
                        _buildLibraryStep(context, s),
                        _buildModelsStep(context, s, totalMb),
                      ],
                    ),
                  ),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(20, 8, 20, 18),
                    child: Row(
                      children: [
                        if (_step > 0)
                          TextButton(
                            onPressed: () => _goTo(_step - 1),
                            child: const Text('Back'),
                          )
                        else
                          TextButton(
                            onPressed: () => _finish(s, skipModels: true),
                            child: const Text('Skip'),
                          ),
                        const Spacer(),
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            for (var i = 0; i < 3; i++)
                              AnimatedContainer(
                                duration: const Duration(milliseconds: 200),
                                margin: const EdgeInsets.symmetric(horizontal: 4),
                                width: _step == i ? 20 : 8,
                                height: 8,
                                decoration: BoxDecoration(
                                  color: _step == i
                                      ? scheme.primary
                                      : scheme.outlineVariant,
                                  borderRadius: BorderRadius.circular(999),
                                ),
                              ),
                          ],
                        ),
                        const Spacer(),
                        if (_step < 2)
                          FilledButton(
                            onPressed: () => _goTo(_step + 1),
                            child: const Text('Continue'),
                          )
                        else
                          FilledButton(
                            onPressed: () => _finish(s, skipModels: false),
                            child: Text(
                              selectedIds.isNotEmpty
                                  ? 'Download & Start'
                                  : 'Get Started',
                            ),
                          ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildWelcomeStep(BuildContext context, LumenState s) {
    final scheme = Theme.of(context).colorScheme;
    return ListView(
      padding: const EdgeInsets.fromLTRB(24, 28, 24, 16),
      children: [
        Center(
          child: ClipRRect(
            borderRadius: BorderRadius.circular(24),
            child: Image.asset(
              'assets/lumen_icon.png',
              width: 84,
              height: 84,
              errorBuilder: (_, _, _) => Container(
                width: 84,
                height: 84,
                color: scheme.primaryContainer,
                child: Icon(Icons.auto_awesome_rounded, size: 42, color: scheme.onPrimaryContainer),
              ),
            ),
          ),
        ),
        const SizedBox(height: 20),
        Text(
          'Welcome to Lumen',
          textAlign: TextAlign.center,
          style: Theme.of(context).textTheme.headlineMedium?.copyWith(fontWeight: FontWeight.w700),
        ),
        const SizedBox(height: 6),
        Text(
          'Your private, local-first photo and video gallery.',
          textAlign: TextAlign.center,
          style: Theme.of(context).textTheme.bodyMedium?.copyWith(color: scheme.onSurfaceVariant),
        ),
        const SizedBox(height: 24),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              children: const [
                _HighlightRow(
                  icon: Icons.lock_outline_rounded,
                  title: 'Private by default',
                  subtitle: 'Everything runs on your device. No cloud uploads or accounts.',
                ),
                SizedBox(height: 14),
                _HighlightRow(
                  icon: Icons.bolt_rounded,
                  title: 'Fast & lightweight',
                  subtitle: 'Browse large libraries smoothly without waiting.',
                ),
                SizedBox(height: 14),
                _HighlightRow(
                  icon: Icons.auto_awesome_outlined,
                  title: 'Optional on-device AI',
                  subtitle: 'Add smart search, face grouping, and text search anytime.',
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Appearance',
                  style: Theme.of(context).textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600),
                ),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 8,
                  runSpacing: 6,
                  children: [
                    for (final (idx, label) in [
                      (0, 'System'),
                      (1, 'Dark'),
                      (2, 'Light'),
                      (3, 'AMOLED'),
                    ])
                      ChoiceChip(
                        label: Text(label),
                        selected: s.themeMode == idx,
                        onSelected: (_) => s.setThemeMode(idx),
                      ),
                  ],
                ),
                if (s.isAndroid) ...[
                  const SizedBox(height: 8),
                  SwitchListTile(
                    contentPadding: EdgeInsets.zero,
                    title: const Text('Dynamic wallpaper colors'),
                    subtitle: const Text('Match your Android 12+ Material You palette'),
                    value: s.useDynamicColor,
                    onChanged: s.setUseDynamicColor,
                  ),
                ],
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildLibraryStep(BuildContext context, LumenState s) {
    final scheme = Theme.of(context).colorScheme;
    return ListView(
      padding: const EdgeInsets.fromLTRB(24, 28, 24, 16),
      children: [
        Icon(Icons.folder_open_rounded, size: 48, color: scheme.primary),
        const SizedBox(height: 14),
        Text(
          s.isAndroid ? 'Allow access to photos' : 'Choose your folders',
          textAlign: TextAlign.center,
          style: Theme.of(context).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
        ),
        const SizedBox(height: 6),
        Text(
          s.isAndroid
              ? 'Grant access so Lumen can show and organize your device photos and videos.'
              : 'Pick the folders Lumen should watch. You can add or remove folders later in Settings.',
          textAlign: TextAlign.center,
          style: Theme.of(context).textTheme.bodyMedium?.copyWith(color: scheme.onSurfaceVariant),
        ),
        const SizedBox(height: 22),
        if (s.isAndroid)
          Card(
            child: Padding(
              padding: const EdgeInsets.all(18),
              child: Column(
                children: [
                  Icon(
                    s.mediaPermissionGranted
                        ? Icons.check_circle_rounded
                        : Icons.photo_library_outlined,
                    size: 40,
                    color: s.mediaPermissionGranted ? scheme.primary : scheme.onSurfaceVariant,
                  ),
                  const SizedBox(height: 10),
                  Text(
                    s.mediaPermissionGranted ? 'Media access granted' : 'Media access needed',
                    style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600),
                  ),
                  const SizedBox(height: 6),
                  Text(
                    s.mediaPermissionGranted
                        ? 'Lumen will index DCIM, Pictures, and Downloads automatically.'
                        : 'Your photos stay strictly on your phone.',
                    textAlign: TextAlign.center,
                    style: Theme.of(context).textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
                  ),
                  const SizedBox(height: 14),
                  if (!s.mediaPermissionGranted)
                    FilledButton.icon(
                      icon: const Icon(Icons.perm_media_outlined),
                      label: const Text('Grant Media Access'),
                      onPressed: s.requestAndroidMediaPermission,
                    ),
                ],
              ),
            ),
          )
        else
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  if (_linuxDefaultPictures != null &&
                      !s.watchedDirs.contains(_linuxDefaultPictures)) ...[
                    OutlinedButton.icon(
                      icon: const Icon(Icons.add_rounded),
                      label: Text('Add $_linuxDefaultPictures'),
                      onPressed: () => s.addWatchedDir(_linuxDefaultPictures!),
                    ),
                    const SizedBox(height: 10),
                  ],
                  if (s.watchedDirs.isEmpty)
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 12),
                      child: Text(
                        'No folders selected yet.',
                        textAlign: TextAlign.center,
                        style: Theme.of(context).textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
                      ),
                    )
                  else
                    for (final dir in s.watchedDirs)
                      ListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        leading: const Icon(Icons.folder_outlined),
                        title: Text(dir, overflow: TextOverflow.ellipsis),
                        trailing: IconButton(
                          tooltip: 'Remove',
                          icon: const Icon(Icons.close_rounded, size: 18),
                          onPressed: () => s.removeWatchedDir(dir),
                        ),
                      ),
                  const SizedBox(height: 10),
                  TextField(
                    controller: _dirCtrl,
                    decoration: const InputDecoration(hintText: '/home/user/Pictures'),
                    onSubmitted: (v) async {
                      await s.addWatchedDir(v);
                      _dirCtrl.clear();
                    },
                  ),
                  const SizedBox(height: 10),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      FilledButton.tonalIcon(
                        icon: const Icon(Icons.folder_open_rounded, size: 18),
                        label: const Text('Browse...'),
                        onPressed: s.browseAndAddFolder,
                      ),
                      FilledButton(
                        onPressed: () async {
                          await s.addWatchedDir(_dirCtrl.text);
                          _dirCtrl.clear();
                        },
                        child: const Text('Add Folder'),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
      ],
    );
  }

  Widget _buildModelsStep(BuildContext context, LumenState s, double totalMb) {
    final scheme = Theme.of(context).colorScheme;
    final searchModel = _findModel(s.models, _selectedSearchId);
    final faceModel = _findModel(s.models, _selectedFaceId);
    final ocrModel = _findModel(s.models, 'ocr-core');

    return ListView(
      padding: const EdgeInsets.fromLTRB(24, 24, 24, 16),
      children: [
        Icon(Icons.auto_awesome_rounded, size: 44, color: scheme.primary),
        const SizedBox(height: 12),
        Text(
          'Optional AI features',
          textAlign: TextAlign.center,
          style: Theme.of(context).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
        ),
        const SizedBox(height: 6),
        Text(
          'Downloads run in the background right after you enter Lumen. You can skip or change these anytime in Settings.',
          textAlign: TextAlign.center,
          style: Theme.of(context).textTheme.bodyMedium?.copyWith(color: scheme.onSurfaceVariant),
        ),
        const SizedBox(height: 18),

        // Smart Search (EG2 pre-checked)
        if (searchModel != null)
          _ModelChoiceCard(
            checked: _enableSearch || searchModel.installed,
            installed: searchModel.installed,
            title: 'Smart Search — ${searchModel.displayName}',
            subtitle: searchModel.description,
            sizeLabel: searchModel.sizeLabel,
            onToggle: searchModel.installed
                ? null
                : (v) => setState(() => _enableSearch = v),
            footer: Wrap(
              spacing: 6,
              runSpacing: 4,
              children: [
                for (final (id, label) in [
                  ('embeddinggemma-2', 'EG2 (Best)'),
                  ('siglip2-patch32-256-w8a8', 'SigLIP 2'),
                  ('clip-vit-b32', 'CLIP (Tiny)'),
                ])
                  ChoiceChip(
                    label: Text(label),
                    visualDensity: VisualDensity.compact,
                    selected: _selectedSearchId == id,
                    onSelected: (_) => setState(() {
                      _selectedSearchId = id;
                      _enableSearch = true;
                    }),
                  ),
              ],
            ),
          ),
        const SizedBox(height: 10),

        // Face Grouping
        if (faceModel != null)
          _ModelChoiceCard(
            checked: _enableFaces || faceModel.installed,
            installed: faceModel.installed,
            title: 'Face Grouping (${_selectedFaceId == 'face-accurate' ? 'High Accuracy' : 'Balanced'})',
            subtitle: faceModel.description,
            sizeLabel: faceModel.sizeLabel,
            onToggle: faceModel.installed
                ? null
                : (v) => setState(() => _enableFaces = v),
            footer: Wrap(
              spacing: 6,
              runSpacing: 4,
              children: [
                for (final (id, label) in [
                  ('face-balanced', 'Balanced'),
                  ('face-accurate', 'High Accuracy'),
                ])
                  ChoiceChip(
                    label: Text(label),
                    visualDensity: VisualDensity.compact,
                    selected: _selectedFaceId == id,
                    onSelected: (_) => setState(() {
                      _selectedFaceId = id;
                      _enableFaces = true;
                    }),
                  ),
              ],
            ),
          ),
        const SizedBox(height: 10),

        // OCR
        if (ocrModel != null)
          _ModelChoiceCard(
            checked: _enableOcr || ocrModel.installed,
            installed: ocrModel.installed,
            title: ocrModel.displayName,
            subtitle: ocrModel.description,
            sizeLabel: ocrModel.sizeLabel,
            onToggle: ocrModel.installed
                ? null
                : (v) => setState(() => _enableOcr = v),
          ),
        const SizedBox(height: 14),
        Builder(
          builder: (context) {
            final allInstalled = (searchModel?.installed ?? true) &&
                (faceModel?.installed ?? true) &&
                (ocrModel?.installed ?? true);
            final anySelectedInstalled =
                (_enableSearch && (searchModel?.installed ?? false)) ||
                (_enableFaces && (faceModel?.installed ?? false)) ||
                (_enableOcr && (ocrModel?.installed ?? false));
            final footerText = totalMb > 0
                ? 'Estimated download: ${totalMb.toStringAsFixed(0)} MB'
                : (allInstalled
                    ? 'All AI models are already installed and ready.'
                    : (anySelectedInstalled
                        ? 'Selected models are already installed.'
                        : 'No downloads selected — works as a fast gallery.'));
            return Row(
              children: [
                Expanded(
                  child: Text(
                    footerText,
                    style: Theme.of(context)
                        .textTheme
                        .bodySmall
                        ?.copyWith(color: scheme.onSurfaceVariant),
                  ),
                ),
                if (totalMb > 0)
                  TextButton(
                    onPressed: () => _finish(s, skipModels: true),
                    child: const Text('Skip for now'),
                  ),
              ],
            );
          },
        ),
      ],
    );
  }
}

class _HighlightRow extends StatelessWidget {
  const _HighlightRow({
    required this.icon,
    required this.title,
    required this.subtitle,
  });

  final IconData icon;
  final String title;
  final String subtitle;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: [
        Icon(icon, color: scheme.primary, size: 24),
        const SizedBox(width: 14),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(title, style: Theme.of(context).textTheme.titleSmall?.copyWith(fontWeight: FontWeight.w600)),
              const SizedBox(height: 2),
              Text(
                subtitle,
                style: Theme.of(context).textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _ModelChoiceCard extends StatelessWidget {
  const _ModelChoiceCard({
    required this.checked,
    required this.installed,
    required this.title,
    required this.subtitle,
    required this.sizeLabel,
    required this.onToggle,
    this.footer,
  });

  final bool checked;
  final bool installed;
  final String title;
  final String subtitle;
  final String sizeLabel;
  final ValueChanged<bool>? onToggle;
  final Widget? footer;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Card(
      color: checked ? scheme.secondaryContainer.withValues(alpha: 0.42) : null,
      child: InkWell(
        borderRadius: BorderRadius.circular(16),
        onTap: onToggle != null ? () => onToggle!(!checked) : null,
        child: Padding(
          padding: const EdgeInsets.all(14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Checkbox(
                    value: checked,
                    onChanged: onToggle != null ? (v) => onToggle!(v ?? false) : null,
                  ),
                  const SizedBox(width: 4),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Wrap(
                          spacing: 6,
                          crossAxisAlignment: WrapCrossAlignment.center,
                          children: [
                            Text(title, style: const TextStyle(fontWeight: FontWeight.w600)),
                            if (sizeLabel.isNotEmpty)
                              Text(
                                sizeLabel,
                                style: Theme.of(context).textTheme.labelSmall?.copyWith(
                                      color: scheme.onSurfaceVariant,
                                    ),
                              ),
                            if (installed)
                              Container(
                                padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                decoration: BoxDecoration(
                                  color: scheme.primaryContainer,
                                  borderRadius: BorderRadius.circular(999),
                                ),
                                child: Text(
                                  'Installed',
                                  style: TextStyle(fontSize: 10, color: scheme.onPrimaryContainer),
                                ),
                              ),
                          ],
                        ),
                        const SizedBox(height: 2),
                        Text(
                          subtitle,
                          style: Theme.of(context).textTheme.bodySmall?.copyWith(
                                color: scheme.onSurfaceVariant,
                              ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              if (footer != null) ...[
                const SizedBox(height: 8),
                Padding(
                  padding: const EdgeInsets.only(left: 12),
                  child: footer!,
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
