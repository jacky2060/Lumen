import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../config/constants.dart';
import '../src/rust/api.dart' as rust;
import '../state/lumen_state.dart';

class SettingsView extends StatefulWidget {
  const SettingsView({
    super.key,
    required this.isCompact,
    required this.bottomClearance,
  });

  final bool isCompact;
  final double bottomClearance;

  @override
  State<SettingsView> createState() => _SettingsViewState();
}

class _SettingsViewState extends State<SettingsView> {
  final _dirCtrl = TextEditingController();
  late TextEditingController _urlCtrl;
  late TextEditingController _secretCtrl;
  bool _hmac = false;
  bool _remoteSearch = false;
  bool _loadedControllers = false;

  @override
  void dispose() {
    _dirCtrl.dispose();
    if (_loadedControllers) {
      _urlCtrl.dispose();
      _secretCtrl.dispose();
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();
    final scheme = Theme.of(context).colorScheme;
    final pad = widget.isCompact ? 10.0 : 18.0;

    if (!_loadedControllers) {
      _urlCtrl = TextEditingController(text: s.handoverUrl);
      _secretCtrl = TextEditingController(text: s.handoverSecret);
      _hmac = s.handoverHmac;
      _remoteSearch = s.handoverRemoteSearch;
      _loadedControllers = true;
    }

    final searchModels = s.models
        .where(
          (m) =>
              m.category == 'search' &&
              (!s.isAndroid || !m.isDesktopHeavy || m.installed) &&
              (!m.deprecated || m.installed || m.engineIndex == s.activeEngineIndex),
        )
        .toList();
    final verifierModels = s.models
        .where(
          (m) =>
              m.category == 'verifier' &&
              (!s.isAndroid || !m.isDesktopHeavy || m.installed) &&
              (!m.deprecated || m.installed || m.id == s.activeVerifierModel),
        )
        .toList();
    final faceModels = s.models.where((m) => m.category == 'face').toList();
    final ocrModels = s.models.where((m) => m.category == 'ocr').toList();
    final cutoutModels = s.models.where((m) => m.category == 'cutout').toList();

    return ListView(
      key: const PageStorageKey('settings_scroll'),
      padding: EdgeInsets.fromLTRB(pad, 10, pad, widget.bottomClearance),
      children: [
        Row(
          children: [
            IconButton(
              tooltip: 'Back to Library',
              icon: const Icon(Icons.arrow_back_rounded),
              onPressed: () => s.navigate(LumenTab.library),
            ),
            Text(
              'Settings',
              style: Theme.of(context).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
            ),
          ],
        ),
        const SizedBox(height: 12),

        // Appearance + Material You dynamic color
        Card(
          child: Padding(
            padding: const EdgeInsets.all(14),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('Appearance', style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600)),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 6,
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
                    subtitle: const Text('Use Android 12+ Material You palette when available'),
                    value: s.useDynamicColor,
                    onChanged: s.setUseDynamicColor,
                  ),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),

        // Smart Scan & Startup
        Card(
          child: Padding(
            padding: const EdgeInsets.all(14),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        'Smart Scan & Startup',
                        style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600),
                      ),
                    ),
                    FilledButton.icon(
                      icon: const Icon(Icons.radar_rounded, size: 18),
                      label: const Text('Scan All'),
                      onPressed: s.scanActive ? null : s.runScanAll,
                    ),
                  ],
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Auto-scan on startup'),
                  subtitle: Text(s.coverageText),
                  value: s.autoRunOnStartup,
                  onChanged: (v) => s.setAutoScanConfig(
                    runOnStartup: v,
                    embedEnabled: s.autoEmbedEnabled,
                    faceEnabled: s.autoFaceEnabled,
                    ocrEnabled: s.autoOcrEnabled,
                    maxPending: s.autoMaxPending,
                  ),
                ),
                Wrap(
                  spacing: 6,
                  runSpacing: 6,
                  children: [
                    FilterChip(
                      label: const Text('Embeddings'),
                      selected: s.autoEmbedEnabled,
                      onSelected: (v) => s.setAutoScanConfig(
                        runOnStartup: s.autoRunOnStartup,
                        embedEnabled: v,
                        faceEnabled: s.autoFaceEnabled,
                        ocrEnabled: s.autoOcrEnabled,
                        maxPending: s.autoMaxPending,
                      ),
                    ),
                    FilterChip(
                      label: const Text('Faces'),
                      selected: s.autoFaceEnabled,
                      onSelected: (v) => s.setAutoScanConfig(
                        runOnStartup: s.autoRunOnStartup,
                        embedEnabled: s.autoEmbedEnabled,
                        faceEnabled: v,
                        ocrEnabled: s.autoOcrEnabled,
                        maxPending: s.autoMaxPending,
                      ),
                    ),
                    FilterChip(
                      label: const Text('OCR'),
                      selected: s.autoOcrEnabled,
                      onSelected: (v) => s.setAutoScanConfig(
                        runOnStartup: s.autoRunOnStartup,
                        embedEnabled: s.autoEmbedEnabled,
                        faceEnabled: s.autoFaceEnabled,
                        ocrEnabled: v,
                        maxPending: s.autoMaxPending,
                      ),
                    ),
                  ],
                ),
                if (s.autoPausedSummary.isNotEmpty) ...[
                  const SizedBox(height: 8),
                  Text(
                    s.autoPausedSummary,
                    style: Theme.of(context).textTheme.bodySmall?.copyWith(color: scheme.error),
                  ),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),

        // Watched Directories
        Card(
          child: Padding(
            padding: const EdgeInsets.all(14),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        'Watched Directories',
                        style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600),
                      ),
                    ),
                    TextButton.icon(
                      icon: const Icon(Icons.refresh_rounded, size: 18),
                      label: const Text('Rescan'),
                      onPressed: s.runScanNow,
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                for (final dir in s.watchedDirs)
                  ListTile(
                    dense: true,
                    contentPadding: EdgeInsets.zero,
                    leading: const Icon(Icons.folder_outlined),
                    title: Text(dir, maxLines: 1, overflow: TextOverflow.ellipsis),
                    trailing: IconButton(
                      tooltip: 'Remove',
                      icon: const Icon(Icons.close_rounded),
                      onPressed: () async {
                        final ok = await showDialog<bool>(
                          context: context,
                          builder: (ctx) => AlertDialog(
                            title: const Text('Remove watched folder?'),
                            content: Text(
                              "Remove '$dir' and its indexed data from Lumen? Your files on disk will not be deleted.",
                            ),
                            actions: [
                              TextButton(
                                onPressed: () => Navigator.pop(ctx, false),
                                child: const Text('Cancel'),
                              ),
                              FilledButton(
                                style: FilledButton.styleFrom(
                                  backgroundColor: Theme.of(ctx).colorScheme.error,
                                ),
                                onPressed: () => Navigator.pop(ctx, true),
                                child: const Text('Remove'),
                              ),
                            ],
                          ),
                        );
                        if (ok == true) {
                          await s.removeWatchedDir(dir);
                        }
                      },
                    ),
                  ),
                const SizedBox(height: 8),
                TextField(
                  controller: _dirCtrl,
                  decoration: InputDecoration(
                    hintText: s.isAndroid ? '/storage/emulated/0/Pictures' : '/path/to/Pictures',
                  ),
                  onSubmitted: (v) async {
                    await s.addWatchedDir(v);
                    _dirCtrl.clear();
                  },
                ),
                const SizedBox(height: 8),
                Wrap(
                  spacing: 8,
                  children: [
                    FilledButton.tonal(onPressed: s.browseAndAddFolder, child: const Text('Browse...')),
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
        const SizedBox(height: 12),

        // Task-grouped Models
        _buildModelGroup(
          context,
          s,
          title: 'Smart Search',
          models: searchModels,
          selectedCheck: (m) => m.engineIndex == s.activeEngineIndex,
          onSelect: (m) => s.setEngineConfig(m.engineIndex, s.eg2MrlIndex, s.epPrefIndex),
          actionLabel: 'Generate Embeddings',
          onAction: () => s.runPipeline(rust.FrbPipelineKind.embed),
          extra: Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                if (s.activeEngineIndex == kEngineEmbeddingGemma2 ||
                    s.activeEngineIndex == kEngineEmbeddingGemma2Gguf) ...[
                  Wrap(
                    spacing: 8,
                    runSpacing: 6,
                    crossAxisAlignment: WrapCrossAlignment.center,
                    children: [
                      const Text('Detail:', style: TextStyle(fontSize: 12)),
                      for (final (idx, lbl) in [(0, 'High'), (1, 'Balanced'), (2, 'Compact')])
                        ChoiceChip(
                          label: Text(lbl),
                          visualDensity: VisualDensity.compact,
                          selected: s.eg2MrlIndex == idx,
                          onSelected: (_) => s.setEngineConfig(s.activeEngineIndex, idx, s.epPrefIndex),
                        ),
                    ],
                  ),
                  const SizedBox(height: 6),
                ],
                if (s.activeEngineIndex == kEngineColQwen35Gguf ||
                    s.activeEngineIndex == kEnginePplxEmbedV2LateGguf) ...[
                  Wrap(
                    spacing: 8,
                    runSpacing: 6,
                    crossAxisAlignment: WrapCrossAlignment.center,
                    children: [
                      const Text('Image tokens:', style: TextStyle(fontSize: 12)),
                      for (final tok in kColQwenTokenOptions)
                        ChoiceChip(
                          label: Text('$tok'),
                          visualDensity: VisualDensity.compact,
                          selected: s.colqwenImageMaxTokens == tok,
                          onSelected: (_) => s.setColQwenMaxTokens(tok),
                        ),
                    ],
                  ),
                  const SizedBox(height: 6),
                ],
                Wrap(
                  spacing: 8,
                  runSpacing: 6,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    const Text('Processor:', style: TextStyle(fontSize: 12)),
                    for (final (idx, lbl) in (s.isAndroid &&
                            s.activeEngineIndex != kEngineEmbeddingGemma2Gguf &&
                            s.activeEngineIndex != kEngineColQwen35Gguf &&
                            s.activeEngineIndex != kEnginePplxEmbedV2LateGguf)
                        ? [
                            (kEpAutoOrGpu, 'Auto'),
                            (kEpCpuOnly, 'CPU Only'),
                            (kEpAndroidWebGpu, 'WebGPU (Experimental)'),
                          ]
                        : [
                            (kEpAutoOrGpu, 'Auto / GPU'),
                            (kEpCpuOnly, 'CPU Only'),
                          ])
                      ChoiceChip(
                        label: Text(lbl),
                        visualDensity: VisualDensity.compact,
                        selected: (idx == kEpAutoOrGpu && s.epPrefIndex == kEpAndroidWebGpu &&
                                (s.activeEngineIndex == kEngineEmbeddingGemma2Gguf ||
                                    s.activeEngineIndex == kEngineColQwen35Gguf ||
                                    s.activeEngineIndex == kEnginePplxEmbedV2LateGguf)) ||
                            s.epPrefIndex == idx,
                        onSelected: (_) => s.setEngineConfig(s.activeEngineIndex, s.eg2MrlIndex, idx),
                      ),
                  ],
                ),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 8,
                  runSpacing: 4,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    Text(
                      '${s.embeddedCount} / ${s.totalEmbeddable} indexed',
                      style: Theme.of(context).textTheme.bodySmall?.copyWith(
                            color: scheme.onSurfaceVariant,
                          ),
                    ),
                    TextButton.icon(
                      style: TextButton.styleFrom(
                        foregroundColor: scheme.error,
                        visualDensity: VisualDensity.compact,
                        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                      ),
                      icon: const Icon(Icons.delete_sweep_outlined, size: 16),
                      label: const Text('Clear Embeddings'),
                      onPressed: s.scanActive
                          ? null
                          : () async {
                              final activeName = searchModels
                                  .where((m) => m.engineIndex == s.activeEngineIndex)
                                  .map((m) => m.displayName)
                                  .firstOrNull;
                              final choice = await showDialog<bool>(
                                context: context,
                                builder: (ctx) => AlertDialog(
                                  title: const Text('Clear stored embeddings?'),
                                  content: Text(
                                    'Removes stored search vectors${activeName != null ? " (current: $activeName)" : ""} '
                                    'and automatic category scores so you can re-embed from scratch.\n\n'
                                    'Your photos, albums, favorites, faces, OCR text, and manual categories are kept.',
                                  ),
                                  actions: [
                                    TextButton(
                                      onPressed: () => Navigator.pop(ctx),
                                      child: const Text('Cancel'),
                                    ),
                                    OutlinedButton(
                                      onPressed: () => Navigator.pop(ctx, false),
                                      child: const Text('Current model'),
                                    ),
                                    FilledButton(
                                      style: FilledButton.styleFrom(
                                        backgroundColor: Theme.of(ctx).colorScheme.error,
                                        foregroundColor: Theme.of(ctx).colorScheme.onError,
                                      ),
                                      onPressed: () => Navigator.pop(ctx, true),
                                      child: const Text('All models'),
                                    ),
                                  ],
                                ),
                              );
                              if (choice != null) {
                                await s.clearEmbeddings(allModels: choice);
                              }
                            },
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),

        if (verifierModels.isNotEmpty) ...[
          _buildModelGroup(
            context,
            s,
            title: 'Search Verifier (Desktop / High-RAM)',
            models: verifierModels,
            selectedCheck: (m) {
              if (s.activeVerifierModel.isNotEmpty) {
                return m.id == s.activeVerifierModel;
              }
              final hasOmni = verifierModels.any((v) => v.id == 'd1-omni-2b-gguf' && v.installed);
              final hasLegacy = verifierModels.any((v) => v.id == 'd1-2b-verifier' && v.installed);
              if (hasOmni) return m.id == 'd1-omni-2b-gguf';
              if (hasLegacy) return m.id == 'd1-2b-verifier';
              return m.id == 'd1-omni-2b-gguf';
            },
            onSelect: (m) => s.setVerifierModel(m.id),
            extra: Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  SwitchListTile(
                    contentPadding: EdgeInsets.zero,
                    dense: true,
                    title: const Text('Verify search results'),
                    subtitle: Text(
                      'Checks top ${s.d1MaxCandidates} hits one by one and streams matches in place',
                    ),
                    value: s.d1VerifyEnabled && s.d1ModelInstalled,
                    onChanged: s.d1ModelInstalled
                        ? (v) => s.setD1Config(
                              enabled: v,
                              threshold: s.d1Threshold,
                              maxCandidates: s.d1MaxCandidates,
                            )
                        : null,
                  ),
                  Row(
                    children: [
                      const Text('Strictness:', style: TextStyle(fontSize: 12)),
                      Expanded(
                        child: Slider(
                          value: s.d1Threshold.clamp(kD1ThresholdMin, kD1ThresholdMax),
                          min: kD1ThresholdMin,
                          max: kD1ThresholdMax,
                          divisions: kD1ThresholdDivisions,
                          label: s.d1Threshold.toStringAsFixed(2),
                          onChanged: s.d1ModelInstalled
                              ? (v) => s.setD1Config(
                                    enabled: s.d1VerifyEnabled,
                                    threshold: v,
                                    maxCandidates: s.d1MaxCandidates,
                                  )
                              : null,
                        ),
                      ),
                      Text(
                        s.d1Threshold.toStringAsFixed(2),
                        style: const TextStyle(fontSize: 12),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
        ],

        _buildModelGroup(
          context,
          s,
          title: 'Face Grouping',
          models: faceModels,
          selectedCheck: (m) => m.id == s.activeFaceModel,
          onSelect: (m) => s.setFaceModel(m.id),
          actionLabel: 'Scan Faces',
          onAction: () => s.runPipeline(rust.FrbPipelineKind.face),
          extra: Padding(
            padding: const EdgeInsets.only(top: 8),
            child: Align(
              alignment: Alignment.centerLeft,
              child: OutlinedButton.icon(
                icon: const Icon(Icons.refresh_rounded, size: 18),
                label: const Text('Rebuild face groups'),
                onPressed: (s.scanActive || s.downloadActive) ? null : s.reclusterPeople,
              ),
            ),
          ),
        ),
        const SizedBox(height: 12),

        _buildModelGroup(
          context,
          s,
          title: 'OCR',
          models: ocrModels,
          actionLabel: 'Scan OCR',
          onAction: () => s.runPipeline(rust.FrbPipelineKind.ocr),
        ),
        const SizedBox(height: 12),

        _buildModelGroup(
          context,
          s,
          title: 'Subject Cutout (Coming Soon)',
          models: cutoutModels,
        ),
        const SizedBox(height: 12),

        // ReFra Handover
        Card(
          child: Padding(
            padding: const EdgeInsets.all(14),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('Handover Server', style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600)),
                const SizedBox(height: 8),
                TextField(controller: _urlCtrl, decoration: const InputDecoration(labelText: 'Server URL')),
                const SizedBox(height: 8),
                TextField(
                  controller: _secretCtrl,
                  obscureText: true,
                  decoration: const InputDecoration(labelText: 'Access Secret'),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Use HMAC authentication'),
                  value: _hmac,
                  onChanged: (v) => setState(() => _hmac = v),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Enable remote search'),
                  value: _remoteSearch,
                  onChanged: (v) => setState(() => _remoteSearch = v),
                ),
                Wrap(
                  spacing: 8,
                  children: [
                    FilledButton(
                      onPressed: () => s.saveHandover(_urlCtrl.text, _secretCtrl.text, _hmac, _remoteSearch),
                      child: const Text('Save'),
                    ),
                    FilledButton.tonal(onPressed: s.testHandover, child: const Text('Test Connection')),
                  ],
                ),
                if (s.handoverStatus.isNotEmpty) ...[
                  const SizedBox(height: 8),
                  Text(
                    s.handoverStatus,
                    style: TextStyle(
                      fontSize: 12,
                      color: s.handoverStatusKind == 2
                          ? scheme.error
                          : (s.handoverStatusKind == 1 ? Colors.green : Colors.amber),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        Card(
          child: ListTile(
            leading: Icon(Icons.auto_awesome_outlined, color: scheme.primary),
            title: const Text('Run setup guide again'),
            subtitle: const Text('Re-open the welcome screen for folders, theme, and optional AI models'),
            trailing: const Icon(Icons.chevron_right_rounded),
            onTap: s.reopenOnboarding,
          ),
        ),
        const SizedBox(height: 12),
        Card(
          child: Column(
            children: [
              ListTile(
                leading: Icon(Icons.info_outline_rounded, color: scheme.primary),
                title: const Text('About & Support'),
                subtitle: const Text('github.com/jacky2060/Lumen'),
                trailing: const Icon(Icons.open_in_new_rounded, size: 18),
                onTap: () async {
                  try {
                    await s.platform.openUrl(kRepoUrl);
                  } catch (e) {
                    s.showError('Could not open link: $e');
                  }
                },
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildModelGroup(
    BuildContext context,
    LumenState s, {
    required String title,
    required List<rust.FrbModelInfo> models,
    bool Function(rust.FrbModelInfo)? selectedCheck,
    void Function(rust.FrbModelInfo)? onSelect,
    String? actionLabel,
    VoidCallback? onAction,
    Widget? extra,
  }) {
    final modelBusy = s.downloadActive || s.scanActive;
    final scheme = Theme.of(context).colorScheme;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: Text(title, style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600)),
                ),
                if (actionLabel != null && onAction != null)
                  FilledButton.tonal(onPressed: s.scanActive ? null : onAction, child: Text(actionLabel)),
              ],
            ),
            ?extra,
            const SizedBox(height: 8),
            for (final m in models) ...[
              Container(
                margin: const EdgeInsets.only(bottom: 8),
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: scheme.surfaceContainer,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        if (selectedCheck != null && onSelect != null)
                          IconButton(
                            tooltip: 'Select model',
                            visualDensity: VisualDensity.compact,
                            icon: Icon(
                              selectedCheck(m)
                                  ? Icons.radio_button_checked_rounded
                                  : Icons.radio_button_off_rounded,
                              color: selectedCheck(m)
                                  ? scheme.primary
                                  : scheme.onSurfaceVariant,
                            ),
                            onPressed: modelBusy ? null : () => onSelect(m),
                          ),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Wrap(
                                spacing: 6,
                                crossAxisAlignment: WrapCrossAlignment.center,
                                children: [
                                  Text(m.displayName, style: const TextStyle(fontWeight: FontWeight.w600)),
                                  if (m.sizeLabel.isNotEmpty)
                                    Text(
                                      m.sizeLabel,
                                      style: Theme.of(context).textTheme.labelSmall?.copyWith(
                                            color: scheme.onSurfaceVariant,
                                          ),
                                    ),
                                  if (m.isDesktopHeavy)
                                    Container(
                                      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                      decoration: BoxDecoration(
                                        color: scheme.tertiaryContainer,
                                        borderRadius: BorderRadius.circular(999),
                                      ),
                                      child: Text(
                                        'Desktop / High-RAM',
                                        style: TextStyle(fontSize: 10, color: scheme.onTertiaryContainer),
                                      ),
                                    ),
                                  if (m.deprecated)
                                    Container(
                                      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                      decoration: BoxDecoration(
                                        color: scheme.errorContainer,
                                        borderRadius: BorderRadius.circular(999),
                                      ),
                                      child: Text(
                                        'Deprecated',
                                        style: TextStyle(fontSize: 10, color: scheme.onErrorContainer),
                                      ),
                                    ),
                                  if (m.installed)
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
                              Text(
                                m.description,
                                style: Theme.of(context).textTheme.bodySmall?.copyWith(
                                      color: scheme.onSurfaceVariant,
                                    ),
                              ),
                              if (m.license.isNotEmpty)
                                Padding(
                                  padding: const EdgeInsets.only(top: 2),
                                  child: Text(
                                    'License: ${m.license}',
                                    style: Theme.of(context).textTheme.labelSmall?.copyWith(
                                          color: scheme.outline,
                                        ),
                                  ),
                                ),
                            ],
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 6),
                    Wrap(
                      spacing: 6,
                      runSpacing: 4,
                      children: [
                        if (!m.installed && !m.isLocalOnly)
                          FilledButton.tonal(
                            onPressed: s.downloadActive ? null : () => s.downloadModel(m.id),
                            child: const Text('Download'),
                          ),
                        OutlinedButton(
                          onPressed: modelBusy ? null : () => s.importModel(m.id),
                          child: const Text('Import'),
                        ),
                        if (m.installed)
                          TextButton(
                            style: TextButton.styleFrom(foregroundColor: scheme.error),
                            onPressed: modelBusy
                                ? null
                                : () async {
                              final ok = await showDialog<bool>(
                                context: context,
                                builder: (ctx) => AlertDialog(
                                  title: const Text('Remove model?'),
                                  content: Text("Delete cached files for '${m.id}'?"),
                                  actions: [
                                    TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Cancel')),
                                    FilledButton(
                                      style: FilledButton.styleFrom(backgroundColor: Theme.of(ctx).colorScheme.error),
                                      onPressed: () => Navigator.pop(ctx, true),
                                      child: const Text('Remove'),
                                    ),
                                  ],
                                ),
                              );
                              if (ok == true) await s.removeModel(m.id);
                            },
                            child: const Text('Remove'),
                          ),
                      ],
                    ),
                  ],
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
