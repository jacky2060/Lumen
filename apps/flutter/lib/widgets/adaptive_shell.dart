import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';

import '../state/lumen_state.dart';
import '../theme/lumen_theme.dart';
import '../views/categories_view.dart';
import '../views/duplicates_view.dart';
import '../views/library_view.dart';
import '../views/onboarding_view.dart';
import '../views/people_view.dart';
import '../views/search_view.dart';
import '../views/settings_view.dart';
import '../views/timeline_view.dart';
import '../views/viewer_overlay.dart';
import '../widgets/inline_header_progress.dart';

class AdaptiveShell extends StatelessWidget {
  const AdaptiveShell({super.key});

  @override
  Widget build(BuildContext context) {
    final s = context.watch<LumenState>();

    if (!s.initialized) {
      return const Scaffold(
        body: Center(child: CircularProgressIndicator()),
      );
    }

    if (!s.onboardingCompleted) {
      return const OnboardingView();
    }

    return PopScope(
      canPop: false,
      onPopInvokedWithResult: (didPop, _) {
        if (didPop) return;
        final handled = s.handleBack();
        if (!handled) {
          SystemNavigator.pop();
        }
      },
      child: LayoutBuilder(
        builder: (context, constraints) {
          final width = constraints.maxWidth;
          final isCompact = width < AppBreakpoints.compactMax;
          final isExpanded = width >= AppBreakpoints.mediumMax;
          final bottomClearance = isCompact ? 16.0 : 18.0;

          final content = switch (s.activeTab) {
            LumenTab.timeline => TimelineView(
                isCompact: isCompact,
                bottomClearance: bottomClearance,
                showInlineHeader: !isExpanded,
              ),
            LumenTab.search => SearchView(isCompact: isCompact, bottomClearance: bottomClearance),
            LumenTab.people => PeopleView(isCompact: isCompact, bottomClearance: bottomClearance),
            LumenTab.albums => CategoriesView(isCompact: isCompact, bottomClearance: bottomClearance),
            LumenTab.categories => CategoriesView(isCompact: isCompact, bottomClearance: bottomClearance),
            LumenTab.duplicates => DuplicatesView(isCompact: isCompact, bottomClearance: bottomClearance),
            LumenTab.settings => SettingsView(isCompact: isCompact, bottomClearance: bottomClearance),
            LumenTab.library => LibraryView(isCompact: isCompact, bottomClearance: bottomClearance),
          };

          final showBottomNav = isCompact && !s.viewerOpen && !s.isSelectionMode;
          final navIndex = switch (s.activeTab) {
            LumenTab.timeline => 0,
            LumenTab.search => 2,
            _ => 1,
          };

          return Scaffold(
            bottomNavigationBar: showBottomNav
                ? DecoratedBox(
                    decoration: BoxDecoration(
                      border: Border(
                        top: BorderSide(
                          color: Theme.of(context).colorScheme.outlineVariant.withValues(alpha: 0.35),
                        ),
                      ),
                    ),
                    child: NavigationBar(
                      selectedIndex: navIndex,
                      onDestinationSelected: (idx) {
                        switch (idx) {
                          case 0:
                            s.navigate(LumenTab.timeline);
                          case 1:
                            s.navigate(LumenTab.library);
                          case 2:
                            s.navigate(LumenTab.search);
                        }
                      },
                      destinations: const [
                        NavigationDestination(
                          icon: Icon(Icons.photo_outlined),
                          selectedIcon: Icon(Icons.photo_rounded),
                          label: 'Photos',
                        ),
                        NavigationDestination(
                          icon: Icon(Icons.grid_view_outlined),
                          selectedIcon: Icon(Icons.grid_view_rounded),
                          label: 'Library',
                        ),
                        NavigationDestination(
                          icon: Icon(Icons.search_rounded),
                          selectedIcon: Icon(Icons.search_rounded),
                          label: 'Search',
                        ),
                      ],
                    ),
                  )
                : null,
            body: Stack(
              children: [
                ExcludeFocus(
                  excluding: s.viewerOpen,
                  child: IgnorePointer(
                    ignoring: s.viewerOpen,
                    child: SafeArea(
                      bottom: !showBottomNav,
                      child: Row(
                        children: [
                          if (!isCompact)
                            _Rail(
                              expanded: isExpanded,
                              state: s,
                            ),
                          Expanded(
                            child: Stack(
                              children: [
                                Positioned.fill(child: content),
                                if (s.errorBanner.isNotEmpty || s.toastText.isNotEmpty)
                                  Positioned(
                                    top: 0,
                                    left: 0,
                                    right: 0,
                                    child: Column(
                                      mainAxisSize: MainAxisSize.min,
                                      children: [
                                        if (s.errorBanner.isNotEmpty)
                                          _ErrorBanner(
                                            message: s.errorBanner,
                                            onDismiss: s.dismissError,
                                          ),
                                        if (s.toastText.isNotEmpty && s.errorBanner.isEmpty)
                                          _ToastBanner(
                                            message: s.toastText,
                                            actionLabel: s.toastActionLabel,
                                            onAction: s.onToastAction,
                                            onDismiss: s.clearToast,
                                          ),
                                      ],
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

                // Full-screen Viewer overlay
                if (s.viewerOpen) const Positioned.fill(child: ViewerOverlay()),
              ],
            ),
          );
        },
      ),
    );
  }
}

class _Rail extends StatelessWidget {
  const _Rail({required this.expanded, required this.state});

  final bool expanded;
  final LumenState state;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    const tabs = [
      (LumenTab.timeline, Icons.photo_outlined, 'Photos'),
      (LumenTab.search, Icons.search_rounded, 'Search'),
      (LumenTab.library, Icons.grid_view_rounded, 'Library'),
      (LumenTab.albums, Icons.photo_album_outlined, 'Albums'),
      (LumenTab.categories, Icons.category_outlined, 'Categories'),
      (LumenTab.people, Icons.people_outline_rounded, 'People'),
      (LumenTab.duplicates, Icons.content_copy_rounded, 'Duplicates'),
      (LumenTab.settings, Icons.settings_rounded, 'Settings'),
    ];
    final selectedIdx = tabs.indexWhere((t) => t.$1 == state.activeTab).clamp(0, tabs.length - 1);

    return Container(
      decoration: BoxDecoration(
        color: scheme.surfaceContainerLow,
        border: Border(right: BorderSide(color: scheme.outlineVariant.withValues(alpha: 0.4))),
      ),
      width: expanded ? AppBreakpoints.railExpandedWidth : AppBreakpoints.railMediumWidth,
      child: expanded
          ? LayoutBuilder(
              builder: (context, constraints) {
                final compactHeight = constraints.maxHeight < 520;
                return SingleChildScrollView(
                  child: ConstrainedBox(
                    constraints: BoxConstraints(minHeight: constraints.maxHeight),
                    child: IntrinsicHeight(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Padding(
                            padding: EdgeInsets.fromLTRB(
                              16,
                              compactHeight ? 10 : 16,
                              16,
                              compactHeight ? 6 : 8,
                            ),
                            child: Row(
                              children: [
                                Icon(Icons.auto_awesome_rounded, color: scheme.primary),
                                const SizedBox(width: 8),
                                Text(
                                  'Lumen',
                                  style: Theme.of(context)
                                      .textTheme
                                      .titleLarge
                                      ?.copyWith(fontWeight: FontWeight.w700),
                                ),
                              ],
                            ),
                          ),
                          for (final (i, t) in tabs.indexed)
                            Padding(
                              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 2),
                              child: Material(
                                color: i == selectedIdx
                                    ? scheme.secondaryContainer
                                    : Colors.transparent,
                                borderRadius: BorderRadius.circular(999),
                                child: InkWell(
                                  borderRadius: BorderRadius.circular(999),
                                  onTap: () => state.navigate(t.$1),
                                  child: Padding(
                                    padding: EdgeInsets.symmetric(
                                      horizontal: 14,
                                      vertical: compactHeight ? 8 : 11,
                                    ),
                                    child: Row(
                                      children: [
                                        Icon(
                                          t.$2,
                                          size: 20,
                                          color: i == selectedIdx
                                              ? scheme.onSecondaryContainer
                                              : scheme.onSurfaceVariant,
                                        ),
                                        const SizedBox(width: 12),
                                        Expanded(
                                          child: Text(
                                            t.$3,
                                            overflow: TextOverflow.ellipsis,
                                            style: Theme.of(context).textTheme.labelLarge?.copyWith(
                                                  color: i == selectedIdx
                                                      ? scheme.onSecondaryContainer
                                                      : scheme.onSurfaceVariant,
                                                  fontWeight: i == selectedIdx
                                                      ? FontWeight.w600
                                                      : FontWeight.w500,
                                                ),
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          const Spacer(),
                          if (state.downloadActive)
                            Padding(
                              padding: const EdgeInsets.fromLTRB(12, 4, 12, 0),
                              child: _ProgressStrip(
                                title: 'Downloading',
                                progress: state.downloadProgress,
                                subtitle: state.downloadLabel,
                                compact: true,
                                margin: EdgeInsets.zero,
                              ),
                            ),
                          if (state.scanActive)
                            Padding(
                              padding: const EdgeInsets.fromLTRB(12, 4, 12, 0),
                              child: _ProgressStrip(
                                title: state.scanPhase,
                                countLabel: state.scanTotal > 0
                                    ? '${state.scanDone} / ${state.scanTotal}'
                                    : '',
                                progress: state.scanProgress,
                                subtitle: state.scanCurrentFile,
                                stopping: state.scanStopping,
                                onCancel: state.cancelScan,
                                compact: true,
                                margin: EdgeInsets.zero,
                              ),
                            ),
                          Padding(
                            padding: const EdgeInsets.all(12),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: [
                                FilledButton.tonalIcon(
                                  icon: const Icon(Icons.radar_rounded, size: 18),
                                  label: const Text('Scan All'),
                                  onPressed: state.scanActive ? null : state.runScanAll,
                                ),
                                const SizedBox(height: 6),
                                Text(
                                  state.statsSummary,
                                  textAlign: TextAlign.center,
                                  style: Theme.of(context)
                                      .textTheme
                                      .labelSmall
                                      ?.copyWith(color: scheme.onSurfaceVariant),
                                ),
                                Text(
                                  state.watcherStatus,
                                  textAlign: TextAlign.center,
                                  style: Theme.of(context)
                                      .textTheme
                                      .labelSmall
                                      ?.copyWith(color: scheme.onSurfaceVariant),
                                ),
                              ],
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                );
              },
            )
          : Column(
              children: [
                Padding(
                  padding: const EdgeInsets.fromLTRB(8, 16, 8, 8),
                  child: Icon(Icons.auto_awesome_rounded, color: scheme.primary),
                ),
                Expanded(
                  child: SingleChildScrollView(
                    child: Column(
                      children: [
                        for (final (i, t) in tabs.indexed)
                          Padding(
                            padding: const EdgeInsets.symmetric(vertical: 4),
                            child: IconButton(
                              tooltip: t.$3,
                              isSelected: i == selectedIdx,
                              style: IconButton.styleFrom(
                                backgroundColor:
                                    i == selectedIdx ? scheme.secondaryContainer : null,
                                foregroundColor: i == selectedIdx
                                    ? scheme.onSecondaryContainer
                                    : scheme.onSurfaceVariant,
                              ),
                              icon: Icon(t.$2),
                              onPressed: () => state.navigate(t.$1),
                            ),
                          ),
                      ],
                    ),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.only(bottom: 12),
                  child: (state.scanActive || state.downloadActive)
                      ? IconButton.filledTonal(
                          tooltip: state.scanActive
                              ? '${state.scanStopping ? 'Stopping…' : (state.scanPhase.isNotEmpty ? state.scanPhase : 'Scanning')}'
                                  '${state.scanTotal > 0 ? ' (${state.scanDone}/${state.scanTotal})' : ''}'
                              : 'Downloading'
                                  '${state.downloadProgress > 0 ? ' (${(state.downloadProgress * 100).round()}%)' : ''}',
                          onPressed: () =>
                              InlineHeaderProgress.showProgressSheet(context, state),
                          icon: SizedBox(
                            width: 22,
                            height: 22,
                            child: CircularProgressIndicator(
                              strokeWidth: 2.5,
                              value: (state.scanActive
                                          ? state.scanProgress
                                          : state.downloadProgress) >
                                      0
                                  ? (state.scanActive
                                      ? state.scanProgress
                                      : state.downloadProgress)
                                  : null,
                            ),
                          ),
                        )
                      : IconButton.filledTonal(
                          tooltip: 'Scan All',
                          icon: const Icon(Icons.radar_rounded),
                          onPressed: state.runScanAll,
                        ),
                ),
              ],
            ),
    );
  }
}

class _ErrorBanner extends StatelessWidget {
  const _ErrorBanner({required this.message, required this.onDismiss});
  final String message;
  final VoidCallback onDismiss;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Dismissible(
      key: ValueKey('err_$message'),
      onDismissed: (_) => onDismiss(),
      child: Container(
        margin: const EdgeInsets.fromLTRB(10, 8, 10, 0),
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
        decoration: BoxDecoration(
          color: scheme.errorContainer,
          borderRadius: BorderRadius.circular(10),
          border: Border.all(color: scheme.error.withValues(alpha: 0.35)),
        ),
        child: Row(
          children: [
            Icon(Icons.error_outline_rounded, size: 18, color: scheme.onErrorContainer),
            const SizedBox(width: 8),
            Expanded(
              child: Text(message, style: TextStyle(color: scheme.onErrorContainer, fontSize: 12)),
            ),
            IconButton(
              visualDensity: VisualDensity.compact,
              icon: Icon(Icons.close_rounded, size: 18, color: scheme.onErrorContainer),
              onPressed: onDismiss,
            ),
          ],
        ),
      ),
    );
  }
}

class _ToastBanner extends StatelessWidget {
  const _ToastBanner({
    required this.message,
    required this.onDismiss,
    this.actionLabel = '',
    this.onAction,
  });
  final String message;
  final VoidCallback onDismiss;
  final String actionLabel;
  final VoidCallback? onAction;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Dismissible(
      key: ValueKey('toast_$message'),
      onDismissed: (_) => onDismiss(),
      child: Container(
        margin: const EdgeInsets.fromLTRB(10, 8, 10, 0),
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
        decoration: BoxDecoration(
          color: scheme.surfaceContainerHigh,
          borderRadius: BorderRadius.circular(10),
          border: Border.all(color: scheme.outlineVariant.withValues(alpha: 0.65)),
        ),
        child: Row(
          children: [
            Expanded(child: Text(message, style: const TextStyle(fontSize: 12))),
            if (actionLabel.isNotEmpty && onAction != null)
              TextButton(onPressed: onAction, child: Text(actionLabel)),
            TextButton(onPressed: onDismiss, child: const Text('Dismiss')),
          ],
        ),
      ),
    );
  }
}

class _ProgressStrip extends StatelessWidget {
  const _ProgressStrip({
    required this.title,
    required this.progress,
    required this.subtitle,
    this.countLabel = '',
    this.compact = false,
    this.margin = const EdgeInsets.fromLTRB(10, 6, 10, 0),
    this.stopping = false,
    this.onCancel,
  });

  final String title;
  final double progress;
  final String subtitle;
  final String countLabel;
  final bool compact;
  final EdgeInsetsGeometry margin;
  final bool stopping;
  final VoidCallback? onCancel;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final headerTitle = (!compact && countLabel.isNotEmpty) ? '$title ($countLabel)' : title;
    final infoColumn = Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(
          headerTitle,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
        ),
        if (compact && countLabel.isNotEmpty) ...[
          const SizedBox(height: 2),
          Text(
            countLabel,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(
              fontSize: 11,
              color: scheme.onSurfaceVariant,
              fontFeatures: const [FontFeature.tabularFigures()],
            ),
          ),
        ],
        const SizedBox(height: 5),
        LinearProgressIndicator(value: progress > 0 ? progress : null),
        if (subtitle.isNotEmpty) ...[
          const SizedBox(height: 3),
          Text(
            subtitle,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(fontSize: 11, color: scheme.onSurfaceVariant),
          ),
        ],
      ],
    );
    return Container(
      margin: margin,
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: scheme.surfaceContainerHigh,
        borderRadius: BorderRadius.circular(12),
      ),
      child: compact
          ? Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                infoColumn,
                if (onCancel != null) ...[
                  const SizedBox(height: 6),
                  Align(
                    alignment: Alignment.centerRight,
                    child: FilledButton.tonal(
                      style: FilledButton.styleFrom(
                        visualDensity: VisualDensity.compact,
                        minimumSize: const Size(0, 32),
                        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                      ),
                      onPressed: stopping ? null : onCancel,
                      child: Text(stopping ? 'Stopping…' : 'Stop', style: const TextStyle(fontSize: 12)),
                    ),
                  ),
                ],
              ],
            )
          : Row(
              children: [
                Expanded(child: infoColumn),
                if (onCancel != null) ...[
                  const SizedBox(width: 12),
                  FilledButton.tonal(
                    style: FilledButton.styleFrom(
                      minimumSize: const Size(0, 40),
                      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                      foregroundColor: scheme.error,
                    ),
                    onPressed: stopping ? null : onCancel,
                    child: Text(stopping ? 'Stopping…' : 'Stop', style: const TextStyle(fontWeight: FontWeight.w600)),
                  ),
                ],
              ],
            ),
    );
  }
}
