#[cfg(not(target_os = "android"))]
use crate::formats::is_supported_extension;
#[cfg(not(target_os = "android"))]
use crate::walker::{build_ignore_set, is_ignored_under};
use crossbeam_channel::Receiver;
#[cfg(not(target_os = "android"))]
use crossbeam_channel::unbounded;
use lumen_core::{LumenError, Result};
#[cfg(not(target_os = "android"))]
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub enum MediaWatchEvent {
    CreatedOrModified(PathBuf),
    Removed(PathBuf),
    Renamed { from: PathBuf, to: PathBuf },
}

/// Live filesystem watcher across multiple directories with ignore glob filtering.
pub struct MediaWatcher {
    #[cfg(not(target_os = "android"))]
    _watcher: RecommendedWatcher,
    pub rx: Receiver<MediaWatchEvent>,
}

impl MediaWatcher {
    #[cfg(not(target_os = "android"))]
    pub fn start(dirs: &[PathBuf], ignore_globs: &[String]) -> Result<Self> {
        let ignore = build_ignore_set(ignore_globs)?;
        let roots: Vec<PathBuf> = dirs.to_vec();
        let (tx, rx) = unbounded();

        let mut watcher =
            notify::recommended_watcher(move |res: notify::Result<Event>| match res {
                Ok(event) => {
                    let paths: Vec<PathBuf> = event
                        .paths
                        .into_iter()
                        .filter(|p| {
                            if !is_supported_extension(p) {
                                return false;
                            }
                            if let Some(root) = roots.iter().find(|r| p.starts_with(r)) {
                                !is_ignored_under(root, p, &ignore)
                            } else {
                                true
                            }
                        })
                        .collect();
                    if paths.is_empty() {
                        return;
                    }
                    match event.kind {
                        EventKind::Create(_) | EventKind::Modify(notify::event::ModifyKind::Data(_)) => {
                            for p in paths {
                                let _ = tx.send(MediaWatchEvent::CreatedOrModified(p));
                            }
                        }
                        EventKind::Modify(notify::event::ModifyKind::Name(_)) if paths.len() == 2 => {
                            let _ = tx.send(MediaWatchEvent::Renamed {
                                from: paths[0].clone(),
                                to: paths[1].clone(),
                            });
                        }
                        EventKind::Modify(notify::event::ModifyKind::Name(_)) => {
                            for p in paths {
                                if p.exists() {
                                    let _ = tx.send(MediaWatchEvent::CreatedOrModified(p));
                                } else {
                                    let _ = tx.send(MediaWatchEvent::Removed(p));
                                }
                            }
                        }
                        EventKind::Remove(_) => {
                            for p in paths {
                                let _ = tx.send(MediaWatchEvent::Removed(p));
                            }
                        }
                        _ => {}
                    }
                }
                Err(err) => {
                    tracing::warn!(error = %err, "filesystem watch error");
                }
            })
            .map_err(|e| LumenError::Watch(e.to_string()))?;

        for dir in dirs {
            if dir.exists() {
                watcher
                    .watch(dir, RecursiveMode::Recursive)
                    .map_err(|e| LumenError::Watch(format!("{}: {e}", dir.display())))?;
            }
        }

        Ok(Self {
            _watcher: watcher,
            rx,
        })
    }

    #[cfg(target_os = "android")]
    pub fn start(_dirs: &[PathBuf], _ignore_globs: &[String]) -> Result<Self> {
        Err(LumenError::Watch(
            "Filesystem watcher is replaced by MediaStore ContentObserver on Android".into(),
        ))
    }
}
