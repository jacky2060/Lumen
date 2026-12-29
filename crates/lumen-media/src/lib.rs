pub mod barcode;
pub mod decode;
pub mod exif_meta;
pub mod file_ops;
pub mod formats;
pub mod hash;
pub mod hooks;
pub mod thumbs;
pub mod video;
pub mod walker;
pub mod watcher;

pub use barcode::{scan_barcodes, DecodedBarcode};
pub use decode::{apply_exif_orientation, decode_image, probe_image_dimensions, DecodedImage};
pub use exif_meta::read_exif_metadata;
pub use file_ops::{
    copy_preserving, move_preserving, rename_preserving, trash_file, trash_files_partial,
};
pub use formats::{classify_path, is_supported_extension, MediaFormat};
pub use hash::sha256_file;
pub use hooks::{load_os_thumbnail, set_media_hooks, MediaHooks};
pub use thumbs::{fast_thumb_key, resolve_thumb_key, ThumbnailCache, ThumbnailKey};
pub use video::{extract_video_frames, extract_video_poster, host_command, probe_video};
pub use walker::{build_ignore_set, walk_media_dirs, DiscoveredFile};
pub use watcher::{MediaWatchEvent, MediaWatcher};
