package io.github.jacky2060.lumen

import android.Manifest
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentUris
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.database.ContentObserver
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.webkit.MimeTypeMap
import androidx.core.content.FileProvider
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayOutputStream
import java.io.File

class MainActivity : FlutterActivity() {
    companion object {
        private const val CHANNEL = "io.github.jacky2060.lumen/platform"
        private const val REQ_TRASH_CONFIRM = 1003
        private const val STATE_PENDING_TRASH_SINGLE = "pending_trash_single"
        private const val STATE_PENDING_TRASH_PATHS = "pending_trash_paths"
        private const val STATE_PENDING_DIRECT_DELETE_PATHS = "pending_direct_delete_paths"

        init {
            // Load ONNX Runtime (CPU + XNNPACK) before Rust's load-dynamic lookup.
            try {
                System.loadLibrary("onnxruntime")
            } catch (_: UnsatisfiedLinkError) {
            }
            try {
                System.loadLibrary("lumen_ffi")
            } catch (_: UnsatisfiedLinkError) {
            }
        }
    }

    private external fun nativeInitHooks()
    private external fun nativeClearHooks()
    private var mediaObserver: ContentObserver? = null
    private var platformChannel: MethodChannel? = null
    private var videoPlayerPlugin: VideoPlayerPlugin? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private val mediaQueryInFlight = java.util.concurrent.atomic.AtomicBoolean(false)
    private val trashPreparing = java.util.concurrent.atomic.AtomicBoolean(false)
    @Volatile
    private var uriCache = java.util.concurrent.ConcurrentHashMap<String, Uri>()
    private var pendingTrashResult: MethodChannel.Result? = null
    private var pendingTrashSingle: Boolean = false
    private var pendingTrashPaths: List<String> = emptyList()
    private var pendingDirectDeletePaths: List<String> = emptyList()
    private val mediaChangeRunnable = Runnable {
        if (hasMediaPermission()) {
            platformChannel?.invokeMethod("onMediaChanged", null)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (savedInstanceState != null) {
            pendingTrashSingle = savedInstanceState.getBoolean(STATE_PENDING_TRASH_SINGLE, false)
            pendingTrashPaths = savedInstanceState.getStringArrayList(STATE_PENDING_TRASH_PATHS) ?: emptyList()
            pendingDirectDeletePaths =
                savedInstanceState.getStringArrayList(STATE_PENDING_DIRECT_DELETE_PATHS) ?: emptyList()
        }
        try {
            nativeInitHooks()
        } catch (_: UnsatisfiedLinkError) {
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        if (pendingTrashPaths.isNotEmpty() || pendingDirectDeletePaths.isNotEmpty()) {
            outState.putBoolean(STATE_PENDING_TRASH_SINGLE, pendingTrashSingle)
            outState.putStringArrayList(STATE_PENDING_TRASH_PATHS, ArrayList(pendingTrashPaths))
            outState.putStringArrayList(
                STATE_PENDING_DIRECT_DELETE_PATHS,
                ArrayList(pendingDirectDeletePaths),
            )
        }
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        val ch = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL)
        platformChannel = ch
        videoPlayerPlugin = VideoPlayerPlugin(
            this,
            flutterEngine.renderer,
            flutterEngine.dartExecutor.binaryMessenger,
        )
        ch.setMethodCallHandler { call, result ->
            when (call.method) {
                "getAppPaths" -> {
                    val data = filesDir.absolutePath
                    val cache = cacheDir.absolutePath
                    // Ensure Android creates no_backup/ with proper ownership & SELinux context.
                    noBackupFilesDir
                    result.success(
                        mapOf(
                            "dataDir" to data,
                            "cacheDir" to cache,
                            "configFile" to File(data, "config.toml").absolutePath,
                        )
                    )
                }
                "hasMediaPermission" -> result.success(hasMediaPermission())
                "getMediaPermissionFlags" -> result.success(mediaPermissionFlags())
                "getPublicMediaDirs" -> result.success(getPublicMediaDirs())
                "queryMediaStoreAssets" -> {
                    if (!mediaQueryInFlight.compareAndSet(false, true)) {
                        result.success(null)
                    } else {
                        Thread {
                            val json = try {
                                queryMediaStoreAssetsJson()
                            } finally {
                                mediaQueryInFlight.set(false)
                            }
                            mainHandler.post {
                                if (!isDestroyed) result.success(json)
                            }
                        }.start()
                    }
                }
                "copyImageToClipboard" -> {
                    val path = call.argument<String>("path")
                    if (path == null) result.error("ARG", "Missing path", null)
                    else {
                        try {
                            copyImageToClipboard(path)
                            result.success(true)
                        } catch (e: Throwable) {
                            result.error("COPY", e.message, null)
                        }
                    }
                }
                "openExternal" -> {
                    val path = call.argument<String>("path")
                    if (path == null) result.error("ARG", "Missing path", null)
                    else {
                        try {
                            openExternal(path)
                            result.success(true)
                        } catch (e: Throwable) {
                            result.error("OPEN", e.message, null)
                        }
                    }
                }
                "openUrl" -> {
                    val url = call.argument<String>("url")
                    if (url == null) result.error("ARG", "Missing url", null)
                    else {
                        try {
                            val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
                                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                            }
                            startActivity(intent)
                            result.success(true)
                        } catch (e: Throwable) {
                            result.error("URL", e.message, null)
                        }
                    }
                }
                "moveToTrash" -> {
                    val path = call.argument<String>("path")
                    if (path == null) result.error("ARG", "Missing path", null)
                    else trashFiles(listOf(path), single = true, result = result)
                }
                "moveManyToTrash" -> {
                    val paths = call.argument<List<String>>("paths")
                    if (paths == null) result.error("ARG", "Missing paths", null)
                    else trashFiles(paths, single = false, result = result)
                }
                else -> result.notImplemented()
            }
        }
        registerMediaObserver()
    }

    @Deprecated("Deprecated in Android Activity API")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_TRASH_CONFIRM) {
            val cb = pendingTrashResult
            val single = pendingTrashSingle
            val mediaPaths = pendingTrashPaths
            val directPaths = pendingDirectDeletePaths
            pendingTrashResult = null
            pendingTrashSingle = false
            pendingTrashPaths = emptyList()
            pendingDirectDeletePaths = emptyList()

            if (resultCode != Activity.RESULT_OK) {
                if (cb != null) {
                    if (single) cb.success(false) else cb.success(emptyList<String>())
                }
                return
            }

            Thread {
                val directDeleted = deleteDirectPaths(directPaths)
                val confirmed = mediaPaths + directDeleted
                for (p in confirmed) {
                    uriCache.remove(p)
                }
                mainHandler.post {
                    if (cb != null) {
                        if (!isDestroyed) {
                            if (single) cb.success(confirmed.isNotEmpty()) else cb.success(confirmed)
                        }
                    } else if (confirmed.isNotEmpty() && !isDestroyed) {
                        // Activity was recreated while the system Trash dialog was open.
                        platformChannel?.invokeMethod("onMediaChanged", null)
                    }
                }
            }.start()
        }
    }

    override fun onDestroy() {
        pendingTrashResult?.let { cb ->
            pendingTrashResult = null
            try {
                cb.error("ACTIVITY_DESTROYED", "Activity destroyed before trash completed", null)
            } catch (_: Throwable) {
            }
        }
        mainHandler.removeCallbacks(mediaChangeRunnable)
        videoPlayerPlugin?.disposePlayer()
        videoPlayerPlugin = null
        mediaObserver?.let { contentResolver.unregisterContentObserver(it) }
        mediaObserver = null
        try {
            nativeClearHooks()
        } catch (_: UnsatisfiedLinkError) {
        }
        super.onDestroy()
    }

    private fun mediaPermissionFlags(): Map<String, Boolean> {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val selected = checkSelfPermission(Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED) == PackageManager.PERMISSION_GRANTED
            val images = checkSelfPermission(Manifest.permission.READ_MEDIA_IMAGES) == PackageManager.PERMISSION_GRANTED || selected
            val videos = checkSelfPermission(Manifest.permission.READ_MEDIA_VIDEO) == PackageManager.PERMISSION_GRANTED || selected
            mapOf("images" to images, "videos" to videos)
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            mapOf(
                "images" to (checkSelfPermission(Manifest.permission.READ_MEDIA_IMAGES) == PackageManager.PERMISSION_GRANTED),
                "videos" to (checkSelfPermission(Manifest.permission.READ_MEDIA_VIDEO) == PackageManager.PERMISSION_GRANTED),
            )
        } else {
            val granted = checkSelfPermission(Manifest.permission.READ_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED
            mapOf("images" to granted, "videos" to granted)
        }
    }

    private fun hasMediaPermission(): Boolean {
        val flags = mediaPermissionFlags()
        return (flags["images"] == true) || (flags["videos"] == true)
    }

    private fun registerMediaObserver() {
        if (mediaObserver != null) return
        val observer = object : ContentObserver(mainHandler) {
            override fun onChange(selfChange: Boolean) {
                mainHandler.removeCallbacks(mediaChangeRunnable)
                mainHandler.postDelayed(mediaChangeRunnable, 1500L)
            }
        }
        mediaObserver = observer
        contentResolver.registerContentObserver(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, true, observer)
        contentResolver.registerContentObserver(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, true, observer)
    }

    private fun getPublicMediaDirs(): List<String> {
        val candidates = listOf(
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DCIM),
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
        )
        return candidates.filter { it.exists() }.map { it.absolutePath }
    }

    private fun queryMediaStoreAssetsJson(): String? {
        val arr = org.json.JSONArray()
        if (!hasMediaPermission()) return null
        val freshCache = java.util.concurrent.ConcurrentHashMap<String, Uri>()
        var queriesSucceeded = 0

        val collections = listOf(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI to false,
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI to true,
        )
            val projection = arrayOf(
                MediaStore.MediaColumns._ID,
                MediaStore.MediaColumns.DATA,
                MediaStore.MediaColumns.MIME_TYPE,
                MediaStore.MediaColumns.SIZE,
                MediaStore.MediaColumns.DATE_MODIFIED,
                MediaStore.MediaColumns.DATE_TAKEN,
                MediaStore.MediaColumns.WIDTH,
                MediaStore.MediaColumns.HEIGHT,
                MediaStore.MediaColumns.DURATION,
                MediaStore.MediaColumns.ORIENTATION,
            )

        for ((uri, isVideo) in collections) {
            try {
                contentResolver.query(
                    uri,
                    projection,
                    null,
                    null,
                    "${MediaStore.MediaColumns.DATE_MODIFIED} DESC",
                )?.use { c ->
                    val idxId = c.getColumnIndex(MediaStore.MediaColumns._ID)
                    val idxData = c.getColumnIndex(MediaStore.MediaColumns.DATA)
                    val idxMime = c.getColumnIndex(MediaStore.MediaColumns.MIME_TYPE)
                    val idxSize = c.getColumnIndex(MediaStore.MediaColumns.SIZE)
                    val idxMod = c.getColumnIndex(MediaStore.MediaColumns.DATE_MODIFIED)
                    val idxTaken = c.getColumnIndex(MediaStore.MediaColumns.DATE_TAKEN)
                    val idxW = c.getColumnIndex(MediaStore.MediaColumns.WIDTH)
                    val idxH = c.getColumnIndex(MediaStore.MediaColumns.HEIGHT)
                    val idxDur = c.getColumnIndex(MediaStore.MediaColumns.DURATION)
                    val idxOri = c.getColumnIndex(MediaStore.MediaColumns.ORIENTATION)
                    while (c.moveToNext()) {
                        val path = if (idxData >= 0) c.getString(idxData) else null
                        if (path.isNullOrBlank()) continue
                        if (idxId >= 0) {
                            freshCache[path] = ContentUris.withAppendedId(uri, c.getLong(idxId))
                        }
                        val mime = (if (idxMime >= 0) c.getString(idxMime) else null)
                            ?: if (isVideo) "video/mp4" else "image/jpeg"
                        val size = if (idxSize >= 0) c.getLong(idxSize).coerceAtLeast(0) else 0L
                        val modSec = if (idxMod >= 0) c.getLong(idxMod) else 0L
                        val takenMs = if (idxTaken >= 0 && !c.isNull(idxTaken)) c.getLong(idxTaken) else 0L
                        val w = if (idxW >= 0 && !c.isNull(idxW)) c.getInt(idxW) else 0
                        val h = if (idxH >= 0 && !c.isNull(idxH)) c.getInt(idxH) else 0
                        val dur = if (idxDur >= 0 && !c.isNull(idxDur)) c.getLong(idxDur) else 0L
                        val ori = if (idxOri >= 0 && !c.isNull(idxOri)) c.getInt(idxOri) else 0
                        val obj = org.json.JSONObject()
                        obj.put("path", path)
                        obj.put("mimeType", mime)
                        obj.put("sizeBytes", size)
                        obj.put("mtimeMs", modSec * 1000L)
                        if (takenMs > 0L) obj.put("capturedAt", takenMs / 1000L)
                        if (w > 0) obj.put("width", w)
                        if (h > 0) obj.put("height", h)
                        if (dur > 0L) obj.put("durationMs", dur)
                        if (ori > 0) obj.put("orientation", ori)
                        arr.put(obj)
                    }
                    queriesSucceeded += 1
                }
            } catch (_: Throwable) {
            }
        }
        if (queriesSucceeded != collections.size) {
            // Do not return a partial snapshot — Dart would prune the failed collection.
            return null
        }
        uriCache = freshCache
        return arr.toString()
    }

    private fun contentUriForFile(path: String): Uri =
        FileProvider.getUriForFile(this, "$packageName.fileprovider", File(path))

    private fun mimeForFile(path: String): String {
        val ext = File(path).extension.lowercase()
        return MimeTypeMap.getSingleton().getMimeTypeFromExtension(ext) ?: "image/*"
    }

    private fun copyImageToClipboard(path: String) {
        val uri = contentUriForFile(path)
        val label = if (mimeForFile(path).startsWith("video/")) "video" else "image"
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newUri(contentResolver, label, uri))
    }

    private fun openExternal(path: String) {
        val uri = contentUriForFile(path)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, mimeForFile(path))
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivity(intent)
    }

    private fun deleteDirectPaths(paths: List<String>): List<String> {
        val deleted = mutableListOf<String>()
        for (path in paths) {
            val uri = queryMediaStoreUri(path)
            val ok = try {
                if (uri != null) contentResolver.delete(uri, null, null) > 0
                else File(path).delete() || !File(path).exists()
            } catch (_: Throwable) {
                false
            }
            if (ok) {
                uriCache.remove(path)
                deleted.add(path)
            }
        }
        return deleted
    }

    private fun trashFiles(paths: List<String>, single: Boolean, result: MethodChannel.Result) {
        if (paths.isEmpty()) {
            if (single) result.success(false) else result.success(emptyList<String>())
            return
        }
        if (pendingTrashResult != null || !trashPreparing.compareAndSet(false, true)) {
            result.error("BUSY", "Another trash confirmation is already in progress", null)
            return
        }

        Thread {
            try {
                val directPaths = mutableListOf<String>()
                val pendingUris = mutableListOf<Uri>()
                val pendingPaths = mutableListOf<String>()

                for (path in paths) {
                    val uri = queryMediaStoreUri(path)
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && uri != null) {
                        pendingUris.add(uri)
                        pendingPaths.add(path)
                    } else {
                        directPaths.add(path)
                    }
                }

                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && pendingUris.isNotEmpty()) {
                    val pi = try {
                        MediaStore.createTrashRequest(contentResolver, pendingUris, true)
                    } catch (_: Throwable) {
                        // Retry once with uncached URIs in case MediaStore IDs changed.
                        for (p in pendingPaths) uriCache.remove(p)
                        val refreshedUris = mutableListOf<Uri>()
                        val refreshedPaths = mutableListOf<String>()
                        for (p in pendingPaths) {
                            val freshUri = queryMediaStoreUri(p)
                            if (freshUri != null) {
                                refreshedUris.add(freshUri)
                                refreshedPaths.add(p)
                            } else {
                                directPaths.add(p)
                            }
                        }
                        pendingPaths.clear()
                        pendingPaths.addAll(refreshedPaths)
                        pendingUris.clear()
                        pendingUris.addAll(refreshedUris)
                        if (pendingUris.isEmpty()) {
                            null
                        } else {
                            MediaStore.createTrashRequest(contentResolver, pendingUris, true)
                        }
                    }

                    if (pi != null) {
                        mainHandler.post {
                            trashPreparing.set(false)
                            if (isDestroyed || isFinishing) {
                                try {
                                    result.error("ACTIVITY_DESTROYED", "Activity is finishing", null)
                                } catch (_: Throwable) {
                                }
                                return@post
                            }
                            try {
                                pendingTrashResult = result
                                pendingTrashSingle = single
                                pendingTrashPaths = pendingPaths.toList()
                                pendingDirectDeletePaths = directPaths.toList()
                                startIntentSenderForResult(
                                    pi.intentSender,
                                    REQ_TRASH_CONFIRM,
                                    null,
                                    0,
                                    0,
                                    0,
                                )
                            } catch (e: Throwable) {
                                pendingTrashResult = null
                                pendingTrashSingle = false
                                pendingTrashPaths = emptyList()
                                pendingDirectDeletePaths = emptyList()
                                result.error("TRASH", e.message, null)
                            }
                        }
                        return@Thread
                    }
                }

                // No MediaStore confirmation dialog needed (pre-R or non-MediaStore files only).
                val deleted = deleteDirectPaths(directPaths)
                mainHandler.post {
                    trashPreparing.set(false)
                    if (!isDestroyed) {
                        if (single) result.success(deleted.isNotEmpty()) else result.success(deleted)
                    }
                }
            } catch (e: Throwable) {
                mainHandler.post {
                    trashPreparing.set(false)
                    if (!isDestroyed) {
                        result.error("TRASH", e.message, null)
                    }
                }
            }
        }.start()
    }

    private fun queryMediaStoreUri(path: String): Uri? {
        uriCache[path]?.let { return it }
        val lower = path.lowercase()
        val isLikelyVideo = lower.endsWith(".mp4") || lower.endsWith(".mkv") ||
            lower.endsWith(".webm") || lower.endsWith(".mov") || lower.endsWith(".avi") ||
            lower.endsWith(".m4v") || lower.endsWith(".3gp")
        val collections = if (isLikelyVideo) {
            listOf(
                MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            )
        } else {
            listOf(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
            )
        }
        for (collection in collections) {
            try {
                contentResolver.query(
                    collection,
                    arrayOf(MediaStore.MediaColumns._ID),
                    "${MediaStore.MediaColumns.DATA} = ?",
                    arrayOf(path),
                    null,
                )?.use {
                    if (it.moveToFirst()) {
                        val resolved = ContentUris.withAppendedId(collection, it.getLong(0))
                        uriCache[path] = resolved
                        return resolved
                    }
                }
            } catch (_: Throwable) {
            }
        }
        return null
    }

    // ---- Called from Rust JNI hooks (crates/lumen-ffi/src/android_hooks.rs) ----

    @androidx.annotation.Keep
    fun probeVideo(path: String): IntArray? {
        val mmr = MediaMetadataRetriever()
        return try {
            val uri = queryMediaStoreUri(path)
            if (uri != null) mmr.setDataSource(this, uri) else mmr.setDataSource(path)
            val w = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
            val h = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
            val dur = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toIntOrNull() ?: 0
            val rot = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
            intArrayOf(w, h, dur, rot)
        } catch (_: Throwable) {
            null
        } finally {
            mmr.release()
        }
    }

    @androidx.annotation.Keep
    fun extractVideoFramePng(path: String, timeUs: Long, maxEdge: Int): ByteArray? {
        val mmr = MediaMetadataRetriever()
        return try {
            val uri = queryMediaStoreUri(path)
            if (uri != null) {
                try {
                    mmr.setDataSource(this, uri)
                } catch (_: Throwable) {
                    mmr.setDataSource(path)
                }
            } else {
                mmr.setDataSource(path)
            }
            val edge = maxEdge.coerceAtLeast(64)
            val bmp = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                mmr.getScaledFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC, edge, edge)
            } else {
                mmr.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
            } ?: return null
            val scaled = scaleBitmap(bmp, edge)
            val bytes = encodeJpeg(scaled)
            if (scaled !== bmp) scaled.recycle()
            bmp.recycle()
            bytes
        } catch (_: Throwable) {
            null
        } finally {
            mmr.release()
        }
    }

    @androidx.annotation.Keep
    fun loadOsThumbnailPng(path: String, maxEdge: Int): ByteArray? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return null
        val uri = queryMediaStoreUri(path) ?: return null
        return try {
            val size = android.util.Size(maxEdge.coerceAtLeast(64), maxEdge.coerceAtLeast(64))
            val raw = contentResolver.loadThumbnail(uri, size, null)
            val bmp = if (raw.config == Bitmap.Config.HARDWARE) {
                raw.copy(Bitmap.Config.ARGB_8888, false).also { raw.recycle() }
            } else {
                raw
            }
            val bytes = encodeJpeg(bmp)
            bmp.recycle()
            bytes
        } catch (_: Throwable) {
            null
        }
    }

    @androidx.annotation.Keep
    fun decodeImageFallbackPng(path: String): ByteArray? {
        return try {
            val source = ImageDecoder.createSource(File(path))
            val bmp = ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            }
            val bytes = encodePng(bmp)
            bmp.recycle()
            bytes
        } catch (_: Throwable) {
            null
        }
    }

    private fun scaleBitmap(src: Bitmap, maxEdge: Int): Bitmap {
        val longest = maxOf(src.width, src.height)
        if (maxEdge <= 0 || longest <= maxEdge) return src
        val ratio = maxEdge.toFloat() / longest.toFloat()
        return Bitmap.createScaledBitmap(
            src,
            (src.width * ratio).toInt().coerceAtLeast(1),
            (src.height * ratio).toInt().coerceAtLeast(1),
            true,
        )
    }

    private fun encodeJpeg(bmp: Bitmap): ByteArray {
        val out = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.JPEG, 85, out)
        return out.toByteArray()
    }

    private fun encodePng(bmp: Bitmap): ByteArray {
        val out = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.PNG, 100, out)
        return out.toByteArray()
    }
}
