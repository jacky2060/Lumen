package io.lumen.app

import android.Manifest
import android.app.NativeActivity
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
import android.provider.DocumentsContract
import android.provider.MediaStore
import android.util.Log
import android.view.View
import android.view.WindowInsets
import android.webkit.MimeTypeMap
import android.window.OnBackInvokedCallback
import android.window.OnBackInvokedDispatcher
import androidx.core.content.FileProvider
import java.io.ByteArrayOutputStream
import java.io.File

class MainActivity : NativeActivity() {
    companion object {
        private const val REQ_MEDIA_PERMS = 1001
        private const val REQ_FOLDER_PICKER = 1002
        private const val REQ_TRASH_CONFIRM = 1003

        init {
            // Ensure ONNX Runtime (with XNNPACK) is loaded before `ort`'s load-dynamic lookup.
            try {
                System.loadLibrary("onnxruntime")
            } catch (_: UnsatisfiedLinkError) {
            }
        }
    }

    @Volatile
    private var lastInsetsDp = floatArrayOf(0f, 0f, 0f, 0f, 0f)
    @Volatile
    private var lastPermissionState = false
    private var mediaObserver: ContentObserver? = null
    private var backCallback: OnBackInvokedCallback? = null

    private external fun nativeOnInsetsChanged(
        top: Float,
        bottom: Float,
        left: Float,
        right: Float,
        imeBottom: Float,
    )

    private external fun nativeOnPermissionResult(granted: Boolean)
    private external fun nativeOnFolderPicked(path: String)
    private external fun nativeTriggerRescan()
    private external fun nativeOnBackPressed(): Boolean

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.setDecorFitsSystemWindows(false)
        }
        installInsetsListener()
        installBackHandler()
        registerMediaObserver()
        lastPermissionState = hasMediaPermission()
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        window.decorView.requestApplyInsets()
    }

    override fun onResume() {
        super.onResume()
        window.decorView.requestApplyInsets()
        val hasPerm = hasMediaPermission()
        if (hasPerm && !lastPermissionState) {
            lastPermissionState = true
            try {
                nativeOnPermissionResult(true)
            } catch (_: UnsatisfiedLinkError) {
            }
        } else if (hasPerm) {
            try {
                nativeTriggerRescan()
            } catch (_: UnsatisfiedLinkError) {
            }
        } else {
            lastPermissionState = false
        }
    }

    override fun onDestroy() {
        mediaObserver?.let { contentResolver.unregisterContentObserver(it) }
        mediaObserver = null
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            backCallback?.let { onBackInvokedDispatcher.unregisterOnBackInvokedCallback(it) }
            backCallback = null
        }
        super.onDestroy()
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() {
        val consumed = try {
            nativeOnBackPressed()
        } catch (_: UnsatisfiedLinkError) {
            false
        }
        if (!consumed) {
            @Suppress("DEPRECATION")
            super.onBackPressed()
        }
    }

    private fun installBackHandler() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val cb = OnBackInvokedCallback {
                val consumed = try {
                    nativeOnBackPressed()
                } catch (_: UnsatisfiedLinkError) {
                    false
                }
                if (!consumed) {
                    moveTaskToBack(true)
                }
            }
            backCallback = cb
            onBackInvokedDispatcher.registerOnBackInvokedCallback(
                OnBackInvokedDispatcher.PRIORITY_DEFAULT,
                cb,
            )
        }
    }

    private fun readInsetsDp(insets: WindowInsets): FloatArray {
        val density = resources.displayMetrics.density.coerceAtLeast(1f)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bars = insets.getInsets(
                WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout()
            )
            val ime = insets.getInsets(WindowInsets.Type.ime())
            floatArrayOf(
                bars.top / density,
                bars.bottom / density,
                bars.left / density,
                bars.right / density,
                ime.bottom / density,
            )
        } else {
            @Suppress("DEPRECATION")
            floatArrayOf(
                insets.systemWindowInsetTop / density,
                insets.systemWindowInsetBottom / density,
                insets.systemWindowInsetLeft / density,
                insets.systemWindowInsetRight / density,
                0f,
            )
        }
    }

    private fun pushInsetsDp(result: FloatArray) {
        lastInsetsDp = result
        Log.i(
            "lumen",
            "insetsDp top=${result[0]} bottom=${result[1]} left=${result[2]} right=${result[3]} ime=${result[4]}",
        )
        try {
            nativeOnInsetsChanged(result[0], result[1], result[2], result[3], result[4])
        } catch (_: UnsatisfiedLinkError) {
        }
    }

    private fun installInsetsListener() {
        val root: View = window.decorView
        root.setOnApplyWindowInsetsListener { _, insets ->
            pushInsetsDp(readInsetsDp(insets))
            insets
        }
        root.post {
            root.rootWindowInsets?.let { pushInsetsDp(readInsetsDp(it)) }
            root.requestApplyInsets()
        }
    }

    private fun registerMediaObserver() {
        val observer = object : ContentObserver(Handler(Looper.getMainLooper())) {
            override fun onChange(selfChange: Boolean) {
                if (hasMediaPermission()) {
                    try {
                        nativeTriggerRescan()
                    } catch (_: UnsatisfiedLinkError) {
                    }
                }
            }
        }
        mediaObserver = observer
        contentResolver.registerContentObserver(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            true,
            observer,
        )
        contentResolver.registerContentObserver(
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
            true,
            observer,
        )
    }

    @Suppress("unused")
    fun getInsetsDp(): FloatArray {
        val rootInsets = window.decorView.rootWindowInsets
        if (rootInsets != null) {
            val fresh = readInsetsDp(rootInsets)
            lastInsetsDp = fresh
            return fresh
        }
        return lastInsetsDp
    }

    @Suppress("unused")
    fun requestInsetsRefresh() {
        runOnUiThread {
            val root = window.decorView
            root.rootWindowInsets?.let { pushInsetsDp(readInsetsDp(it)) }
            root.requestApplyInsets()
        }
    }

    @Suppress("unused")
    fun hasMediaPermission(): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            checkSelfPermission(Manifest.permission.READ_MEDIA_IMAGES) == PackageManager.PERMISSION_GRANTED ||
                checkSelfPermission(Manifest.permission.READ_MEDIA_VIDEO) == PackageManager.PERMISSION_GRANTED ||
                checkSelfPermission(Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED) == PackageManager.PERMISSION_GRANTED
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            checkSelfPermission(Manifest.permission.READ_MEDIA_IMAGES) == PackageManager.PERMISSION_GRANTED ||
                checkSelfPermission(Manifest.permission.READ_MEDIA_VIDEO) == PackageManager.PERMISSION_GRANTED
        } else {
            checkSelfPermission(Manifest.permission.READ_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED
        }
    }

    @Suppress("unused")
    fun requestMediaPermission() {
        runOnUiThread {
            val perms = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                arrayOf(
                    Manifest.permission.READ_MEDIA_IMAGES,
                    Manifest.permission.READ_MEDIA_VIDEO,
                    Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED,
                )
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                arrayOf(
                    Manifest.permission.READ_MEDIA_IMAGES,
                    Manifest.permission.READ_MEDIA_VIDEO,
                )
            } else {
                arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
            }
            requestPermissions(perms, REQ_MEDIA_PERMS)
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_MEDIA_PERMS) {
            val granted = hasMediaPermission()
            lastPermissionState = granted
            Log.i("lumen", "onRequestPermissionsResult granted=$granted")
            try {
                nativeOnPermissionResult(granted)
            } catch (_: UnsatisfiedLinkError) {
            }
        }
    }

    @Suppress("unused")
    fun getPublicMediaDirs(): Array<String> {
        val candidates = listOf(
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DCIM),
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
        )
        return candidates.filter { it.exists() }.map { it.absolutePath }.toTypedArray()
    }

    @Suppress("unused")
    fun openFolderPicker() {
        runOnUiThread {
            val intent = Intent(Intent.ACTION_OPEN_DOCUMENT_TREE)
            @Suppress("DEPRECATION")
            startActivityForResult(intent, REQ_FOLDER_PICKER)
        }
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION")
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_FOLDER_PICKER && resultCode == RESULT_OK) {
            val treeUri = data?.data ?: return
            val docId = DocumentsContract.getTreeDocumentId(treeUri)
            val resolved = if (docId.startsWith("primary:")) {
                val rel = docId.removePrefix("primary:")
                File(Environment.getExternalStorageDirectory(), rel).absolutePath
            } else {
                return
            }
            try {
                nativeOnFolderPicked(resolved)
            } catch (_: UnsatisfiedLinkError) {
            }
        }
    }

    private fun contentUriForFile(path: String): Uri {
        val file = File(path)
        return FileProvider.getUriForFile(this, "${packageName}.fileprovider", file)
    }

    private fun mimeForFile(path: String): String {
        val ext = File(path).extension.lowercase()
        return MimeTypeMap.getSingleton().getMimeTypeFromExtension(ext) ?: "image/*"
    }

    @Suppress("unused")
    fun shareFile(path: String) {
        val uri = contentUriForFile(path)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mimeForFile(path)
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        runOnUiThread {
            startActivity(Intent.createChooser(intent, "Share media"))
        }
    }

    @Suppress("unused")
    fun copyImageToClipboard(path: String) {
        val uri = contentUriForFile(path)
        runOnUiThread {
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newUri(contentResolver, "image", uri))
        }
    }

    @Suppress("unused")
    fun openExternal(path: String) {
        val uri = contentUriForFile(path)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, mimeForFile(path))
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        runOnUiThread {
            startActivity(intent)
        }
    }

    @Suppress("unused")
    fun trashFile(path: String): Boolean {
        val uri = queryMediaStoreUri(path)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && uri != null) {
            val pi = MediaStore.createTrashRequest(contentResolver, listOf(uri), true)
            runOnUiThread {
                startIntentSenderForResult(
                    pi.intentSender,
                    REQ_TRASH_CONFIRM,
                    null,
                    0,
                    0,
                    0,
                )
            }
            return true
        }
        return if (uri != null) {
            contentResolver.delete(uri, null, null) > 0
        } else {
            File(path).delete()
        }
    }

    private fun queryMediaStoreUri(path: String): Uri? {
        val collections = listOf(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI,
        )
        for (collection in collections) {
            val cursor = contentResolver.query(
                collection,
                arrayOf(MediaStore.MediaColumns._ID),
                "${MediaStore.MediaColumns.DATA} = ?",
                arrayOf(path),
                null,
            )
            cursor?.use {
                if (it.moveToFirst()) {
                    val id = it.getLong(0)
                    return ContentUris.withAppendedId(collection, id)
                }
            }
        }
        return null
    }

    @Suppress("unused")
    fun probeVideo(path: String): IntArray? {
        val mmr = MediaMetadataRetriever()
        return try {
            mmr.setDataSource(path)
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

    @Suppress("unused")
    fun extractVideoFramePng(path: String, timeUs: Long, maxEdge: Int): ByteArray? {
        val mmr = MediaMetadataRetriever()
        return try {
            mmr.setDataSource(path)
            val bmp = mmr.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: mmr.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                ?: return null
            val scaled = scaleBitmap(bmp, maxEdge)
            encodePng(scaled)
        } catch (_: Throwable) {
            null
        } finally {
            mmr.release()
        }
    }

    @Suppress("unused")
    fun decodeImageFallbackPng(path: String): ByteArray? {
        return try {
            val source = ImageDecoder.createSource(File(path))
            val bmp = ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            }
            encodePng(bmp)
        } catch (_: Throwable) {
            null
        }
    }

    private fun scaleBitmap(src: Bitmap, maxEdge: Int): Bitmap {
        val longest = maxOf(src.width, src.height)
        if (maxEdge <= 0 || longest <= maxEdge) return src
        val ratio = maxEdge.toFloat() / longest.toFloat()
        val w = (src.width * ratio).toInt().coerceAtLeast(1)
        val h = (src.height * ratio).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(src, w, h, true)
    }

    private fun encodePng(bmp: Bitmap): ByteArray {
        val out = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.PNG, 100, out)
        return out.toByteArray()
    }
}
