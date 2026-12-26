package io.github.jacky2060.lumen

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.view.Surface
import androidx.media3.common.MediaItem
import androidx.media3.common.PlaybackException
import androidx.media3.common.Player
import androidx.media3.common.VideoSize
import androidx.media3.exoplayer.ExoPlayer
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.view.TextureRegistry
import java.io.File

class VideoPlayerPlugin(
    private val context: Context,
    private val textureRegistry: TextureRegistry,
    messenger: BinaryMessenger,
) : MethodChannel.MethodCallHandler, EventChannel.StreamHandler {

    companion object {
        const val METHOD_CHANNEL = "io.github.jacky2060.lumen/video"
        const val EVENT_CHANNEL = "io.github.jacky2060.lumen/video_events"
    }

    private val methodChannel = MethodChannel(messenger, METHOD_CHANNEL)
    private val eventChannel = EventChannel(messenger, EVENT_CHANNEL)
    private val handler = Handler(Looper.getMainLooper())

    private var eventSink: EventChannel.EventSink? = null
    private var player: ExoPlayer? = null
    private var textureEntry: TextureRegistry.SurfaceTextureEntry? = null
    private var surface: Surface? = null
    private var generation: Long = 0L

    private val positionTick = object : Runnable {
        override fun run() {
            val p = player ?: return
            val gen = generation
            emit(gen, "position", p.currentPosition)
            if (p.isPlaying) {
                handler.postDelayed(this, 250)
            }
        }
    }

    init {
        methodChannel.setMethodCallHandler(this)
        eventChannel.setStreamHandler(this)
    }

    private fun emit(gen: Long, type: String, value: Any?) {
        handler.post {
            if (gen == generation) {
                eventSink?.success(mapOf("type" to type, "value" to value))
            }
        }
    }

    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
        eventSink = events
    }

    override fun onCancel(arguments: Any?) {
        eventSink = null
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        when (call.method) {
            "create" -> {
                // Reuse the existing ExoPlayer + SurfaceTexture across swipes to avoid
                // expensive MediaCodec teardown/re-allocation lag.
                val existing = player
                val existingEntry = textureEntry
                if (existing != null && existingEntry != null) {
                    generation += 1L
                    handler.removeCallbacks(positionTick)
                    existing.playWhenReady = false
                    existing.stop()
                    existing.clearMediaItems()
                    existing.volume = 1f
                    result.success(existingEntry.id())
                    return
                }
                disposePlayer()
                var entry: TextureRegistry.SurfaceTextureEntry? = null
                var surf: Surface? = null
                try {
                    entry = textureRegistry.createSurfaceTexture()
                    surf = Surface(entry.surfaceTexture())
                    val exo = ExoPlayer.Builder(context).build().apply {
                        setVideoSurface(surf)
                        addListener(object : Player.Listener {
                            override fun onIsPlayingChanged(isPlaying: Boolean) {
                                val gen = generation
                                emit(gen, "playing", isPlaying)
                                handler.removeCallbacks(positionTick)
                                if (isPlaying) handler.post(positionTick)
                            }

                            override fun onPlaybackStateChanged(state: Int) {
                                when (state) {
                                    Player.STATE_READY -> {
                                        emit(generation, "duration", duration.coerceAtLeast(0L))
                                    }
                                    Player.STATE_ENDED -> {
                                        handler.removeCallbacks(positionTick)
                                        emit(generation, "playing", false)
                                    }
                                }
                            }

                            override fun onRenderedFirstFrame() {
                                emit(generation, "firstFrame", true)
                            }

                            override fun onVideoSizeChanged(size: VideoSize) {
                                if (size.width <= 0 || size.height <= 0) return
                                val entryRef = textureEntry ?: return
                                entryRef.surfaceTexture().setDefaultBufferSize(size.width, size.height)
                                val par = if (size.pixelWidthHeightRatio > 0f) {
                                    size.pixelWidthHeightRatio.toDouble()
                                } else {
                                    1.0
                                }
                                var dispW = size.width * par
                                var dispH = size.height.toDouble()
                                if (size.unappliedRotationDegrees == 90 || size.unappliedRotationDegrees == 270) {
                                    val tmp = dispW
                                    dispW = dispH
                                    dispH = tmp
                                }
                                emit(generation, "size", mapOf("w" to dispW, "h" to dispH))
                            }

                            override fun onPlayerError(error: PlaybackException) {
                                emit(generation, "error", error.message ?: "Playback error")
                            }
                        })
                    }
                    textureEntry = entry
                    surface = surf
                    player = exo
                    result.success(entry.id())
                } catch (e: Exception) {
                    surf?.release()
                    entry?.release()
                    result.error("VIDEO", "Failed to initialize player: ${e.message}", null)
                }
            }
            "open" -> {
                val path = call.argument<String>("path")
                val play = call.argument<Boolean>("play") ?: true
                val exo = player
                if (path == null || exo == null) {
                    result.error("VIDEO", "Player not initialized or missing path", null)
                    return
                }
                val gen = generation
                val uri = if (path.startsWith("content://") ||
                    path.startsWith("http://") ||
                    path.startsWith("https://")
                ) {
                    Uri.parse(path)
                } else {
                    Uri.fromFile(File(path))
                }
                emit(gen, "position", 0L)
                exo.setMediaItem(MediaItem.fromUri(uri))
                exo.prepare()
                exo.playWhenReady = play
                result.success(null)
            }
            "playOrPause" -> {
                player?.let {
                    when {
                        it.isPlaying -> it.pause()
                        it.playbackState == Player.STATE_ENDED -> {
                            it.seekTo(0L)
                            it.play()
                            emit(generation, "position", 0L)
                        }
                        else -> it.play()
                    }
                }
                result.success(null)
            }
            "seek" -> {
                val ms = (call.argument<Number>("ms")?.toLong() ?: 0L).coerceAtLeast(0L)
                player?.seekTo(ms)
                emit(generation, "position", ms)
                result.success(null)
            }
            "setVolume" -> {
                val vol = ((call.argument<Number>("volume")?.toFloat() ?: 100f) / 100f).coerceIn(0f, 1f)
                player?.volume = vol
                emit(generation, "volume", vol * 100.0)
                result.success(null)
            }
            "dispose" -> {
                disposePlayer()
                result.success(null)
            }
            else -> result.notImplemented()
        }
    }

    fun disposePlayer() {
        generation += 1L
        handler.removeCallbacks(positionTick)
        player?.release()
        player = null
        surface?.release()
        surface = null
        textureEntry?.release()
        textureEntry = null
    }
}
