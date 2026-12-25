# Keep Rust JNI entry points on MainActivity from being stripped/renamed by R8.
-keep class io.github.jacky2060.lumen.MainActivity {
    public native void nativeInitHooks();
    public int[] probeVideo(java.lang.String);
    public byte[] extractVideoFramePng(java.lang.String, long, int);
    public byte[] loadOsThumbnailPng(java.lang.String, int);
    public byte[] decodeImageFallbackPng(java.lang.String);
}
