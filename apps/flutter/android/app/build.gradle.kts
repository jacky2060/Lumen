import java.util.Properties

plugins {
    id("com.android.application")
    id("dev.flutter.flutter-gradle-plugin")
}

// Optional release signing via gitignored android/key.properties or CI environment variables.
val keystoreProps = Properties()
val keystoreFile = rootProject.file("key.properties")
if (keystoreFile.exists()) {
    keystoreFile.inputStream().use { keystoreProps.load(it) }
}
val ksPath: String? = System.getenv("LUMEN_KEYSTORE_PATH") ?: keystoreProps.getProperty("storeFile")
val ksPass: String? = System.getenv("LUMEN_KEYSTORE_PASSWORD") ?: keystoreProps.getProperty("storePassword")
val ksAlias: String? = System.getenv("LUMEN_KEY_ALIAS") ?: keystoreProps.getProperty("keyAlias")
val ksKeyPass: String? = System.getenv("LUMEN_KEY_PASSWORD") ?: keystoreProps.getProperty("keyPassword")
val requireReleaseSigning = System.getenv("LUMEN_REQUIRE_SIGNING") == "1"
val hasReleaseSigning = !ksPath.isNullOrBlank() && !ksPass.isNullOrBlank() &&
    !ksAlias.isNullOrBlank() && !ksKeyPass.isNullOrBlank() && file(ksPath).exists()
if (requireReleaseSigning && !hasReleaseSigning) {
    throw GradleException("LUMEN_REQUIRE_SIGNING=1 but keystore path/credentials are missing or unreadable.")
}

android {
    namespace = "io.github.jacky2060.lumen"
    compileSdk = 37
    ndkVersion = "30.0.16248370"

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        applicationId = "io.github.jacky2060.lumen"
        minSdk = 29
        targetSdk = 35
        versionCode = flutter.versionCode
        versionName = flutter.versionName

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        if (hasReleaseSigning) {
            create("release") {
                storeFile = file(ksPath!!)
                storePassword = ksPass
                keyAlias = ksAlias
                keyPassword = ksKeyPass
            }
        }
    }

    buildTypes {
        release {
            signingConfig = if (hasReleaseSigning) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.20.0")
    // Exact ABI match with ort 2.0.0-rc.15 (ms@1.31.0), CPU + XNNPACK (no deprecated NNAPI)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.31.0")
    // Lightweight native video playback (Apache-2.0, hardware MediaCodec)
    implementation("androidx.media3:media3-exoplayer:1.11.2")
}

flutter {
    source = "../.."
}
