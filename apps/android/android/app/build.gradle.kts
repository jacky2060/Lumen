plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val cargoBuildRelease = tasks.register<Exec>("cargoNdkBuildRelease") {
    workingDir = file("../../..")
    commandLine(
        "cargo", "ndk",
        "-t", "arm64-v8a",
        "--platform", "29",
        "-o", file("src/main/jniLibs").absolutePath,
        "build", "--release", "-p", "lumen-android"
    )
}

android {
    namespace = "io.lumen.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "io.lumen.app"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
        debug {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    // Exact ABI match with ort 2.0.0-rc.15 (ms@1.31.0), includes CPU + XNNPACK (no deprecated NNAPI)
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.31.0")
}

tasks.named("preBuild") {
    if (project.hasProperty("runCargoNdk")) {
        dependsOn(cargoBuildRelease)
    }
}
