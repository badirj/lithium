plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

// Native libraries: scripts/build_android.sh puts them into src/main/jniLibs.
android {
    namespace = "io.github.badirj.lithium"
    compileSdk = 35
    defaultConfig {
        minSdk = 28
        consumerProguardFiles("consumer-rules.pro")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    api("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
}
