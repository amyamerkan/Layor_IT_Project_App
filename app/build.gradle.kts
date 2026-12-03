plugins {
    alias(libs.plugins.android.application)
}

val layorApiBaseUrl = providers.gradleProperty("LAYOR_API_BASE_URL")
    .orElse("https://buiduongtantai--demucslite-separation-backend-fastapi-app.us-east.modal.run")
    .get()
    .trim()
    .trimEnd('/')
val escapedLayorApiBaseUrl = layorApiBaseUrl
    .replace("\\", "\\\\")
    .replace("\"", "\\\"")

android {
    namespace = "com.layor.app"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "com.layor.app"
        minSdk = 29
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        buildConfigField("String", "API_BASE_URL", "\"$escapedLayorApiBaseUrl\"")

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildFeatures {
        buildConfig = true
    }


    buildTypes {
        release {
            optimization {
                enable = false
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation(libs.activity.ktx)
    implementation(libs.appcompat)
    implementation(libs.constraintlayout)
    implementation(libs.material)
    testImplementation(libs.junit)
    androidTestImplementation(libs.espresso.core)
    androidTestImplementation(libs.ext.junit)
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
}
