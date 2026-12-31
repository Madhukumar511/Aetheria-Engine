#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/android/build"
LIB_DIR="$BUILD/lib"
ASSETS_DIR="$BUILD/assets"
APK_OUT="${1:-$BUILD/AetheriaEngine-arm64.apk}"

ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "$ANDROID_HOME" ]]; then
  echo "ERROR: ANDROID_HOME or ANDROID_SDK_ROOT must be set." >&2
  exit 1
fi

if [[ -d "$ANDROID_HOME/build-tools/35.0.0" ]]; then
  BUILD_TOOLS_DIR="$ANDROID_HOME/build-tools/35.0.0"
else
  BUILD_TOOLS_DIR="$(find "$ANDROID_HOME/build-tools" -maxdepth 1 -mindepth 1 -type d | sort -V | tail -n 1)"
fi

if [[ -d "$ANDROID_HOME/platforms/android-35" ]]; then
  PLATFORM_DIR="$ANDROID_HOME/platforms/android-35"
else
  PLATFORM_DIR="$(find "$ANDROID_HOME/platforms" -maxdepth 1 -mindepth 1 -type d | sort -V | tail -n 1)"
fi
ANDROID_JAR="$PLATFORM_DIR/android.jar"

if [[ ! -f "$ANDROID_JAR" ]]; then
  echo "ERROR: android.jar not found under $PLATFORM_DIR" >&2
  exit 1
fi

echo "==> Build tools: $BUILD_TOOLS_DIR"
echo "==> Platform jar: $ANDROID_JAR"

rm -rf "$BUILD"
mkdir -p "$LIB_DIR" "$ASSETS_DIR"

echo "==> Compiling Rust NativeActivity library (arm64-v8a release)..."
cargo ndk --target arm64-v8a --platform 26 --output-dir "$LIB_DIR" build --release -p aetheria-app --lib

echo "==> Compiling Android resources with aapt2..."
"$BUILD_TOOLS_DIR/aapt2" compile --dir "$ROOT/android/res" -o "$BUILD/compiled_res.zip"

echo "==> Linking base APK..."
"$BUILD_TOOLS_DIR/aapt2" link \
  -o "$BUILD/unsigned.apk" \
  -I "$ANDROID_JAR" \
  --manifest "$ROOT/android/AndroidManifest.xml" \
  --auto-add-overlay \
  "$BUILD/compiled_res.zip"

echo "==> Staging real GLB & 2K PBR game assets (uncompressed for instant AAssetManager load)..."
cp -R "$ROOT/game_assets/." "$ASSETS_DIR/"

echo "==> Packaging native .so libraries & game assets..."
(cd "$BUILD" && zip -u -r unsigned.apk lib/ && zip -u -0 -r unsigned.apk assets/)

echo "==> Aligning APK..."
"$BUILD_TOOLS_DIR/zipalign" -f -p 4 "$BUILD/unsigned.apk" "$BUILD/aligned.apk"

KEYSTORE="$BUILD/aetheria-debug.keystore"
keytool -genkeypair -v \
  -keystore "$KEYSTORE" \
  -storepass android \
  -alias aetheria \
  -keypass android \
  -keyalg RSA \
  -keysize 2048 \
  -validity 10000 \
  -dname "CN=Aetheria Engine, O=Aetheria, C=IN" >/dev/null 2>&1

echo "==> Signing APK (v1+v2+v3)..."
"$BUILD_TOOLS_DIR/apksigner" sign \
  --ks "$KEYSTORE" \
  --ks-pass pass:android \
  --key-pass pass:android \
  --ks-key-alias aetheria \
  --v1-signing-enabled true \
  --v2-signing-enabled true \
  --v3-signing-enabled true \
  --out "$APK_OUT" \
  "$BUILD/aligned.apk"

"$BUILD_TOOLS_DIR/apksigner" verify --print-certs "$APK_OUT"
ls -lh "$APK_OUT"
