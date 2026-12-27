#!/usr/bin/env bash
# Run the x86-64 Android build of the command line tool in an emulator. For CI: needs KVM, the
# Android SDK and an accepted SDK licence. This checks the Android code paths, not phone speed.
#   scripts/test_android_emulator.sh MODEL.gguf
set -euo pipefail
model=$1
sdk=${ANDROID_HOME:?}
image="system-images;android-34;google_apis;x86_64"
sudo chmod 666 /dev/kvm
# avdmanager and the emulator have different defaults if XDG_CONFIG_HOME is set.
export ANDROID_AVD_HOME=${RUNNER_TEMP:-/tmp}/avd
mkdir -p "$ANDROID_AVD_HOME"
"$sdk/cmdline-tools/latest/bin/sdkmanager" --install emulator platform-tools "$image" > /dev/null
echo no | "$sdk/cmdline-tools/latest/bin/avdmanager" create avd -n lithium -k "$image" --force
adb=$sdk/platform-tools/adb
"$sdk/emulator/emulator" -avd lithium -no-window -no-audio -no-boot-anim -no-snapshot -gpu swiftshader_indirect -memory 4096 -cores 4 -partition-size 6000 > emulator.log 2>&1 &
emulator=$!
trap 'tail -n 30 emulator.log; kill $emulator 2> /dev/null || true' EXIT
for i in $(seq 150); do
  kill -0 $emulator || { echo "the emulator exited"; exit 1; }
  [ "$(timeout 5 "$adb" shell getprop sys.boot_completed 2> /dev/null | tr -d '\r')" = 1 ] && break
  [ "$i" = 150 ] && { echo "the emulator did not boot"; exit 1; }
  sleep 2
done
d=/data/local/tmp/lithium
"$adb" shell mkdir -p $d
"$adb" push target/x86_64-linux-android/release/lithium "$model" $d/ > /dev/null
name=$(basename "$model")
"$adb" shell "cd $d && chmod +x lithium && LITHIUM_HOME=$d/home ./lithium device inspect"
"$adb" shell "cd $d && LITHIUM_HOME=$d/home ./lithium run ./$name -p 'What is the capital of France? /no_think' --temperature 0 --context 1024 --stats 2>&1" | tee answer.txt
grep -q Paris answer.txt
