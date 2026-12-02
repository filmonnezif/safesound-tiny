#!/usr/bin/env bash
# Build and upload a sketch, then open the serial monitor. Arguments in any order:
#   firmware/flash.sh                    mic test, ESP32-S3 (N16R8), first serial port found
#   firmware/flash.sh detector           the detector (G2 wake gate + network + alerts)
#   firmware/flash.sh esp32              classic ESP32 DevKit
#   firmware/flash.sh detector /dev/ttyACM0
set -e
cd "$(dirname "$0")"
board=s3; sketch=mic_test; port=
for a in "$@"; do
  case "$a" in
    s3|esp32) board=$a;;
    /dev/*|COM*) port=$a;;
    *) [ -d "$a" ] || { echo "unknown argument or sketch: $a"; exit 1; }; sketch=${a%/};;
  esac
done
port=${port:-$(ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null | head -1)}
[ -n "$port" ] || { echo "no board found: plug it in (use a data cable)"; exit 1; }
if [ "$board" = esp32 ]; then fqbn=esp32:esp32:esp32
else fqbn="esp32:esp32:esp32s3:PSRAM=opi,FlashSize=16M,PartitionScheme=app3M_fat9M_16MB"
     # native USB port (ttyACM): print over USB-CDC
     case "$port" in *ttyACM*) fqbn="$fqbn,CDCOnBoot=cdc,USBMode=hwcdc";; esac; fi
echo "$sketch: board $fqbn on $port"
arduino-cli compile --fqbn "$fqbn" "$sketch"
arduino-cli upload --fqbn "$fqbn" -p "$port" "$sketch"
arduino-cli monitor -p "$port" -c baudrate=921600
