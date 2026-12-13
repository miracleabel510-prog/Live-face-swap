#!/usr/bin/env bash
# Starts the Live Face Swap virtual camera.
# Creates two cameras that every browser and app can pick:
#   "Live Face Swap"   (/dev/video10)  your webcam with the face swapped
#   "Original Webcam"  (/dev/video11)  your plain webcam, so other apps keep working
# Extra options are passed to livecam.py, e.g.  ./livecam.sh --faces ~/Pictures/face.jpg
# See all options with:  ./livecam.sh --help
cd "$(dirname "$0")" || exit 1
SWAP_NR=10
ORIG_NR=11
SWAP_LABEL="Live Face Swap"
ORIG_LABEL="Original Webcam"

if [ ! -x .venv/bin/python ]; then
  echo "Run ./install.sh first."; exit 1
fi

label() { cat "/sys/class/video4linux/video$1/name" 2>/dev/null; }

if [ "$(label $SWAP_NR)" != "$SWAP_LABEL" ] || [ "$(label $ORIG_NR)" != "$ORIG_LABEL" ]; then
  echo "==> Creating the virtual cameras (asks for your password)"
  sudo modprobe -r v4l2loopback 2>/dev/null
  if ! sudo modprobe v4l2loopback devices=2 video_nr=$SWAP_NR,$ORIG_NR \
       card_label="$SWAP_LABEL,$ORIG_LABEL" exclusive_caps=1,1 max_buffers=2; then
    echo "!! Couldn't load v4l2loopback."
    echo "   Run: sudo apt full-upgrade -y && sudo reboot   then ./install.sh and try again."
    exit 1
  fi
  sleep 1
  if [ "$(label $SWAP_NR)" != "$SWAP_LABEL" ]; then
    echo "!! Another app (often OBS Virtual Camera) is holding the virtual camera driver."
    echo "   Close it, then run ./livecam.sh again."
    exit 1
  fi
fi

exec .venv/bin/python livecam.py --device /dev/video$SWAP_NR --share-device /dev/video$ORIG_NR "$@"
