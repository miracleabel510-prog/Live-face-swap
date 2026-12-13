#!/usr/bin/env bash
# Starts live_swap.py (the AI swap engine) as a virtual camera on Linux (Kali, Debian, Ubuntu).
# Creates two cameras that every browser and app can pick:
#   "Live Face Swap"   (/dev/video10)  your webcam with the face swapped
#   "Original Webcam"  (/dev/video11)  your plain webcam, so other apps keep working
# Extra options are passed to live_swap.py, e.g.  ./swapcam.sh --enhancer off --skin 6
# See all options with:  ./swapcam.sh --help
cd "$(dirname "$0")" || exit 1
SWAP_NR=10
ORIG_NR=11
SWAP_LABEL="Live Face Swap"
ORIG_LABEL="Original Webcam"

if [ -x .venv-swap/bin/python ]; then
  PY=.venv-swap/bin/python
else
  echo "Set up live_swap.py first (see 'AI swap engine' in README.md):"
  echo "  python3 -m venv .venv-swap && .venv-swap/bin/pip install insightface onnx opencv-python numpy onnxruntime mediapipe"
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is needed: sudo apt install -y ffmpeg"; exit 1
fi
# modprobe sits in /usr/sbin, which isn't on a normal user's PATH on Debian; sudo finds it
if ! command -v modprobe >/dev/null 2>&1 && [ ! -x /usr/sbin/modprobe ] && [ ! -x /sbin/modprobe ]; then
  echo "modprobe is missing: sudo apt install -y kmod"; exit 1
fi

label() { cat "/sys/class/video4linux/video$1/name" 2>/dev/null; }

if [ "$(label $SWAP_NR)" != "$SWAP_LABEL" ] || [ "$(label $ORIG_NR)" != "$ORIG_LABEL" ]; then
  echo "==> Creating the virtual cameras (asks for your password)"
  sudo modprobe -r v4l2loopback 2>/dev/null
  if ! sudo modprobe v4l2loopback devices=2 video_nr=$SWAP_NR,$ORIG_NR \
       card_label="$SWAP_LABEL,$ORIG_LABEL" exclusive_caps=1,1 max_buffers=2; then
    echo "!! Couldn't load v4l2loopback."
    echo "   Run: sudo apt install -y v4l2loopback-dkms linux-headers-\$(uname -r)"
    echo "   If that fails: sudo apt full-upgrade -y && sudo reboot, then try again."
    exit 1
  fi
  sleep 1
  if [ "$(label $SWAP_NR)" != "$SWAP_LABEL" ]; then
    echo "!! Another app (often OBS Virtual Camera) is holding the virtual camera driver."
    echo "   Close it, then run ./swapcam.sh again."
    exit 1
  fi
fi

# Use the first real webcam, not one of the virtual ones, unless --camera is given
CAM_ARGS=()
if [[ " $* " != *" --camera "* ]]; then
  for dev in /dev/video*; do
    n="${dev#/dev/video}"
    [ "$n" = "$SWAP_NR" ] || [ "$n" = "$ORIG_NR" ] && continue
    name="$(label "$n")"
    case "$name" in *[Ll]oopback*|*Dummy*|*OBS*|"$SWAP_LABEL"|"$ORIG_LABEL") continue ;; esac
    CAM_ARGS=(--camera "$dev"); break
  done
fi

exec "$PY" live_swap.py --vcam /dev/video$SWAP_NR --share-device /dev/video$ORIG_NR "${CAM_ARGS[@]}" "$@"
