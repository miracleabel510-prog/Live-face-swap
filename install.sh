#!/usr/bin/env bash
# One-time setup for the Live Face Swap virtual camera (Kali Linux, Debian, Ubuntu).
# Usage: ./install.sh
set -e
cd "$(dirname "$0")"

echo "==> Installing system packages (asks for your password)"
sudo apt update
sudo apt install -y python3 python3-venv python3-pip ffmpeg curl v4l-utils v4l2loopback-dkms v4l2loopback-utils
if ! sudo apt install -y "linux-headers-$(uname -r)"; then
  echo "!! Kernel headers for $(uname -r) were not found."
  echo "   If ./livecam.sh later says it can't create the virtual camera, run:"
  echo "   sudo apt full-upgrade -y && sudo reboot   then run ./install.sh again."
fi

echo "==> Creating the Python environment in .venv"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo "==> Downloading the face model (about 4 MB)"
mkdir -p models faces
if [ ! -s models/face_landmarker.task ]; then
  curl -L --fail -o models/face_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
fi

chmod +x livecam.sh run.sh
echo
echo "All set."
echo "1. Put one or more clear, front-facing face photos (jpg or png) in the 'faces' folder."
echo "2. Start the virtual camera with:  ./livecam.sh"
echo "3. Pick \"Live Face Swap\" as the camera in your browser or app."
