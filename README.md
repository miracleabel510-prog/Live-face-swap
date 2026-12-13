# Live Face Swap

Put any face on yours in real time, right in your browser. Add a photo, start your camera, and that face follows yours as you blink, talk and turn. Nothing to install, no account, and no photo or video ever leaves your device.

**Live demo:** https://miracleabel510-prog.github.io/Live-face-swap/
(works once GitHub Pages is switched on, see [Put it online](#put-it-online-github-pages))

## Features

- **Real-time swap** from your webcam, about 30 fps on a normal laptop
- **Face library**: add as many photos as you like and switch between them instantly; they are saved in your browser
- **Swap 2 people**: two people in front of the camera trade faces
- **Skin match**: adjusts the photo's skin tone and lighting to match yours
- **Edge blend** and **Strength** sliders for a natural or subtle look
- **Keep my mouth**: your real teeth and tongue show when you talk
- **Keep my eyes**: your real eyes and gaze show through
- **Every face in view**: put the photo on up to 4 people at once
- **Snapshot** (PNG) and **Record** (MP4 or WebM)
- **Stream view**: hides all controls for OBS, Zoom, Meet, Discord or Twitch
- **Front/back camera** switch on phones
- **Use a video file** instead of a camera
- **Tracking mesh** overlay to see the face tracking

## Quick start

The camera only works on pages served over `https://` or from `localhost`, so don't just double-click `index.html`. Pick one of these:

### Kali Linux (or any Linux)

```bash
git clone https://github.com/miracleabel510-prog/Live-face-swap.git
cd Live-face-swap
chmod +x run.sh
./run.sh
```

Firefox opens at **http://localhost:8765**. Click **Start camera**, allow the camera, then **Add photo**. Press `Ctrl+C` in the terminal to stop.

Use another port with `./run.sh 8800`.

### Windows or macOS

Install [Python 3](https://www.python.org/downloads/), then in the project folder run:

```bash
python -m http.server 8765
```

Open **http://localhost:8765** in Chrome, Edge, Firefox or Safari.

### Phone

Use the [live demo](https://miracleabel510-prog.github.io/Live-face-swap/) link. Opening the downloaded file on a phone will not work, because file previews don't run the app or allow the camera.

## Put it online (GitHub Pages)

1. In this repo, open **Settings → Pages**.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
3. Choose branch **main** and folder **/ (root)**, then **Save**.
4. After a minute or two the app is live at **https://miracleabel510-prog.github.io/Live-face-swap/**.

## How to use

1. **Add photo**: pick a clear, front-facing photo with even light. The face is found automatically and saved to your library.
2. **Start camera** and allow access.
3. Tap a face in the library to wear it.
4. Fine-tune with **Edge blend**, **Skin match** and **Strength**.
5. Use the round buttons on the video to switch camera, take a snapshot, record, or open stream view.

## Use it as a camera in Zoom, Meet, Discord or Twitch

1. Install OBS. On Kali: `sudo apt install obs-studio v4l2loopback-dkms`
2. Start Live Face Swap and click the **stream view** button (the four corners).
3. In OBS, add a **Window Capture** of the browser window.
4. Click **Start Virtual Camera** in OBS.
5. In your call or streaming app, choose **OBS Virtual Camera** as the camera.

## Kali in VirtualBox or VMware

The virtual machine has to see your webcam first:

- **VirtualBox**: Devices → Webcams → tick your camera (needs the VirtualBox Extension Pack)
- **VMware**: VM → Removable Devices → your camera → Connect

Check it worked with `ls /dev/video*`.

## How it works

1. **Tracking**: [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) finds 468 3D points on each face, every frame, in the browser.
2. **Mesh**: the points on the photo are joined into a mesh of about 900 triangles (Delaunay triangulation).
3. **Warp**: each frame, WebGL draws the photo's triangles onto the matching points on your face. Depth testing keeps the near side of the face on top when you turn your head.
4. **Skin match**: the app compares the blurred colour at every point on both faces and shifts the photo's colours to match your skin and lighting.
5. **Blend**: the swapped face fades out towards the face outline so the edges disappear. Mouth and eye openings can be cut out so your real ones show through.

## Tips for best results

- Face the camera with even, soft light and no strong backlight.
- Use a sharp photo where the face is looking straight ahead with a neutral expression.
- Skin match around 70 to 90% usually looks most natural.
- Faces with similar shapes and hairlines swap most convincingly.
- Big head turns (past about 45°) and hands over the face reduce realism.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Camera is blocked | Open the app from `http://localhost:8765` or an `https://` link, not by double-clicking the file. Allow the camera in the browser's site settings. |
| "Couldn't load the face tracker" | The first load needs internet to download the tracker (about 4 MB) from `cdn.jsdelivr.net` and `storage.googleapis.com`. Check your connection, firewall or VPN and reload. |
| "No face found" in a photo | Use a clearer, front-facing photo where the face is large and well lit. |
| Low frame rate | Close other tabs, use Chrome or Edge, and make sure hardware acceleration is on in the browser settings. |
| No camera found in Kali VM | Pass the webcam through to the VM (see above) and check `ls /dev/video*`. |
| Port is busy | Run `./run.sh 8800` to use another port. |

## Requirements

- A recent Chrome, Edge, Firefox or Safari with WebGL
- A webcam, or a video file
- Internet on first load, to download the face tracker
- Python 3, only for running it locally

## Project files

| File | What it is |
| --- | --- |
| `index.html` | The whole app: interface, face tracking, WebGL swap, recording |
| `run.sh` | Starts a local server and opens the app (Linux, Kali) |
| `.nojekyll` | Makes GitHub Pages serve the files as they are |

## Privacy and responsible use

Everything runs in your browser. Photos, video and recordings stay on your device and are never uploaded. Your face library is kept in your browser's local storage, and you can delete faces at any time with the × button.

Only use faces of people who have agreed to it. Don't use face swaps to impersonate someone, deceive people or harass anyone, and follow the laws where you live.
