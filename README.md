# Live Face Swap

Put any face on yours in real time. Add a photo, start your camera, and that face follows yours as you blink, talk and turn. No photo or video ever leaves your device.

It comes in two forms:

- **Virtual webcam for Kali Linux**: adds a camera called **"Live Face Swap"** that you can pick in Chrome, Firefox, webcam test sites, Zoom, Meet, Discord and OBS, just like any other webcam. See [Use it as a webcam](#use-it-as-a-webcam-in-any-browser-or-app-kali-linux).
- **Browser app**: open a page and swap, nothing to install.

**Live demo of the browser app:** https://miracleabel510-prog.github.io/Live-face-swap/
(works once GitHub Pages is switched on, see [Put it online](#put-it-online-github-pages))

### Live swap, not AI-generated video

The swap happens live, frame by frame. A small tracking model finds 468 points on your face, and the real pixels of your photo are warped onto those points about 30 times a second. Nothing is generated or rendered offline, so there's no waiting and no upload.

It swaps the **face** (forehead to chin, cheek to cheek). Your hair, head shape, neck and body stay your own: changing the whole body realistically in real time isn't possible with this live method.

## Use it as a webcam in any browser or app (Kali Linux)

This runs your real webcam through the swap and sends the result to a virtual camera:

| Camera name you'll see | What it shows |
| --- | --- |
| **Live Face Swap** | your webcam with the face swapped |
| **Original Webcam** | your plain webcam, so other apps and browsers can still use your camera while the swap runs |

### 1. Install (once)

```bash
git clone https://github.com/miracleabel510-prog/Live-face-swap.git
cd Live-face-swap
chmod +x install.sh livecam.sh run.sh
./install.sh
```

This installs `v4l2loopback` (the Linux virtual camera driver), `ffmpeg`, a Python environment with MediaPipe and OpenCV, and the face model.

### 2. Add face photos

Put one or more clear, front-facing photos (jpg or png) in the **`faces`** folder.

### 3. Start the virtual camera

```bash
./livecam.sh
```

A preview window opens and the terminal shows `Virtual camera ready: 'Live Face Swap' on /dev/video10`.

### 4. Pick it in your browser or app

- **Chrome / Firefox**: on the site's camera menu, or in Settings → Privacy and security → Site settings → Camera, choose **Live Face Swap**.
- **Webcam test**: open a webcam test site such as https://webcamtests.com, choose **Live Face Swap**, and you'll see the swapped face.
- **Zoom / Meet / Teams / Discord / OBS**: choose **Live Face Swap** as the camera.

Start `./livecam.sh` before you open the page or app. If it was already open, refresh it so the new camera appears in the list.

### Keys in the preview window

| Key | Action |
| --- | --- |
| `N` / `P` | next / previous face photo |
| `R` | reload the faces folder after adding photos |
| `S` | swap 2 people in the picture |
| `M` | keep my mouth on / off |
| `E` | keep my eyes on / off |
| `+` / `-` | more / less skin match |
| `Space` | pause the swap (sends your real face) |
| `Q` / `Esc` | quit |

### Useful options

```bash
./livecam.sh --faces ~/Pictures/face.jpg   # use one photo from anywhere
./livecam.sh --camera /dev/video2          # pick a different real webcam
./livecam.sh --width 1280 --height 720     # sharper picture on fast computers
./livecam.sh --max-faces 2                 # put the photo on 2 people
./livecam.sh --pair                        # start in swap-2-people mode
./livecam.sh --keep-eyes --match 0.9       # your real eyes, stronger skin match
./livecam.sh --mirror                      # mirror the camera picture
./livecam.sh --no-preview                  # no preview window
./livecam.sh --help                        # every option
```

Stop it with `Q` in the preview window or `Ctrl+C` in the terminal.

## AI swap engine: better at every angle (`live_swap.py`)

`live_swap.py` is a second engine that uses an AI face swapper (insightface `inswapper_128`) in a preview window. It keeps the swap on when you tilt or turn your head, and has a face enhancer. It runs on Windows, macOS and Linux and works best with an NVIDIA graphics card.

On Kali, Debian or Ubuntu (one-time setup; `insightface` is compiled during install, so it needs build tools):

```bash
sudo apt install -y build-essential python3-dev python3-venv ffmpeg v4l2loopback-dkms v4l2loopback-utils
python3 -m venv .venv-swap
.venv-swap/bin/pip install insightface onnx opencv-python numpy onnxruntime mediapipe
.venv-swap/bin/python live_swap.py
```

On Windows or macOS: `pip install insightface onnx opencv-python numpy onnxruntime mediapipe`, then `python live_swap.py` (Windows needs Microsoft's C++ Build Tools for `insightface`). Use `onnxruntime-gpu` instead of `onnxruntime-gpu` on a CPU or Mac, or `onnxruntime-directml` on Windows with an AMD or Intel graphics card. Put 3 to 5 photos of the face in `faces`: front, left and right three-quarter views, and slightly up and down. The models download into `models` on the first run.

- **Every angle**: the face is straightened before detection, so tilted heads keep being found. When a turned head is lost, motion tracking keeps the swap in place for up to about 3 seconds, and it fades out instead of flickering.
- **Faster**: detection, swap and enhancer run in parallel threads, the detector only checks the area around your face, and the half-precision model is used on NVIDIA and DirectML graphics cards.
- **Face enhancer**: GFPGAN 1.4 on a graphics card, the faster GPEN-256 on CPU, or `--enhancer gpen512` / `codeformer` / `off`.
- **Photo per angle**: the head angle in each photo in `faces` is measured. When you turn left, right, up or down on camera, the photo taken from that angle is used, and it blends smoothly between photos. Name the photos however you like; the angle is read from the face.
- **Eye and hair colour**: your eye colour and hair colour change to the ones in the `faces` photos. The hairstyle stays your own: copying a whole hairstyle live isn't possible with this method. Hair colour uses MediaPipe; without it, only the eye colour changes. Use `--no-eye-color` or `--no-hair-color` to keep your own.
- **Skin tone**: pick one of 10 tones from the [Monk Skin Tone Scale](https://skintone.google) in the colour bar at the bottom of the preview, or use your own samples: put face or skin photos in the `skins` folder and press `U`. The face and neck are recoloured; eyes, hair and background stay as they are.

```bash
python live_swap.py --skin 7            # start with tone 7
python live_swap.py --skin '#8d5524'    # any colour
python live_swap.py --skin my_skin.jpg  # copy the skin tone from a photo
```

| Key | Action |
| --- | --- |
| `1`–`9`, `0` | skin tone 1–10 (or click a colour in the bar) |
| `U` | next skin sample from the `skins` folder |
| `N` | natural skin tone |
| `-` / `+` | weaker / stronger skin tone |
| `I` | eye colour from the photos on / off |
| `H` | hair colour from the photos on / off |
| `E` | enhancer on / off |
| `[` / `]` | less / more enhancer strength |
| `S` | swap on / off |
| `D` | show the tracked face points and head angle |
| `Q` / `Esc` | quit |

### Use the AI swap as a webcam

**Kali / Linux:** start it with

```bash
./swapcam.sh
```

It creates the **Live Face Swap** and **Original Webcam** cameras (it asks for your password the first time), then starts `live_swap.py`. Pick **Live Face Swap** as the camera in Chrome, Firefox, Zoom, Meet, Teams, Discord or OBS; refresh the page if it was already open. Options go on the end, e.g. `./swapcam.sh --enhancer off --skin 6`. If `./livecam.sh` is running, stop it first: both use the same two cameras.

**Windows / macOS:** install [OBS Studio](https://obsproject.com), click **Start Virtual Camera** in it once and close OBS, then `pip install pyvirtualcam` and run `python live_swap.py --vcam`. Pick **OBS Virtual Camera** in your app.

The camera picture has a small **AI face swap** tag in the corner, so viewers can tell; `--no-label` removes it.

If it runs slowly on a CPU, try `--enhancer off` or `--detect-every 2`. See every option with `python live_swap.py --help`. A full side profile still won't look as good as a front view, because the swap model is low-resolution and was trained mostly on front-facing faces.

## Features

- **Real-time swap** from your webcam, about 30 fps on a normal laptop
- **Camera quality** switch: Fast (480p) for older laptops and virtual machines, Sharp (720p) for faster computers
- **Virtual webcam** on Linux that every browser and app can choose
- **Shared camera**: other apps keep working while the swap is running
- **Face library**: add as many photos as you like and switch between them instantly
- **Swap 2 people**: two people in front of the camera trade faces
- **Skin match**: adjusts the photo's skin tone and lighting to match yours
- **Edge blend** and **Strength** sliders for a natural or subtle look
- **Keep my mouth**: your real teeth and tongue show when you talk
- **Keep my eyes**: your real eyes and gaze show through
- **Every face in view**: put the photo on up to 4 people at once
- Browser app extras: **Snapshot** (PNG), **Record** (MP4 or WebM), **Stream view**, **front/back camera** switch on phones, **use a video file** instead of a camera, and a **tracking mesh** overlay

## Browser app: quick start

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

## Browser app: how to use

1. **Add photo**: pick a clear, front-facing photo with even light. The face is found automatically and saved to your library.
2. **Start camera** and allow access.
3. Tap a face in the library to wear it.
4. Fine-tune with **Edge blend**, **Skin match** and **Strength**.
5. Use the round buttons on the video to switch camera, take a snapshot, record, or open stream view.

On Windows or macOS, where the Linux virtual webcam isn't available, you can still send the browser app to a call: install OBS, add a **Window Capture** of the browser in stream view, click **Start Virtual Camera**, and choose **OBS Virtual Camera** in your call app.

## Kali in VirtualBox or VMware

The virtual machine has to see your webcam first:

- **VirtualBox**: Devices → Webcams → tick your camera (needs the VirtualBox Extension Pack)
- **VMware**: VM → Removable Devices → your camera → Connect

Check it worked with `ls /dev/video*`.

## How it works

1. **Tracking**: [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) finds 468 3D points on each face, every frame, on your own computer.
2. **Mesh**: the points on the photo are joined into a mesh of about 900 triangles (Delaunay triangulation).
3. **Warp**: each frame, the photo's triangles are drawn onto the matching points on your face (WebGL in the browser app, OpenCV in the virtual webcam). Nearer triangles are drawn on top, so the face holds together when you turn your head.
4. **Skin match**: the app compares the blurred colour at every point on both faces and shifts the photo's colours to match your skin and lighting.
5. **Blend**: the swapped face fades out towards the face outline so the edges disappear. Mouth and eye openings can be cut out so your real ones show through.
6. **Virtual webcam**: on Linux, `v4l2loopback` creates the "Live Face Swap" and "Original Webcam" cameras, and `ffmpeg` streams the finished frames into them. Any number of apps can read them at once.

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
| Low frame rate | Pick **Fast · 480p** under Camera quality, close other tabs, use Chrome or Edge, and make sure hardware acceleration is on in the browser settings. |
| No camera found in Kali VM | Pass the webcam through to the VM (see above) and check `ls /dev/video*`. |
| Port is busy | Run `./run.sh 8800` to use another port. |
| "Live Face Swap" isn't in the camera list | Start `./livecam.sh` first, then refresh the page or restart the app. Check it exists with `v4l2-ctl --list-devices`. |
| "Couldn't load v4l2loopback" | Your kernel was updated without its headers. Run `sudo apt full-upgrade -y && sudo reboot`, then `./install.sh` and `./livecam.sh` again. Secure Boot can also block the driver: turn it off or sign the module. |
| "Another app is holding the virtual camera driver" | Close OBS (its virtual camera uses the same driver) or any app using a virtual camera, then run `./livecam.sh` again. |
| Other apps say the camera is busy | While the swap runs, choose **Original Webcam** in those apps instead of your real webcam. |
| "No usable face photos found" | Put a clear, front-facing jpg or png in the `faces` folder, or use `--faces /path/to/photo.jpg`. |
| Slow, or the face lags behind your head | Use **Fast · 480p** in the browser app (the default), keep the virtual webcam at its default 640×480, and close other heavy apps. In a virtual machine, give it at least 2 processors. Running the browser app directly on Windows or macOS instead of in a VM is much faster. |

## Requirements

- Browser app: a recent Chrome, Edge, Firefox or Safari with WebGL, and internet on first load to download the face tracker
- Virtual webcam: Kali Linux, Debian or Ubuntu on a 64-bit PC, Python 3.9 or newer, and `sudo` access for the one-time install
- A webcam (or a video file)

## Project files

| File | What it is |
| --- | --- |
| `index.html` | The browser app: interface, face tracking, WebGL swap, recording |
| `run.sh` | Starts the browser app on a local server and opens it (Linux, Kali) |
| `livecam.py` | The virtual webcam program: webcam in, swapped face out to "Live Face Swap" |
| `livecam.sh` | Creates the virtual cameras and starts `livecam.py` |
| `swapcam.sh` | Creates the virtual cameras and starts `live_swap.py` (the AI swap engine) |
| `install.sh` | One-time setup for the virtual webcam |
| `requirements.txt` | Python packages for the virtual webcam |
| `live_swap.py` | AI swap engine: better at every angle, with a face enhancer (see above) |
| `faces/` | Put your face photos here (never uploaded to GitHub) |
| `skins/` | Skin tone sample photos for `live_swap.py` (never uploaded to GitHub) |
| `.nojekyll` | Makes GitHub Pages serve the files as they are |

## Privacy and responsible use

Everything runs on your own device. Photos, video and recordings are never uploaded. The browser app keeps its face library in your browser's local storage (delete faces with the × button), and the virtual webcam reads photos from the `faces` folder, which `.gitignore` keeps out of GitHub.

Only use faces of people who have agreed to it. Don't use face swaps to impersonate someone, deceive people or harass anyone, and follow the laws where you live.

## Credits

The 10 skin tones in `live_swap.py` are the [Monk Skin Tone Scale](https://skintone.google) by Ellis Monk with Google, used under the [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) licence.
