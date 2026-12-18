# Invisibility Cloak

A real-time webcam effect that makes saturated red fabric disappear by replacing it
with a saved view of the room. Built with Python, OpenCV, and NumPy. No model
training, cloud services, or downloaded model weights are required.

## What you need

- Python 3.12 and a webcam.
- Plain, matte, strongly saturated red fabric, such as red felt.
- A fixed camera position and steady, even lighting.
- A room and outfit without other objects matching the cloth's red.

## Setup and run

From this project directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python invisibility_cloak.py
```

After setup, macOS users can also double-click `Start.command`.
On Windows, activate the environment with `.venv\Scripts\activate`.

1. Leave the camera's view with the cloth during the automatic seven-second countdown.
2. Stay out while **KEEP ROOM EMPTY** appears. The app combines 20 background frames
   using a pixel-wise median.
3. When **READY** appears, return and hold up the cloth.

Keep the camera still. Press **B** to capture a new background after moving it or
changing the lighting. Each launch captures a fresh background; nothing is saved
or uploaded by the live app.

## Controls

Click the main preview window before using keyboard shortcuts.

| Control | Action |
| --- | --- |
| B | Recapture the background |
| M | Show or hide the detection mask |
| Q / Escape | Quit |

Closing the main preview also exits. The effect starts automatically after capture.

## How it works

1. **Capture:** OpenCV reads webcam frames and mirrors the preview.
2. **Background:** NumPy takes the median of several empty-room frames to reduce
   changing noise. It does not remove a stationary person from the scene.
3. **Detection:** OpenCV converts the image to HSV and selects strong red pixels at
   both ends of the hue range.
4. **Cleanup:** Morphological opening removes small speckles; closing fills small
   gaps. Gaussian blur softens the mask boundary.
5. **Compositing:** The mask blends the saved background into the detected cloth area.

The red range uses OpenCV hue values **0–3 or 175–179**, saturation of at least
**200**, and brightness of at least **25**. These fixed thresholds target saturated
red felt and exclude less saturated pink and peach tones.

In the mask preview, white means replacement and black means the original camera
image. Cleanup uses a 7×7 elliptical kernel; a 5×5 Gaussian blur softens the edges.

## Options

```bash
python invisibility_cloak.py --camera 1
python invisibility_cloak.py --countdown 10 --samples 30
python invisibility_cloak.py --width 640 --height 480
python invisibility_cloak.py --no-mirror
python invisibility_cloak.py --help
```

The app requests 1280×720 at 30 FPS and caps processing at 1280×720. Actual capture
settings and FPS depend on the camera and computer. Background capture and rendering
use the same mirrored coordinates, or unmirrored coordinates with `--no-mirror`.

## Troubleshooting and limitations

- **Camera unavailable:** close other camera apps or try `--camera 1`. On macOS,
  enable camera access for the launching app under **System Settings → Privacy &
  Security → Camera**, then restart that app.
- **A frozen person appears inside the cloth:** recapture with the room completely empty.
- **Parts of the cloth stay visible:** use more even lighting and saturated red
  fabric. Shadows, reflections, motion blur, and faded fabric can fall outside the key.
- **Another object disappears:** this is color detection, not semantic fabric or
  skin recognition. Other objects, including lips, can be selected if their color
  matches the felt.
- **The background looks misaligned:** keep the camera fixed and recapture after
  moving it. A saved image cannot follow changes to objects hidden behind the cloth.

The app provides a live preview. Use screen recording to record it.

## Tests

These checks do not open a camera:

```bash
python invisibility_cloak.py --self-test
python -m unittest discover -s tests -v
```

Tests cover red detection and hue wraparound, rejection of less saturated skin-like
colors, mask cleanup, compositing, background capture, automatic
startup, mirroring, mask controls, and resource cleanup. Physical camera permissions, window
interaction, and fabric accuracy require a live webcam check.

## Project files

- `invisibility_cloak.py` — the complete live app.
- `requirements.txt` — runtime dependencies.
- `Start.command` — macOS launcher.
- `tests/` — camera-free regression checks.

Local environments, video exports, source footage, and local credential files are
excluded from Git by `.gitignore`.
