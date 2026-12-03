# Card Animation

An agent skill and standalone Python renderer for ranked 3D card animations. Renders looping portrait MP4s and GIFs, plus a poster.

## Install

With Node.js 22.20 or later, run this from your project:

```bash
npx skills add talent-flank/skills --skill card-animation
```

Choose your agent when prompted. Add `-g` to install for all your projects. In Codex, invoke `$card-animation` with your ranked items.

## Run the renderer directly

To render the included fictional trail example from this checkout, install Python 3.10+ and FFmpeg with libx264, then run these commands from a POSIX shell. On Windows, use `py -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install Pillow numpy opencv-python-headless
python skills/card-animation/scripts/build.py skills/card-animation/assets/examples/top-trails.json output
```

The [skill instructions](skills/card-animation/SKILL.md) cover input fields, previews, and custom artwork. The included fonts retain their respective SIL Open Font License notices.
