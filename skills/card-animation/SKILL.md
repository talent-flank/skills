---
name: card-animation
description: Render a ranked set of 2 to 10 items as a looping 3D card animation with MP4, GIF, and poster output. Use for animated Top N lists, rankings, and showcase cards that lift from a stack and settle into a grid.
---

# Card Animation

The CPU renderer makes a 1080 × 1350 portrait animation. Cards turn in a stack, lift into a readable front-facing view one at a time, settle into two columns, and return to the opening stack.

## Prepare the data

Start with [the fictional trail example](assets/examples/top-trails.json). Create a UTF-8 JSON file with a `title` and 2–10 `cards`, in display order. Optional `subtitle` adds context below the title and optional `accent` places a short brand mark at the top right.

Each card requires a `name`. Optional fields are:

| Field | Use |
| --- | --- |
| `rank` | Custom rank. Defaults to `01`, `02`, and so on. |
| `label` | Secondary heading, such as a category or role. |
| `line` | Short description. Aim for 40 characters or fewer. |
| `tag` | Short facts separated by ` / `. Use up to two short phrases for 5–6 cards. |
| `highlight` | Brief highlighted value in the footer. |
| `detail` | Brief secondary footer text. Keep it short when paired with `highlight`. |
| `image` | Local photo or logo, resolved relative to the data file. Replaces the monogram tile. |

Use the supplied facts for real items. Use fictional content when the user asks for an example. Keep the payload short enough to read during the hold. Large lists use compact cards, where descriptions may be omitted and tags only show when they fit.

The default style uses a charcoal background and brass edges. Add a logo or photo via `image` and a wordmark via `accent`. To supply custom art, pass a text-free image via `--background` or `--card-plate`. The latter adds texture to the charcoal material. Both are cover-cropped.

## Build and inspect

Use Python 3.10+ with Pillow, NumPy, and opencv-python-headless. Final encoding also needs FFmpeg with libx264 on PATH. Resolve `SKILL_DIR` to this installed skill folder and choose an output directory for this animation. These commands use the dependencies installed in the active Python environment.

```bash
python "$SKILL_DIR/scripts/check_bounds.py" data.json
python "$SKILL_DIR/scripts/build.py" data.json output --draft
python "$SKILL_DIR/scripts/build.py" data.json output
```

Check for zero out-of-frame frames. Preview `output/.frames-draft/` at the stack, front-facing hold, travel and final grid. Draft frames are spaced 0.1 seconds apart. Use `--stills 2.8 18.4` in place of `--draft` to inspect specific times. Shorten text that triggers a fit warning. Preserve the readable hero and grid holds when changing timing in `scripts/scene.py`.

The final build produces an H.264 MP4 at 30 fps, a 720 × 900 GIF at 15 fps, a 540 × 675 GIF at 10 fps, and `poster.png`. Inspect `output/check/sheet.png` and representative full-size check frames for legibility, clipping, and smooth transitions. GIFs are encoded from the lossless frames. A static background helps keep them small. `--name` overrides the output stem, `--keep-frames` retains the temporary PNGs, and `--procs 1` reduces concurrent rendering on memory-constrained machines.
