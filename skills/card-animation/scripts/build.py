#!/usr/bin/env python3
"""Render a ranked "Top N" 3D card animation (1080x1350, 30 fps) from a data JSON.

  uv run --no-project --with pillow --with numpy --with opencv-python-headless \\
      python build.py DATA.json OUT_DIR [--draft] [--stills 2.6 18.3] [--name top-trails]

Final run writes OUT_DIR/<name>.mp4, <name>.gif (720x900, 15 fps), <name>-small.gif (preset
under ~15 MB), poster.png, and check/ (12 frames from the mp4 plus a contact sheet).
"""
import argparse
import multiprocessing as mp
import re
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

import faces as F
import scene as S

R = None

GIF_FULL = "fps=15,scale=720:900:flags=lanczos,hqdn3d=0:0:6:6"
GIF_SMALL = "fps=10,scale=540:675:flags=lanczos,hqdn3d=0:0:8:8"
GIF_SMALL_COLORS = 128


def build_assets(data, cards, ss, bg_plate, card_plate, tex_dir=None):
    mat = F.card_material(card_plate)
    fr, bm = [], []
    for index, c in enumerate(cards, start=1):
        rgba, mask = F.make_face(c, mat)
        if tex_dir:
            Image.fromarray(rgba).save(tex_dir / f"face-{index:02d}.png")
        fr.append(rgba); bm.append(mask)
    return S.Renderer(ss, fr, bm, F.make_back(mat), F.make_background(bg_plate, ss), F.make_title(data, ss))


def _work(job):
    k, t, path = job
    Image.fromarray(S.render_frame(R, t)).save(path, compress_level=1)
    return k


def _init_worker(renderer, count):
    global R
    R = renderer
    F.configure(count)
    S.configure(count)
    F.cv2.setNumThreads(1)


def render(r, jobs, procs):
    with mp.Pool(min(procs, len(jobs)), initializer=_init_worker, initargs=(r, S.N)) as pool:
        for n, _ in enumerate(pool.imap_unordered(_work, jobs, chunksize=2)):
            if n % 90 == 0:
                print(f"  frame {n}/{len(jobs)}", flush=True)


def gif(ff, src, out, vf, colors, pal):
    subprocess.run(ff + src + ["-vf", f"{vf},palettegen=max_colors={colors}:stats_mode=diff", str(pal)], check=True)
    subprocess.run(ff + src + ["-i", str(pal), "-lavfi",
                               f"{vf}[x];[x][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle",
                               "-loop", "0", str(out)], check=True)
    pal.unlink()


def check_frames(ff, mp4, out_dir, total):
    """12 frames spread over the timeline plus a 4x3 contact sheet."""
    out_dir.mkdir(exist_ok=True)
    ts = [round(total * (k + 0.5) / 12, 2) for k in range(12)]
    sheet = Image.new("RGB", (4 * 270, 3 * 338))
    for k, t in enumerate(ts):
        p = out_dir / f"t{t:05.2f}.png"
        subprocess.run(ff + ["-ss", str(t), "-i", str(mp4), "-frames:v", "1", str(p)], check=True)
        im = Image.open(p).resize((270, 338), Image.LANCZOS)
        ImageDraw.Draw(im).text((6, 322), f"t={t}", fill=(255, 90, 90))
        sheet.paste(im, ((k % 4) * 270, (k // 4) * 338))
    sheet.save(out_dir / "sheet.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="data JSON (title, subtitle, accent, cards[])")
    ap.add_argument("out", help="output directory")
    ap.add_argument("--name", help="output file stem (default: slug of the title)")
    ap.add_argument("--draft", action="store_true", help="1x sampling, every 3rd frame, no encode")
    ap.add_argument("--stills", nargs="+", type=float, help="render only these seconds into OUT/check")
    ap.add_argument("--ss", type=int, help="supersampling (default 2, draft 1)")
    ap.add_argument("--procs", type=int, default=min(4, mp.cpu_count()))
    ap.add_argument("--background", type=Path, help="custom background image")
    ap.add_argument("--card-plate", type=Path, help="custom card material image")
    ap.add_argument("--keep-frames", action="store_true")
    args = ap.parse_args()

    if args.procs < 1 or (args.ss is not None and args.ss < 1):
        ap.error("--procs and --ss must be positive integers")
    if args.name and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        ap.error("--name must be a filename stem using letters, numbers, hyphens or underscores")
    if not (args.draft or args.stills is not None) and not shutil.which("ffmpeg"):
        ap.error("FFmpeg is required for MP4 and GIF output")

    F.cv2.setNumThreads(1)
    data, cards = F.load_data(args.data)
    F.configure(len(cards))
    S.configure(len(cards))
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    name = args.name or re.sub(r"[^a-z0-9]+", "-", data["title"].lower()).strip("-") or "card-animation"
    ss = args.ss or (1 if args.draft else 2)
    nframes = round(S.TOTAL * S.FPS)
    print(f"{len(cards)} cards, {S.TOTAL:.2f} s, {nframes} frames, ss={ss}, last card lands {S.LAST_LAND:.2f} s")
    tex = out / "textures"; tex.mkdir(exist_ok=True)
    r = build_assets(data, cards, ss, args.background, args.card_plate, tex)

    if args.stills is not None:
        chk = out / "check"; chk.mkdir(exist_ok=True)
        render(r, [(k, t, str(chk / f"still-{t:05.2f}.png")) for k, t in enumerate(args.stills)], args.procs)
        return
    fdir = out / (".frames-draft" if args.draft else ".frames")
    shutil.rmtree(fdir, ignore_errors=True); fdir.mkdir()
    step = 3 if args.draft else 1
    render(r, [(k, k / S.FPS, str(fdir / f"f_{k // step:04d}.png")) for k in range(0, nframes, step)], args.procs)
    if args.draft:
        print("draft frames in", fdir, f"(every 3rd frame, f_NNNN = {3 / S.FPS:.2f} s steps)")
        return

    ff = ["ffmpeg", "-y", "-loglevel", "error", "-filter_threads", "2", "-filter_complex_threads", "2"]
    mp4 = out / f"{name}.mp4"
    src = ["-framerate", str(S.FPS), "-i", str(fdir / "f_%04d.png")]
    subprocess.run(ff + src + ["-c:v", "libx264", "-threads", str(args.procs), "-preset", "slow", "-crf", "16", "-tune", "film",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], check=True)
    # GIFs from the lossless frames (codec noise in an mp4 source changes every pixel and bloats
    # the GIF); temporal-only denoise keeps static regions identical between frames
    gif(ff, src, out / f"{name}.gif", GIF_FULL, 256, out / ".pal.png")
    gif(ff, src, out / f"{name}-small.gif", GIF_SMALL, GIF_SMALL_COLORS, out / ".pal.png")
    Image.fromarray(S.render_frame(r, S.LAST_LAND + S.SETTLE + 0.3)).save(out / "poster.png")
    check_frames(ff, mp4, out / "check", S.TOTAL)
    if not args.keep_frames:
        shutil.rmtree(fdir)
    for f in (mp4, out / f"{name}.gif", out / f"{name}-small.gif", out / "poster.png"):
        print(f"{f.stat().st_size / 1e6:7.1f} MB  {f}")


if __name__ == "__main__":
    main()
