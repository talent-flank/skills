"""Card face textures, background and title layer, composed with Pillow.

Layout values are in final-frame pixels of a grid card (L.card_w x L.card_h at 1080x1350) and
multiplied by L.ts for the 2048 px texture, so on-screen text sizes are predictable.
Call configure(n) before anything else: it sizes the 2-column grid for n cards.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

SKILL = Path(__file__).resolve().parent.parent
FONTS = SKILL / "assets" / "fonts"

W, H = 1080, 1350
MARGIN_X, GUTTER_X = 44, 26
GRID_TOP, GRID_BOTTOM = 254, 1306
TEX_W = 2048
NOTCH_W, NOTCH_H = 26, 44  # folded corner notch in final-frame pixels

# Default charcoal and brass palette
VOID = (22, 24, 28)        # #16181C
SHEET = (36, 40, 47)       # #24282F
BRASS = (198, 154, 58)     # #C69A3A
BRASS_HI = (235, 205, 118)  # #EBCD76
TEXT = (231, 206, 154)     # #E7CE9A pale brass
TEXT_STRONG = (244, 234, 218)  # #F4EADA
MUTED = (154, 161, 172)    # #9AA1AC
TAG = (190, 196, 205)


class Layout:
    n = 6
    rows = 3
    gutter_y = 26
    card_w = card_h = ts = tex_h = 0
    compact = False


L = Layout()


def configure(n):
    L.n = n
    L.rows = math.ceil(n / 2)
    L.gutter_y = 26 if L.rows <= 3 else 18
    L.card_w = (W - 2 * MARGIN_X - GUTTER_X) / 2
    L.card_h = min(420, (GRID_BOTTOM - GRID_TOP - (L.rows - 1) * L.gutter_y) / L.rows)
    grid_height = L.rows * L.card_h + (L.rows - 1) * L.gutter_y
    L.grid_top = (GRID_TOP + GRID_BOTTOM - grid_height) / 2
    L.ts = TEX_W / L.card_w
    L.tex_h = round(L.card_h * L.ts)
    L.compact = L.card_w / L.card_h > 1.9   # 4+ rows: horizontal face layout
    return L


def slot_center(i):
    col, row = i % 2, i // 2
    x = MARGIN_X + L.card_w / 2 + col * (L.card_w + GUTTER_X)
    y = L.grid_top + L.card_h / 2 + row * (L.card_h + L.gutter_y)
    if L.n % 2 == 1 and i == L.n - 1:   # odd count: last card centred
        x = W / 2
    return x, y


# ---------------------------------------------------------------- fonts
def font(name, size, weight=None, width=None):
    path = {
        "display": "SairaSemiCondensed-Bold.ttf",
        "display-semi": "SairaSemiCondensed-SemiBold.ttf",
        "display-med": "SairaSemiCondensed-Medium.ttf",
        "body": "Saira-VF.ttf",
        "mono": "MartianMono-VF.ttf",
    }[name]
    f = ImageFont.truetype(str(FONTS / path), max(1, round(size)))
    if name in ("body", "mono"):
        f.set_variation_by_axes([weight or 400, width or 100])
    return f


def text_len(text, f, tracking=0.0):
    return f.getlength(text) + tracking * max(0, len(text) - 1)


def draw_text(draw, x, y, text, f, fill, tracking=0.0, anchor="ls"):
    if anchor == "rs":
        x = x - text_len(text, f, tracking)
    if tracking == 0:
        draw.text((x, y), text, font=f, fill=fill, anchor="ls")
        return
    for ch in text:
        draw.text((x, y), ch, font=f, fill=fill, anchor="ls")
        x += f.getlength(ch) + tracking


def fit_font(name, size, text, max_w, tracking=0.0, min_size=10, **kw):
    """Largest size <= size that fits max_w. Below min_size only to avoid overflow, with a warning."""
    f = font(name, size, **kw)
    while text_len(text, f, tracking) > max_w and size > 8:
        size -= 1
        f = font(name, size, **kw)
    if size < min_size:
        print(f"  warning: '{text}' shrunk below its minimum size to fit; shorten it in the data JSON")
    return f


# ---------------------------------------------------------------- brass
def brass_plate(w, h, seed=0, angle_deg=35.0):
    """Brushed brass: resting tone into highlight along a light direction, with streaks."""
    w, h = max(1, w), max(1, h)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.deg2rad(angle_deg)
    t = xx * np.cos(a) + yy * np.sin(a)
    t = (t - t.min()) / max(1e-6, t.max() - t.min())
    k = np.clip(1.0 - t * 1.15, 0, 1) ** 1.6 * 0.85 + 0.15 * np.exp(-((t - 0.72) / 0.12) ** 2)
    lo, hi = np.array(BRASS, np.float32), np.array(BRASS_HI, np.float32)
    img = lo[None, None] * (1 - k[..., None]) + hi[None, None] * k[..., None]
    streak = rng.normal(0, 1, (h, max(4, w // 8))).astype(np.float32)
    streak = cv2.resize(streak, (w, h), interpolation=cv2.INTER_CUBIC)
    streak = cv2.GaussianBlur(streak, (0, 0), sigmaX=3, sigmaY=0.6)
    img *= (1 + 0.035 * streak[..., None])
    return np.clip(img, 0, 255).astype(np.uint8)


def paste_gradient_text(base, draw_fn, seed=0, angle=35.0):
    mask = Image.new("L", base.size, 0)
    draw_fn(ImageDraw.Draw(mask))
    bbox = mask.getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        base.paste(Image.fromarray(brass_plate(x1 - x0, y1 - y0, seed, angle)), (x0, y0), mask.crop(bbox))
    return mask


# ---------------------------------------------------------------- data
def load_data(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not 2 <= len(data["cards"]) <= 10:
        raise ValueError("Provide 2 to 10 cards.")
    cards = []
    for k, c in enumerate(data["cards"]):
        img = c.get("image") or ""
        if img:
            img = str((path.parent / img).resolve())
        cards.append({
            "rank": str(c.get("rank") or f"{k + 1:02d}"),
            "name": c["name"].upper(),
            "label": c.get("label", ""),
            "line": c.get("line", ""),
            "tag": (c.get("tag") or "").upper(),
            "highlight": c.get("highlight", ""),
            "detail": (c.get("detail") or "").upper(),
            "image": img,
        })
    return data, cards


def monogram(name):
    words = [w for w in name.replace(",", " ").replace(".", " ").split() if w]
    if not words:
        return "?"
    if len(words) == 1:
        return words[0] if len(words[0]) <= 3 else words[0][0]
    return words[0][0] + words[1][0]


# ---------------------------------------------------------------- card face
def card_material(plate_path):
    """Charcoal sheet at the card's exact aspect: crop, never stretch."""
    src = Image.open(plate_path).convert("RGB") if plate_path else Image.new("RGB", (4, 4), SHEET)
    sw, sh = src.size
    want = TEX_W / L.tex_h
    if sw / sh > want:
        nw = round(sh * want); x0 = (sw - nw) // 2; src = src.crop((x0, 0, x0 + nw, sh))
    else:
        nh = round(sw / want); y0 = (sh - nh) // 2; src = src.crop((0, y0, sw, y0 + nh))
    a = np.asarray(src.resize((TEX_W, L.tex_h), Image.LANCZOS)).astype(np.float32)
    lum = a.mean(axis=2)
    soft = cv2.GaussianBlur(lum, (0, 0), 5)
    detail = (lum - soft) * 0.45                 # weave kept as grain, never moire
    broad = cv2.GaussianBlur(lum, (0, 0), 120)
    broad = (broad - broad.mean()) * 0.35
    out = np.array(SHEET, np.float32)[None, None] + (detail + broad)[..., None]
    yy, xx = np.mgrid[0:L.tex_h, 0:TEX_W].astype(np.float32)
    g = 1.0 - (xx / TEX_W * 0.6 + yy / L.tex_h * 0.4)
    out += (g[..., None] - 0.5) * np.array([10, 11, 12], np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def notch_polygon(w, h, nw, nh):
    return [(0, 0), (w - nw, 0), (w, nh), (w, h), (0, h)]


def _tile(img, brass_mask, card, x, y, size, seed, P):
    """Brass monogram facet, or the card's own image (logo/photo) cover-cropped into it."""
    tn = size * 0.2
    m = Image.new("L", img.size, 0)
    ImageDraw.Draw(m).polygon([(P(x), P(y)), (P(x + size - tn), P(y)), (P(x + size), P(y + tn * 1.7)),
                               (P(x + size), P(y + size)), (P(x), P(y + size))], fill=255)
    if card["image"]:
        pic = ImageOps.fit(Image.open(card["image"]).convert("RGB"), (P(size), P(size)), Image.LANCZOS)
        layer = Image.new("RGB", img.size)
        layer.paste(pic, (P(x), P(y)))
        img.paste(layer, (0, 0), m)
        edge = Image.new("L", img.size, 0)
        ImageDraw.Draw(edge).line([(P(x), P(y + size)), (P(x + size), P(y + size))], fill=255, width=P(2))
        img.paste(Image.fromarray(brass_plate(*img.size, seed, 10)), (0, 0), edge)
        return
    img.paste(Image.fromarray(brass_plate(*img.size, seed, 40)), (0, 0), m)
    brass_mask.paste(255, (0, 0), m)
    mono = monogram(card["name"])
    mf = fit_font("display", P(size * (0.56 if len(mono) <= 2 else 0.46)), mono, P(size - 20))
    ImageDraw.Draw(img).text((P(x + size / 2), P(y + size / 2)), mono, font=mf, fill=VOID, anchor="mm")


def _footer(img, d, brass_mask, card, x_left, x_right, yb, seed, P, tag_size=21, highlight_size=26, detail_row_y=None):
    """Compact footer: detail (and the tag when it fits) on the left, highlight on the right."""
    tag_track = 1.6
    tg = font("display-semi", P(tag_size))
    highlight = card["highlight"].upper() if card["highlight"] else ""
    highlight_min = text_len(highlight, font("display", P(20))) + P(16) if highlight else 0
    # left text, best first: detail + tag, detail alone, tag alone. The detail is kept over the tag.
    detail, tag = card["detail"], card["tag"]
    options = [" / ".join(x for x in (detail, tag) if x)] + ([detail] if detail and tag else []) + ([""] if not detail else [])
    left = options[-1]
    for o in options:
        if text_len(o, tg, P(tag_track)) + highlight_min <= P(x_right - x_left):
            left = o
            break
    if left == detail and detail and text_len(detail, tg, P(tag_track)) + highlight_min > P(x_right - x_left) and detail_row_y:
        # detail and highlight do not fit side by side at their minimum sizes: detail gets its own row
        # above the crease, the footer keeps the tag (when it fits) and the highlight at full size
        draw_text(d, P(x_left), P(detail_row_y), detail, tg, TAG, tracking=P(tag_track))
        left = tag if tag and text_len(tag, tg, P(tag_track)) + highlight_min <= P(x_right - x_left) else ""
    card = dict(card, tag=left)
    tag_w = text_len(left, tg, P(tag_track)) if left else 0
    if highlight:
        avail = P(x_right - x_left) - tag_w - (P(16) if tag_w else 0)
        pf = fit_font("display", P(highlight_size), highlight, avail, min_size=P(20))
        m = paste_gradient_text(img, lambda dd: draw_text(dd, P(x_right), P(yb + 1), highlight, pf, 255, anchor="rs"),
                                seed + 20, 20)
        brass_mask.paste(255, (0, 0), m)
    if card["tag"]:
        draw_text(d, P(x_left), P(yb), card["tag"], tg, TAG, tracking=P(tag_track))


def _crease(img, x0, x1, y, P):
    c = Image.new("L", img.size, 0)
    ImageDraw.Draw(c).line([(P(x0), P(y)), (P(x1), P(y))], fill=255, width=P(1.2))
    img.paste(Image.new("RGB", img.size, BRASS_HI), (0, 0), c.point(lambda v: v * 0.30))


def make_face(card, material):
    P = lambda v: round(v * L.ts)
    cw, ch = L.card_w, L.card_h
    img = Image.fromarray(material.copy()).convert("RGB")
    d = ImageDraw.Draw(img)
    brass_mask = Image.new("L", img.size, 0)
    seed = sum(map(ord, card["rank"]))

    edge = Image.new("L", img.size, 0)
    ImageDraw.Draw(edge).polygon(
        [(P(9), P(9)), (P(cw - NOTCH_W - 4), P(9)), (P(cw - 9), P(NOTCH_H + 4)),
         (P(cw - 9), P(ch - 9)), (P(9), P(ch - 9))], outline=255, width=P(1))
    img.paste(Image.new("RGB", img.size, (255, 255, 255)), (0, 0), edge.point(lambda v: v * 0.07))

    if not L.compact:
        # tall face (up to 3 rows): tile + rank header, name, label, line, crease, footer
        pad, tsz = 28, 82
        inner = cw - 2 * pad
        _tile(img, brass_mask, card, pad, pad, tsz, seed, P)
        rf = font("display", P(56))
        rx, rb = P(cw - pad - NOTCH_W + 4), P(pad + tsz - 2)
        m = paste_gradient_text(img, lambda dd: draw_text(dd, rx, rb, card["rank"], rf, 255, anchor="rs"),
                                seed + 10, 60)
        brass_mask.paste(255, (0, 0), m)
        # kicker: the tag beside the tile, split on " / " into up to two spec lines
        kx = pad + tsz + 18
        kw = (rx - text_len(card["rank"], rf)) / L.ts - 16 - kx
        parts = [t.strip() for t in card["tag"].split(" / ") if t.strip()]
        lines = parts if len(parts) <= 2 else [" / ".join(parts[:2]), " / ".join(parts[2:])]
        track = 1.6
        for j, ln in enumerate(lines):
            kf = fit_font("display-semi", P(20), ln, P(kw), tracking=P(track), min_size=P(20))
            yb = pad + tsz / 2 + (7 if len(lines) == 1 else (-6 + 26 * j))
            draw_text(d, P(kx), P(yb), ln, kf, TAG, tracking=P(track))
        yc = 176
        draw_text(d, P(pad), P(yc), card["name"], fit_font("display", P(58), card["name"], P(inner),
                                                              min_size=P(44)), TEXT_STRONG)
        draw_text(d, P(pad), P(yc + 40), card["label"],
                  fit_font("body", P(30), card["label"], P(inner), min_size=P(22), weight=500), TEXT)
        draw_text(d, P(pad), P(yc + 73), card["line"],
                  fit_font("body", P(23), card["line"], P(inner), min_size=P(20), weight=400), MUTED)
        _crease(img, pad, cw - pad, ch - 62, P)
        # footer: highlight in brass (left), detail (right)
        yb = ch - 26
        highlight = card["highlight"].upper() if card["highlight"] else ""
        detail_font = font("display-semi", P(20))
        detail_width = text_len(card["detail"], detail_font, P(track)) if card["detail"] else 0
        if highlight:
            avail = P(inner) - detail_width - (P(18) if detail_width else 0)
            pf = fit_font("display", P(27), highlight, avail, min_size=P(22))
            m = paste_gradient_text(img, lambda dd: draw_text(dd, P(pad), P(yb + 1), highlight, pf, 255), seed + 20, 20)
            brass_mask.paste(255, (0, 0), m)
        if card["detail"]:
            draw_text(d, P(cw - pad), P(yb), card["detail"], detail_font, TAG, tracking=P(track), anchor="rs")
    else:
        # compact face (4+ rows): left column tile + rank, right column text
        pad = 16
        tsz = min(66, ch - 2 * pad - 50)
        _tile(img, brass_mask, card, pad, pad, tsz, seed, P)
        rf = font("display", P(40))
        m = paste_gradient_text(img, lambda dd: draw_text(dd, P(pad - 1), P(pad + tsz + 44), card["rank"], rf, 255),
                                seed + 10, 60)
        brass_mask.paste(255, (0, 0), m)
        x = pad + tsz + 18
        inner = cw - x - pad - 8
        draw_text(d, P(x), P(pad + 34), card["name"],
                  fit_font("display", P(48), card["name"], P(inner - NOTCH_W), min_size=P(40)), TEXT_STRONG)
        draw_text(d, P(x), P(pad + 66), card["label"],
                  fit_font("body", P(25), card["label"], P(inner), min_size=P(20), weight=500), TEXT)
        if ch >= 180 and card["line"]:
            draw_text(d, P(x), P(pad + 94), card["line"],
                      fit_font("body", P(21), card["line"], P(inner), min_size=P(20), weight=400), MUTED)
        _crease(img, x, cw - pad, ch - 46, P)
        _footer(img, d, brass_mask, card, x, cw - pad, ch - 16, seed, P, tag_size=20, highlight_size=23,
                detail_row_y=ch - 56 if ch >= 180 else None)

    alpha = Image.new("L", img.size, 0)
    ImageDraw.Draw(alpha).polygon(notch_polygon(TEX_W, L.tex_h, P(NOTCH_W), P(NOTCH_H)), fill=255)
    return np.dstack([np.asarray(img), np.asarray(alpha)]), np.asarray(brass_mask)


def make_back(material):
    img = Image.fromarray((material.astype(np.float32) * 0.62).astype(np.uint8))
    alpha = Image.new("L", img.size, 0)
    ImageDraw.Draw(alpha).polygon(notch_polygon(TEX_W, L.tex_h, round(NOTCH_W * L.ts), round(NOTCH_H * L.ts)),
                                  fill=255)
    return np.dstack([np.asarray(img), np.asarray(alpha)])


# ---------------------------------------------------------------- background + title
def make_background(plate_path, ss):
    bw, bh = W * ss, H * ss
    if not plate_path:
        yy, xx = np.ogrid[0:bh, 0:bw]
        glow = np.exp(-3.2 * ((xx / bw - 0.64) ** 2 + (yy / bh - 0.64) ** 2))
        return (np.array(VOID) + glow[..., None] * [14, 17, 22]).astype(np.uint8)
    src = Image.open(plate_path).convert("RGB")
    sw, sh = src.size
    scale = max(bw / sw, bh / sh)
    src = src.resize((round(sw * scale), round(sh * scale)), Image.LANCZOS)
    x0 = (src.size[0] - bw) // 2
    y0 = src.size[1] - bh   # keep the bottom edge (useful when the image is grounded at the bottom)
    a = np.asarray(src.crop((x0, y0, x0 + bw, y0 + bh))).astype(np.float32)
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    zone = np.clip(1 - (yy / (bh * 0.22)), 0, 1) * np.clip(1 - xx / (bw * 0.8), 0, 1)
    a *= (1 - 0.25 * zone[..., None])   # calm void under the title
    return np.clip(a, 0, 255).astype(np.uint8)


def make_title(data, ss):
    img = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    P = lambda v: round(v * ss)
    x0 = MARGIN_X + 2
    title = data["title"].upper()
    accent = (data.get("accent") or "").upper()
    af = font("display", P(64))
    room = P(W - 2 * MARGIN_X - 60) - text_len(accent, af, P(2)) if accent else P(W - 2 * MARGIN_X)
    tf = fit_font("display", P(118), title, room, tracking=P(-1), min_size=P(70))
    draw_text(d, P(x0 - 4), P(150), title, tf, TEXT_STRONG + (255,), tracking=P(-1))
    sub = " ".join((data.get("subtitle") or "").split()).upper()
    sf = fit_font("mono", P(19), sub, P(W - 2 * MARGIN_X), tracking=P(19 * 0.18),
                  min_size=P(16), weight=400, width=100)
    draw_text(d, P(x0), P(206), sub, sf, MUTED + (255,), tracking=P(19 * 0.18))
    masks = []
    rule = Image.new("L", img.size, 0)
    ImageDraw.Draw(rule).polygon([(P(x0), P(224)), (P(x0 + 120), P(224)), (P(x0 + 114), P(230)),
                                  (P(x0 - 6), P(230))], fill=255)
    masks.append((rule, 3, 10))
    if accent:
        mark = Image.new("L", img.size, 0)
        draw_text(ImageDraw.Draw(mark), P(W - MARGIN_X), P(104), accent, af, 255, tracking=P(2), anchor="rs")
        masks.append((mark, 4, 55))
    for m, seed, ang in masks:
        bb = m.getbbox()
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        layer.paste(Image.fromarray(brass_plate(bb[2] - bb[0], bb[3] - bb[1], seed, ang)).convert("RGBA"), bb[:2])
        layer.putalpha(m)
        img = Image.alpha_composite(img, layer)
    return np.asarray(img)
