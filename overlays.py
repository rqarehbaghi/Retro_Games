#!/usr/bin/env python3
"""
Rendering, driven entirely by a JSON spec.

studio.py decides WHAT to say and when; everything about how it looks lives
here and, at runtime, in the overlays.json written beside each video. That
split is the point: text, size, colour, position and timing become data you can
edit and re-render, instead of constants buried in a filter string.

    studio.py   ->  overlays.json  ->  restyle.py
                        (edit it)

Both studio.py and restyle.py render through render_spec() below, so a video
re-rendered after an edit goes through exactly the same path as the original
and the two cannot drift.
"""
import json
import os
import subprocess
import tempfile
import time

DEFAULT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

TRANSITIONS = ("none", "fade", "dissolve", "pixelize")
OUT_FPS = 60
BLUR_DOWNSCALE = 8

# The console draws its status bar across the bottom of the picture -- roughly
# the last fifth on an NES. Text dropped on top of it makes both unreadable.
HUD_TOP = 0.82

# Average advance width as a fraction of font size, used only when Pillow is
# missing and text cannot be measured. ~0.55 suits a proportional sans; a
# fixed-cell pixel face such as Press Start 2P is nearer 1.0.
CHAR_WIDTH_RATIO = 0.55

# Every default the renderer has. Anything here can be overridden per video in
# overlays.json, and anything in "caption" can be overridden per line.
DEFAULT_STYLE = {
    "font": DEFAULT_FONT,
    "title_font": DEFAULT_FONT,
    "char_width_ratio": CHAR_WIDTH_RATIO,
    "transition": "fade",
    "transition_seconds": 0.25,
    "blur": 20,
    "crf": 18,
    # Encoding: "x264" (default), "nvenc", or "auto" (NVENC when a test encode
    # succeeds, else x264). Measured on 2 minutes of a 1080p clean render:
    # x264 "slow" 1.62x real time, "veryfast" 1.81x at the same file size and
    # no visible difference on pixel art -- so the preset was never the cost
    # (the blur was, see build_filter).
    #
    # x264 is the default because NVENC LOST on the owner's machine (RTX 4090
    # laptop, WSL2), measured with x264 and NVENC alternating over 3 rounds of
    # the full filter+encode pipeline: x264 1.28-1.50x real time, NVENC
    # 0.66-0.79x. Worse, 3 of 18 NVENC encodes FAILED ("Conversion failed!",
    # "Failed unlocking input buffer") -- unacceptable for a render that runs
    # for hours. Matching quality also costs more space: NVENC cq 28 scores
    # SSIM 23.9 dB against x264 crf 18's 23.6 dB, at 453 vs 318 MB/hour.
    "encoder": "x264",
    "x264_preset": "veryfast",
    "nvenc_preset": "p5",
    # NVENC constant-quality target, set to MATCH x264 crf 18 on this footage
    # (cq 28: SSIM 23.86 dB vs 23.62 dB; cq 25 25.0 dB, cq 31 23.0 dB).
    "nvenc_cq": 28,
    # Encode every output at the same time. The filter graph is mostly
    # single-threaded, so separate processes use the other cores.
    "parallel_outputs": True,
    "oversample": 8,
    # size_div divides the SHORT EDGE of the frame (see text_size), so one
    # setting renders the same size in both outputs. A LARGER number still
    # means SMALLER text -- these are 10% smaller than the previous values.
    #
    # Title and watermark use the same solid white plate as captions. They
    # were left on black text + white outline + faint white shadow when the
    # captions moved to a plate, and a rendered 16:9 frame of the Tetris run
    # showed the title merging into the game's SCORE row -- unreadable -- and
    # the watermark barely visible over the blurred band.
    "title": {
        "size_div": 40,
        "color": "black",
        "border_color": "white",
        "y_frac": 0.045,
        "case": "sentence",
        # On 16:9 the picture fills the height, so the title plate sits on the
        # game itself -- on Tetris it covered both players' scores for the
        # whole video. It shows for this many seconds at the start and then
        # goes. On 9:16 it sits in the blurred band and stays up. null keeps it
        # up on 16:9 too.
        "wide_seconds": 5.0,
        "box": True,
        "box_color": "white",
        "box_pad": 12,
        "border_w": 0,
        "shadow": False,
        "shadow_color": "white@0.75",
        "shadow_x": 3,
        "shadow_y": 3,
    },
    "caption": {
        "size_div": 29,
        "color": "black",
        "border_color": "white",
        # How long a caption stays up, from reading speed rather than a flat
        # number. Published standards assume the subtitle is what you are
        # LOOKING AT: Netflix allows up to 20 characters per second, the BBC
        # targets 160-180 wpm which is about 15. Here the viewer is reading and
        # watching a game at the same time, so 10 is deliberately slower than
        # either. Floor is well above Netflix's 5/6 second minimum, because a
        # caption that flashes is worse than one that lingers -- the floor is
        # what a short caption actually gets, so it sets the real minimum;
        # ceiling is
        # Netflix's 7 seconds.
        "cps": 10.0,
        "min_hold": 3.0,
        "max_hold": 7.0,
        "max_lines": 2,
        "y_frac_vertical": 0.80,   # into the blurred band, clear of the game
        "y_frac_wide": HUD_TOP - 0.08,   # lower third, above the status bar
        # "sentence" capitalises the first letter of each sentence; "upper",
        # "lower" and "none" are the alternatives.
        "case": "sentence",
        # A solid white plate behind black text. A white DROP SHADOW was the
        # previous look and it failed on this game: the sky in World 1-1 is
        # near-white, so the shadow vanished into it and the letters were
        # black-on-pale with nothing separating them. A plate is legible over
        # any frame, which is the whole job. borderw goes to 0 because a white
        # outline on a white plate only eats into the glyphs.
        "box": True,
        "box_color": "white",
        "box_pad": 14,
        "border_w": 0,
        "shadow": False,
        "shadow_color": "white@0.75",
        "shadow_x": 3,
        "shadow_y": 3,
    },
    "watermark": {
        "size_div": 58,
        "color": "black",
        "border_color": "white",
        "y_frac_vertical": 0.925,
        "y_frac_wide": 0.94,
        "case": "none",
        "box": True,
        "box_color": "white",
        "box_pad": 8,
        "border_w": 0,
        "shadow": False,
        "shadow_color": "white@0.6",
        "shadow_x": 2,
        "shadow_y": 2,
    },
}


# Style group names that are ALSO content field names elsewhere. "watermark"
# is both the handle you burn in and the group describing how to draw it, and
# putting the string where the group belongs replaced a dict with a str -- which
# surfaced far away as "string indices must be integers" inside build_filter.
GROUPS = tuple(k for k, v in DEFAULT_STYLE.items() if isinstance(v, dict))


def merge_style(user):
    """User style over DEFAULT_STYLE, one level deep.

    Type-checked, because a group silently replaced by a scalar does not fail
    here -- it fails much later inside the filter builder with an error that
    says nothing about the config that caused it."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_STYLE.items()}
    for key, value in (user or {}).items():
        if key in GROUPS:
            if not isinstance(value, dict):
                raise ValueError(
                    "style %r must be an object of settings, got %r. "
                    "If you meant the watermark TEXT, that is a top-level key "
                    "in studio.json, not a style key." % (key, value))
            out[key].update(value)
        else:
            out[key] = value
    return out


# ------------------------------------------------------------------ text --
def esc(text):
    """Escape for ffmpeg drawtext, which treats ' : \\ % specially.

    Apostrophes are replaced rather than escaped: quoting them through a
    filter_complex string survives neither the shell nor ffmpeg reliably, and a
    typographic apostrophe renders identically."""
    out = str(text).replace("\\", "\\\\").replace(":", "\\:").replace("%", "\\%")
    return out.replace("'", "’")


# Characters ffmpeg treats as structure rather than text. A filtergraph uses
# [] for stream labels, comma to separate filters and semicolon to separate
# chains, while : separates a filter option from its value -- so a PATH holding
# any of them derails the parse. Ubuntu ships its variable fonts as, literally,
# Ubuntu[wdth,wght].ttf, which contains three of them.
FILTER_META = (chr(92), ":", ",", "[", "]", ";", chr(39))


def esc_path(path):
    """Escape a path for a drawtext fontfile= option.

    Escaping rather than quoting because a quoted path still breaks on a
    literal quote in the name, and this has to survive whatever the font
    directory happens to contain."""
    out = str(path)
    for ch in FILTER_META:
        out = out.replace(ch, chr(92) + ch)
    return out


def text_width(text, font_path, size, ratio=CHAR_WIDTH_RATIO):
    try:
        from PIL import ImageFont
        return ImageFont.truetype(font_path, size).getlength(text)
    except Exception:
        return len(text) * size * ratio


def text_size(cfg, width, height, floor=14):
    """Base font size for a text role on a frame this shape.

    Sized off the SHORT EDGE, not the width. For a 9:16 frame the short edge is
    the width, which is what a line of text spans; for 16:9 it is the height,
    which is what the text is read against. Dividing the width in both cases
    made one setting render 1080/37 = 29px on the vertical and 1920/37 = 51px
    on the landscape -- the same number producing text 1.8x bigger in one
    output than the other, which is exactly what it looked like.

    size_div_vertical and size_div_wide override size_div per shape if the two
    really should differ."""
    basis = min(width, height)
    key = "size_div_wide" if width > height else "size_div_vertical"
    div = cfg.get(key) or cfg["size_div"]
    return max(floor, int(basis / div))


def fit_size(text, font_path, size, max_width, ratio=CHAR_WIDTH_RATIO, floor=14):
    """Largest size at or below `size` whose line fits max_width.

    drawtext neither wraps nor shrinks -- an overlong line just draws past both
    edges of the frame with no error. Easy to hit the moment the font changes,
    since a fixed-cell pixel face is nearly twice the width of a sans at the
    same point size."""
    while size > floor and text_width(text, font_path, size, ratio) > max_width:
        size -= 2
    return size


def apply_case(text, mode):
    """Sentence case by default: the pools are written lowercase because that
    is how the voice reads while writing them, but all-lowercase on screen
    looks like a mistake rather than a style."""
    if mode == "upper":
        return text.upper()
    if mode == "lower":
        return text.lower()
    if mode != "sentence":
        return text
    out, capitalise = [], True
    for ch in text:
        out.append(ch.upper() if capitalise and ch.isalpha() else ch)
        if ch.isalpha() or ch.isdigit():
            capitalise = False
        elif ch in ".!?":
            capitalise = True
    return "".join(out)


def wrap_text(text, font_path, size, max_width, ratio=CHAR_WIDTH_RATIO,
              max_lines=3):
    """Break a line into at most max_lines that each fit max_width."""
    lines, current = [], ""
    for word in text.split():
        trial = (current + " " + word).strip()
        if not current or text_width(trial, font_path, size, ratio) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
            if len(lines) >= max_lines:
                break
    if current and len(lines) < max_lines:
        lines.append(current)
    return lines


def layout_text(text, font_path, size, max_width, ratio=CHAR_WIDTH_RATIO,
                max_lines=3, floor=14):
    """(size, lines) for a caption -- wrapped first, shrunk only if it must be.

    Shrinking alone was the wrong lever. A fixed-cell face fits about 24
    characters across a 1080 frame, so a sentence worth reading could only be
    shown by making it too small to read. Wrapping buys three times the room at
    full size, which is what lets the captions actually say something."""
    words = text.split()
    while size > floor:
        lines = wrap_text(text, font_path, size, max_width, ratio, max_lines)
        # wrap_text stops at max_lines and DROPS whatever is left, so a line
        # that nearly fits comes back quietly missing its ending. Checking the
        # word count catches that; without it the punchline just vanishes.
        complete = sum(len(line.split()) for line in lines) == len(words)
        if lines and complete and all(
                text_width(line, font_path, size, ratio) <= max_width for line in lines):
            return size, lines
        size -= 2
    return size, wrap_text(text, font_path, size, max_width, ratio, max_lines)


def draw(label, out_label, text, font, size, y, color, border_color,
         border_w=None, shadow=False, x="(w-text_w)/2", enable=None,
         box=False, box_color="black@0.5", box_pad=12,
         shadow_color="black@0.75", shadow_x=3, shadow_y=3):
    """One drawtext stage.

    Outlined rather than boxed: a filled box takes a rectangle of the frame for
    as long as the line is up, while an outline covers only the glyphs and
    stays readable over anything."""
    parts = [
        "%sdrawtext=fontfile=%s" % (label, esc_path(font)),
        "text='%s'" % esc(text),
        "fontcolor=%s" % color,
        "fontsize=%d" % size,
        "borderw=%d" % (border_w if border_w is not None else max(2, size // 12)),
        "bordercolor=%s" % border_color,
        "x=%s" % x,
        "y=%d" % y,
    ]
    if box:
        parts += ["box=1", "boxcolor=%s" % box_color, "boxborderw=%d" % box_pad]
    if shadow:
        parts += ["shadowcolor=%s" % shadow_color,
                  "shadowx=%d" % shadow_x, "shadowy=%d" % shadow_y]
    if enable:
        parts.append("enable='%s'" % enable)
    return ":".join(parts) + out_label


# --------------------------------------------------------------- filters --
def cut_filter(segments, with_audio=True, transition="fade", trans_s=0.25):
    """trim/concat prefix stitching the chosen segments into one stream, so the
    whole render stays a single ffmpeg pass.

    Hard cuts between unrelated moments read as a glitch rather than an edit,
    so segments are separated by a transition. `fade` needs no xfade chaining
    and so survives any segment count; `dissolve` and `pixelize` chain xfade
    pairwise and cost trans_s of overlap at every join."""
    if not segments:
        return "", "[0:v]", "0:a?"

    n = len(segments)
    chains, vlabels, alabels = [], [], []
    for i, seg in enumerate(segments):
        start, duration = seg[0], seg[1]
        vchain = ("[0:v]trim=start=%.3f:duration=%.3f,setpts=PTS-STARTPTS"
                  % (start, duration))
        if transition in ("dissolve", "pixelize"):
            # xfade refuses a stream whose frame rate it cannot determine, and
            # trim+setpts leaves it undefined ("current rate of 1/0 is invalid").
            vchain += ",fps=%d" % OUT_FPS
        if transition == "fade":
            # In on all but the first, out on all but the last, so the reel
            # opens and closes on picture rather than on black.
            if i > 0:
                vchain += ",fade=t=in:st=0:d=%.3f" % trans_s
            if i < n - 1:
                vchain += ",fade=t=out:st=%.3f:d=%.3f" % (
                    max(0.0, duration - trans_s), trans_s)
        chains.append(vchain + "[cv%d]" % i)
        vlabels.append("[cv%d]" % i)
        if with_audio:
            achain = ("[0:a]atrim=start=%.3f:duration=%.3f,asetpts=PTS-STARTPTS"
                      % (start, duration))
            if transition == "fade":
                if i > 0:
                    achain += ",afade=t=in:st=0:d=%.3f" % trans_s
                if i < n - 1:
                    achain += ",afade=t=out:st=%.3f:d=%.3f" % (
                        max(0.0, duration - trans_s), trans_s)
            chains.append(achain + "[ca%d]" % i)
            alabels.append("[ca%d]" % i)

    if transition in ("dissolve", "pixelize") and n > 1:
        kind = "fade" if transition == "dissolve" else "pixelize"
        prev_v = vlabels[0]
        prev_a = alabels[0] if with_audio else None
        elapsed = segments[0][1]
        for i in range(1, n):
            out_v = "[xv%d]" % i
            chains.append("%s%sxfade=transition=%s:duration=%.3f:offset=%.3f%s"
                          % (prev_v, vlabels[i], kind, trans_s,
                             max(0.0, elapsed - trans_s), out_v))
            prev_v = out_v
            if with_audio:
                out_a = "[xa%d]" % i
                chains.append("%s%sacrossfade=d=%.3f%s"
                              % (prev_a, alabels[i], trans_s, out_a))
                prev_a = out_a
            elapsed += segments[i][1] - trans_s
        chains.append("%snull[vcut]" % prev_v)
        if with_audio:
            chains.append("%sanull[acut]" % prev_a)
    else:
        chains.append("".join(vlabels) + "concat=n=%d:v=1:a=0[vcut]" % n)
        if with_audio:
            chains.append("".join(alabels) + "concat=n=%d:v=0:a=1[acut]" % n)

    return ";".join(chains), "[vcut]", ("[acut]" if with_audio else None)


def remap_captions(captions, segments):
    """Move caption times onto the cut timeline.

    Times in the spec are SOURCE seconds. When the video is a highlight cut the
    output timeline differs, so a line would otherwise land over the wrong
    moment. Lines whose moment was cut out are dropped."""
    if not segments:
        return captions
    out = []
    for cap in captions:
        elapsed = 0.0
        for seg in segments:
            start, duration = seg[0], seg[1]
            if start <= cap["at"] < start + duration:
                moved = dict(cap)
                moved["at"] = elapsed + (cap["at"] - start)
                out.append(moved)
                break
            elapsed += duration
    return out


def build_filter(spec, width, height, src_label="[0:v]", overlays=True):
    """The full video chain: blurred fill, then title, watermark and captions.

    overlays=False stops after the fill, which is how the clean master is
    produced: same framing and same upscale, no text burnt in. Wanted whenever
    the footage has to be reusable -- a thumbnail, a re-edit, a different
    caption pass, or simply a copy without a handle on it."""
    style = merge_style(spec.get("style"))
    ratio = style["char_width_ratio"]
    vertical = height > width
    # The fill is blurred at 1/BLUR_DOWNSCALE size and scaled back up, with
    # the sigma scaled down to match. A full-size gblur was most of the render
    # cost: 2 minutes of a 1080p clean render filtered at 2.05x real time with
    # it and 3.93x without it, and stills of the two fills look the same.
    small_w = max(2, width // BLUR_DOWNSCALE)
    small_h = max(2, height // BLUR_DOWNSCALE)
    oversample = int(style.get("oversample", 8))
    if oversample > 1:
        fg_filter = (
            "[fg]scale=iw*%d:ih*%d:flags=neighbor,"
            "scale=%d:%d:force_original_aspect_ratio=decrease:flags=area[fgs]"
            % (oversample, oversample, width, height)
        )
    else:
        fg_filter = (
            "[fg]scale=%d:%d:force_original_aspect_ratio=decrease:flags=neighbor[fgs]"
            % (width, height)
        )
    parts = [
        "%ssplit=2[bg][fg]" % src_label,
        "[bg]scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,"
        "gblur=sigma=%s,scale=%d:%d:flags=bicubic[bgb]"
        % (small_w, small_h, small_w, small_h,
           float(style["blur"]) / BLUR_DOWNSCALE, width, height),
        fg_filter,
        "[bgb][fgs]overlay=(W-w)/2:(H-h)/2[v0]",
    ]

    stage = "[v0]"
    if not overlays:
        parts.append("[v0]null[vout]")
        return ";".join(parts)

    title = spec.get("title")
    if title:
        cfg = style["title"]
        text = apply_case(title, cfg.get("case", "none"))
        size = fit_size(text, style["title_font"],
                        text_size(cfg, width, height, floor=16),
                        int(width * 0.9), ratio)
        parts.append(draw(stage, "[v1]", text, style["title_font"], size,
                          int(height * cfg["y_frac"]), cfg["color"],
                          cfg["border_color"], border_w=cfg.get("border_w"),
                          enable=(None if vertical or cfg.get("wide_seconds") is None
                                  else "lt(t,%.2f)" % float(cfg["wide_seconds"])),
                          box=cfg.get("box", False),
                          box_color=cfg.get("box_color", "black@0.5"),
                          box_pad=cfg.get("box_pad", 12),
                          shadow=cfg.get("shadow", True),
                          shadow_color=cfg.get("shadow_color", "black@0.75"),
                          shadow_x=cfg.get("shadow_x", 3),
                          shadow_y=cfg.get("shadow_y", 3)))
        stage = "[v1]"

    mark = spec.get("watermark")
    if mark:
        cfg = style["watermark"]
        size = text_size(cfg, width, height, floor=12)
        # Centred in the bottom band on vertical; tucked into the blurred
        # pillarbox on wide, where centring would put it on the status bar.
        x = "(w-text_w)/2" if vertical else str(int(width * 0.02))
        y = cfg["y_frac_vertical"] if vertical else cfg["y_frac_wide"]
        parts.append(draw(stage, "[v2]", apply_case(mark, cfg.get("case", "none")),
                          style["font"], size, int(height * y), cfg["color"],
                          cfg["border_color"], border_w=cfg.get("border_w", 2), x=x,
                          box=cfg.get("box", False),
                          box_color=cfg.get("box_color", "black@0.35"),
                          box_pad=cfg.get("box_pad", 8),
                          shadow=cfg.get("shadow", True),
                          shadow_color=cfg.get("shadow_color", "black@0.75"),
                          shadow_x=cfg.get("shadow_x", 3),
                          shadow_y=cfg.get("shadow_y", 3)))
        stage = "[v2]"

    caps = remap_captions(spec.get("captions", []), spec.get("segments"))
    if not caps:
        parts.append("%snull[vout]" % stage)
        return ";".join(parts)

    cfg = style["caption"]
    # Placement depends on the shape of the canvas: scaled into 9:16 the frame
    # leaves deep bands and the caption drops below the picture entirely;
    # scaled into 16:9 the picture fills the height and the caption has to
    # overlay, so it goes just above the status bar rather than through it.
    y = int(height * (cfg["y_frac_vertical"] if vertical else cfg["y_frac_wide"]))
    for i, cap in enumerate(caps):
        nxt = "[vout]" if i == len(caps) - 1 else "[cap%d]" % i
        font = cap.get("font", style["font"])
        text = apply_case(cap["text"], cap.get("case", cfg.get("case", "none")))
        size = cap.get("size") or text_size(cfg, width, height, floor=16)
        size, wrapped = layout_text(text, font, size, int(width * 0.92), ratio,
                                    max_lines=cfg.get("max_lines", 3))
        # hold_bonus is extra seconds ON TOP of the reading-speed figure, for
        # a caption that is asking the viewer for something rather than
        # landing a joke.
        hold = cap.get("hold") or (
            min(cfg.get("max_hold", 7.0),
                max(cfg.get("min_hold", 3.0),
                    len(text) / float(cfg.get("cps", 10.0))))
            + float(cap.get("hold_bonus", 0.0)))
        line_h = int(size * 1.35)
        # The block grows UPWARD from its anchor, so a three-line caption does
        # not push down into the status bar the anchor was chosen to clear.
        top = cap.get("y", y) - (len(wrapped) - 1) * line_h
        for j, line in enumerate(wrapped):
            leg = nxt if j == len(wrapped) - 1 else "[cap%d_%d]" % (i, j)
            parts.append(draw(stage, leg, line, font, size,
                          top + j * line_h, cap.get("color", cfg["color"]),
                          cap.get("border_color", cfg["border_color"]),
                          shadow=cap.get("shadow", cfg.get("shadow", True)),
                          shadow_color=cap.get("shadow_color",
                                               cfg.get("shadow_color", "black@0.75")),
                          shadow_x=cap.get("shadow_x", cfg.get("shadow_x", 3)),
                          shadow_y=cap.get("shadow_y", cfg.get("shadow_y", 3)),
                          border_w=cap.get("border_w", cfg.get("border_w")),
                          box=cap.get("box", cfg.get("box", False)),
                          box_color=cap.get("box_color", cfg.get("box_color", "black@0.5")),
                          box_pad=cap.get("box_pad", cfg.get("box_pad", 14)),
                          enable="between(t,%.2f,%.2f)" % (cap["at"], cap["at"] + hold)))
            stage = leg
        stage = nxt
    return ";".join(parts)


# ---------------------------------------------------------------- render --
def has_audio_stream(path):
    """Assumes audio when it cannot tell: a cut built with no audio chain drops
    the soundtrack silently, whereas guessing wrong the other way fails loudly
    at encode time, which is the better error."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a",
                              "-show_entries", "stream=index", "-of", "csv=p=0", path],
                             capture_output=True, text=True, check=True)
        return bool(out.stdout.strip())
    except Exception:
        return True


_NVENC = None


def nvenc_status():
    """(usable, reason) for NVIDIA NVENC, decided once by a real test encode.

    Checking for the encoder NAME is not enough: Ubuntu's ffmpeg always lists
    h264_nvenc, and it still fails with `cuInit(0) failed` when the GPU is not
    visible -- which is exactly what happened in WSL while the laptop's
    discrete GPU was powered off."""
    global _NVENC
    if _NVENC is None:
        try:
            p = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                 "-i", "color=black:s=256x256:d=0.2", "-c:v", "h264_nvenc",
                 "-f", "null", "-"],
                capture_output=True, text=True, timeout=60)
            lines = [l for l in p.stderr.splitlines() if l.strip()]
            _NVENC = (p.returncode == 0,
                      "ok" if p.returncode == 0 else (lines[-1] if lines else "failed"))
        except Exception as exc:                                  # noqa: BLE001
            _NVENC = (False, "%s: %s" % (type(exc).__name__, exc))
    return _NVENC


def video_codec_args(style):
    """ffmpeg video-codec arguments for the configured encoder, and its name."""
    choice = str(style.get("encoder", "auto")).lower()
    if choice not in ("auto", "nvenc", "x264"):
        raise SystemExit("style encoder must be auto, nvenc or x264, got %r" % choice)
    if choice in ("auto", "nvenc"):
        ok, reason = nvenc_status()
        if ok:
            return (["-c:v", "h264_nvenc", "-preset", str(style["nvenc_preset"]),
                     "-rc", "vbr", "-cq", str(style["nvenc_cq"]), "-b:v", "0"],
                    "NVENC %s cq %s" % (style["nvenc_preset"], style["nvenc_cq"]))
        if choice == "nvenc":
            raise SystemExit(
                "encoder is pinned to nvenc but NVENC cannot encode here:\n  %s\n"
                "Run tools/check_nvenc.sh for the fix, or set encoder to auto." % reason)
    return (["-c:v", "libx264", "-preset", str(style["x264_preset"]),
             "-crf", str(style["crf"])],
            "x264 %s crf %s" % (style["x264_preset"], style["crf"]))


def render_spec(spec, out_dir=None, only=None, verbose=True):
    """Render every output the spec lists. Returns the paths written."""
    style = merge_style(spec.get("style"))
    # A relative source is relative to the SPEC's folder, not the working
    # directory, so a staged folder re-renders wherever it has been moved to.
    source = spec["source"]
    if not os.path.isabs(source):
        source = os.path.join(out_dir or ".", source)
    if not os.path.exists(source):
        raise SystemExit(
            "Source video missing: %s\n"
            "  overlays.json names it as %r. If this folder was moved, the\n"
            "  source should have moved with it."
            % (source, spec["source"]))
    with_audio = has_audio_stream(source)
    segments = spec.get("segments")
    codec, codec_name = video_codec_args(style)
    if verbose and str(style.get("encoder", "auto")).lower() == "auto" \
            and codec[1] != "h264_nvenc":
        print("Encoder: %s (NVENC not usable: %s)" % (codec_name, nvenc_status()[1]))

    jobs = []
    for out in spec["outputs"]:
        if only and out["file"] != only:
            continue
        width, height = int(out["width"]), int(out["height"])
        path = os.path.join(out_dir or ".", out["file"])
        cut, vlabel, alabel = cut_filter(segments, with_audio,
                                         style["transition"],
                                         style["transition_seconds"])
        graph = build_filter(spec, width, height, src_label=vlabel,
                             overlays=out.get("overlays", True))
        if cut:
            graph = cut + ";" + graph
        audio_map = ["-map", alabel] if alabel else []
        if verbose:
            print("Rendering %s (%dx%d)%s with %s ..."
                  % (out["file"], width, height,
                     "" if out.get("overlays", True) else "  [clean, no text]",
                     codec_name))
        cmd = ["ffmpeg", "-nostdin", "-y", "-i", source,
               "-filter_complex", graph, "-map", "[vout]", *audio_map,
               "-r", str(OUT_FPS), *codec, "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", path]
        jobs.append((cmd, path))

    started = time.time()
    if style.get("parallel_outputs", True) and len(jobs) > 1:
        # Output goes to a log per job: several ffmpeg progress lines on one
        # terminal are unreadable, and an unread pipe can fill and stall ffmpeg.
        running = []
        for cmd, path in jobs:
            log = tempfile.NamedTemporaryFile("w+", suffix=".ffmpeg.log", delete=False)
            running.append((subprocess.Popen(cmd, stdout=log, stderr=log), path, log))
        failed = []
        for proc, path, log in running:
            code = proc.wait()
            log.flush()
            log.seek(0)
            tail = [l for l in log.read().splitlines() if l.strip()][-8:]
            log.close()
            os.unlink(log.name)
            if code != 0:
                failed.append("%s (exit %d):\n    %s" % (os.path.basename(path), code,
                                                       "\n    ".join(tail)))
        if failed:
            print("Render failed for\n  " + "\n  ".join(failed))
            raise subprocess.CalledProcessError(1, "ffmpeg")
    else:
        for cmd, _path in jobs:
            subprocess.run(cmd, check=True)
    if verbose and jobs:
        print("Rendered %d output%s in %.0fs"
              % (len(jobs), "" if len(jobs) == 1 else "s", time.time() - started))
    return [path for _cmd, path in jobs]


def load_spec(path):
    with open(path) as handle:
        return json.load(handle)


def save_spec(spec, path):
    with open(path, "w") as handle:
        json.dump(spec, handle, indent=2)
    return path


def branding_intro_point(duration, requested=6.0, speech=(), fps=30.0):
    """Choose a frame boundary after the opening, outside all spoken phrases.

    No safe gap before the final second means no intro. Speech is measured in
    source-video seconds, so this never guesses a phrase's length from words.
    """
    import math
    if not all(math.isfinite(v) for v in (duration, requested, fps)) or fps <= 0 or requested < 0:
        raise ValueError('Branding duration, hook seconds and frame rate must be finite and valid')
    point = math.ceil(requested * fps) / fps
    intervals = sorted((float(s['start']), float(s['spoken_end'])) for s in speech)
    for start, end in intervals:
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError('Invalid measured speech interval for branding')
        # A small pad keeps a cut away from the first/last syllable and catches
        # adjacent phrases if a previous move landed inside the next one.
        if start - .1 <= point < end + .1:
            point = math.ceil((end + .1) * fps) / fps
    return point if point < duration - 1.0 else None


def brand_video(source, destination, config, speech=()):
    """Show opening gameplay, then a short bumper, the rest, and an outro.

    Keep every source frame in order. Inserting a bumper pauses both gameplay
    and its mixed audio at a safe speech boundary rather than cutting a word.
    """
    from fractions import Fraction
    root = os.path.dirname(os.path.abspath(__file__))
    assets = [os.path.join(root, config[key]) for key in ('logo', 'intro', 'outro')]
    for asset in assets:
        if not os.path.isfile(asset):
            raise FileNotFoundError('Missing branding asset: ' + asset)
    def probe(path):
        return json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
            '-show_streams', '-show_format', '-of', 'json', path], text=True))
    info = probe(source)
    video = next(s for s in info['streams'] if s['codec_type'] == 'video')
    width, height = video['width'], video['height']
    fps = str(Fraction(video['avg_frame_rate']))
    duration = float(video.get('duration') or info['format']['duration'])
    intro, outro = [float(probe(a)['format']['duration']) for a in assets[1:]]
    point = branding_intro_point(duration, float(config.get('hook_seconds', 6.0)), speech, float(Fraction(fps)))
    shown_intro = intro if point is not None else 0.0
    logo_size = int(min(width, height) * .8) // 2 * 2
    graph = [f'[1:v]scale={logo_size}:{logo_size}:force_original_aspect_ratio=decrease,'
             f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x101827,setsar=1,fps={fps}'
             + (',split=2[li][lo]' if point is not None else '[lo]'),
             f'[lo]trim=duration={outro},setpts=PTS-STARTPTS,fade=t=out:st={max(0,outro-.2)}:d=0.2[ov]',
             f'[0:v]fps={fps},setsar=1,format=yuv420p,trim=duration={duration},setpts=PTS-STARTPTS[gamev]',
             f'[3:a]aresample=48000,aformat=channel_layouts=stereo,atrim=duration={outro},asetpts=PTS-STARTPTS[oa]']
    if any(s['codec_type'] == 'audio' for s in info['streams']):
        graph.append(f'[0:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=duration={duration},asetpts=PTS-STARTPTS,afade=t=out:st={max(0,duration-.15)}:d=0.15[ga]')
    else:
        graph.append(f'anullsrc=r=48000:cl=stereo,atrim=duration={duration}[ga]')
    timeline = []
    if point is None:
        graph.append('[gamev][ga][ov][oa]concat=n=2:v=1:a=1[v][a]')
    else:
        graph += [f'[li]trim=duration={intro},setpts=PTS-STARTPTS,fade=t=in:st=0:d=0.15[iv]',
                  f'[2:a]aresample=48000,aformat=channel_layouts=stereo,atrim=duration={intro},asetpts=PTS-STARTPTS[ia]']
        if point > 0:
            graph += ['[gamev]split=2[headv][tailv]', '[ga]asplit=2[heada][taila]',
                      f'[headv]trim=end={point},setpts=PTS-STARTPTS[hv]',
                      f'[tailv]trim=start={point},setpts=PTS-STARTPTS[tv]',
                      f'[heada]atrim=end={point},asetpts=PTS-STARTPTS[ha]',
                      f'[taila]atrim=start={point},asetpts=PTS-STARTPTS[ta]',
                      '[hv][ha][iv][ia][tv][ta][ov][oa]concat=n=4:v=1:a=1[v][a]']
            timeline.append(dict(kind='gameplay', source_start=0, source_end=point, output_start=0, output_end=point))
        else:
            graph.append('[iv][ia][gamev][ga][ov][oa]concat=n=3:v=1:a=1[v][a]')
        timeline.append(dict(kind='intro', output_start=point, output_end=point + intro))
    start = point or 0.0
    timeline.append(dict(kind='gameplay', source_start=start, source_end=duration,
                         output_start=start + shown_intro, output_end=duration + shown_intro))
    timeline.append(dict(kind='outro', output_start=duration + shown_intro, output_end=duration + shown_intro + outro))
    temporary = os.path.splitext(destination)[0] + '.tmp.mp4'
    try:
        subprocess.run(['ffmpeg', '-nostdin', '-y', '-v', 'error', '-i', source,
            '-loop', '1', '-i', assets[0], '-i', assets[1], '-i', assets[2],
            '-filter_complex_threads', '1', '-filter_complex', ';'.join(graph),
            '-map', '[v]', '-map', '[a]', '-c:v', 'libx264', '-preset', 'veryfast',
            '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
            '-movflags', '+faststart', temporary], check=True)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return {'source': source, 'output': destination, 'intro_seconds': shown_intro,
            'intro_at_source_seconds': point, 'outro_seconds': outro,
            'gameplay_offset_seconds': shown_intro if not point else None,
            'timeline': timeline, 'assets': config}
