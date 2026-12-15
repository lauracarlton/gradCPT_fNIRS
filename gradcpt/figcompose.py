"""
Image-level layout helpers for compiling publication figures from already-saved component PNGs
(figures/*.py). Nothing is re-plotted: images are trimmed, cropped, scaled
and tiled with PIL, with panel letters, row labels and colour bars drawn on top.
"""
import numpy as np
from matplotlib import colormaps, font_manager
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None


# ── loading / cropping ────────────────────────────────────────────────────────
def load_rgb(path):
    """Open a PNG and flatten any transparency onto white."""
    im = Image.open(path)
    if im.mode in ('RGBA', 'LA', 'P'):
        im = im.convert('RGBA')
        im = Image.alpha_composite(Image.new('RGBA', im.size, (255, 255, 255, 255)), im)
    return im.convert('RGB')


def content_mask(im, thresh=245):
    return np.asarray(im).min(axis=2) < thresh


def trim(im, pad=10):
    """Crop surrounding white space, keeping `pad` px."""
    m = content_mask(im)
    rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
    if rows.size == 0:
        return im
    return im.crop((max(cols[0] - pad, 0), max(rows[0] - pad, 0),
                    min(cols[-1] + pad + 1, im.width), min(rows[-1] + pad + 1, im.height)))


def row_bands(im, min_gap=15):
    """[(start, end)] of the horizontal content bands separated by >= min_gap white rows."""
    filled = content_mask(im).any(1)
    bands, start, gap = [], None, 0
    for r, f in enumerate(filled):
        if f:
            if start is None:
                start = r
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                bands.append((start, r - gap + 1))
                start, gap = None, 0
    if start is not None:
        bands.append((start, len(filled) - gap))
    return bands


def col_bands(im, min_gap=15):
    """[(start, end)] of the vertical content bands separated by >= min_gap white columns."""
    return row_bands(im.transpose(Image.Transpose.TRANSPOSE), min_gap)


def split_right_band(im, min_gap=40, max_frac=0.6):
    """Split off the right-most content column band (e.g. a legend beside a plot). Returns (body, band);
    band None if implausible."""
    bands = col_bands(im, min_gap)
    if len(bands) < 2 or (bands[-1][1] - bands[-1][0]) > max_frac * im.width:
        return im, None
    s, e = bands[-1]
    return trim(im.crop((0, 0, bands[-2][1], im.height))), trim(im.crop((s, 0, e, im.height)))


def split_bottom_band(im, min_gap=15, max_frac=0.2):
    """Split off the last content band (e.g. a figure legend). Returns (body, band); band None if implausible."""
    bands = row_bands(im, min_gap)
    if len(bands) < 2 or (bands[-1][1] - bands[-1][0]) > max_frac * im.height:
        return im, None
    s, e = bands[-1]
    return trim(im.crop((0, 0, im.width, bands[-2][1]))), trim(im.crop((0, s, im.width, e)))


def crop_brain_views(im, n_rows=2, min_gap=40):
    """Keep only the brain renderings of a render_brain_views image (its first `n_rows` content bands),
    dropping the title and colour bar underneath."""
    bands = row_bands(im, min_gap)
    if len(bands) <= n_rows:
        return trim(im)
    return trim(im.crop((0, 0, im.width, bands[n_rows - 1][1])))


# ── scaling / stacking ────────────────────────────────────────────────────────
def resize_h(im, h):
    return im.resize((max(1, round(im.width * h / im.height)), max(1, round(h))), Image.LANCZOS)


def resize_w(im, w):
    return im.resize((max(1, round(w)), max(1, round(im.height * w / im.width))), Image.LANCZOS)


def fit(im, w, h):
    """Scale to fit inside w x h (aspect kept)."""
    s = min(w / im.width, h / im.height)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)


def hstack(ims, gap, valign='center'):
    H = max(i.height for i in ims)
    out = Image.new('RGB', (sum(i.width for i in ims) + gap * (len(ims) - 1), H), 'white')
    x = 0
    for i in ims:
        y = {'top': 0, 'center': (H - i.height) // 2, 'bottom': H - i.height}[valign]
        out.paste(i, (x, y))
        x += i.width + gap
    return out


def vstack(ims, gap, halign='center'):
    W = max(i.width for i in ims)
    out = Image.new('RGB', (W, sum(i.height for i in ims) + gap * (len(ims) - 1)), 'white')
    y = 0
    for i in ims:
        x = {'left': 0, 'center': (W - i.width) // 2}[halign]
        out.paste(i, (x, y))
        y += i.height + gap
    return out


def pad(im, left=0, top=0, right=0, bottom=0):
    out = Image.new('RGB', (im.width + left + right, im.height + top + bottom), 'white')
    out.paste(im, (left, top))
    return out


# ── text / annotations ────────────────────────────────────────────────────────
def font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',
                                                             weight='bold' if bold else 'normal'))
    return ImageFont.truetype(path, max(1, round(size)))


def add_letter(im, letter, fnt, margin):
    """White margin on the left / top with the panel letter in the corner."""
    out = pad(im, left=margin, top=margin)
    if letter:
        ImageDraw.Draw(out).text((0, 0), letter, fill='black', font=fnt)
    return out


def text_image(text, fnt, rotate=0):
    """Tightly cropped image of `text` (rotate=90 for a vertical row label)."""
    l, t, r, b = fnt.getbbox(text)
    im = Image.new('RGB', (r - l + 4, b - t + 4), 'white')
    ImageDraw.Draw(im).text((2 - l, 2 - t), text, fill='black', font=fnt)
    return im.rotate(rotate, expand=True, fillcolor='white') if rotate else im


def colorbar_image(cmap, width, height, fnt, labels=('- max', 'max'), pad_frac=0.25):
    """Horizontal colour bar (black outline) with end labels underneath, centred on the bar ends."""
    grad = colormaps[cmap](np.linspace(0, 1, max(2, round(width))))[:, :3]
    bar = Image.fromarray((np.tile(grad[None], (round(height), 1, 1)) * 255).astype(np.uint8))
    ImageDraw.Draw(bar).rectangle([0, 0, bar.width - 1, bar.height - 1], outline='black', width=max(1, round(height / 15)))
    labs = [text_image(t, fnt) for t in labels]
    side = max(l.width for l in labs) // 2 + 2
    lab_h = max(l.height for l in labs)
    out = Image.new('RGB', (bar.width + 2 * side, bar.height + round(pad_frac * height) + lab_h), 'white')
    out.paste(bar, (side, 0))
    y = bar.height + round(pad_frac * height)
    out.paste(labs[0], (side - labs[0].width // 2, y))
    out.paste(labs[1], (side + bar.width - labs[1].width // 2, y))
    return out


# ── composite panels ──────────────────────────────────────────────────────────
def hemi_pair(path_lh, path_rh, gap, legend=True):
    """LH | RH time-course panels with their (identical) bottom legends replaced by one shared legend
    (legend=False: no legend; legend='return': (panel without legend, legend image or None))."""
    lh_body, lh_leg = split_bottom_band(trim(load_rgb(path_lh)))
    rh_body, rh_leg = split_bottom_band(trim(load_rgb(path_rh)))
    if lh_leg is None or rh_leg is None:          # no legend found: keep both images whole
        lh_body, rh_body, lh_leg = trim(load_rgb(path_lh)), trim(load_rgb(path_rh)), None
    h = min(lh_body.height, rh_body.height)
    row = hstack([resize_h(lh_body, h), resize_h(rh_body, h)], gap)
    if legend == 'return':
        return row, lh_leg
    return vstack([row, lh_leg], gap // 2) if (legend and lh_leg is not None) else row


def compose_rows(layout, width, gap, letter_size, valign='bottom'):
    """layout: rows of (letter or '', PIL image, relative height). Panels of a row share a height (x rel), the
    row is fitted to `width`, letters are drawn after scaling so they are all the same size.
    valign: one alignment for every row, or a list with one per row ('top' / 'center' / 'bottom')."""
    valigns = [valign] * len(layout) if isinstance(valign, str) else list(valign)
    fnt = font(letter_size * width, bold=True)
    margin = round(letter_size * width * 1.25)
    inner = width - 2 * gap
    rows = []
    for row in layout:
        h = max(im.height for _, im, _ in row)
        tiles = [resize_h(im, h * rel) for _, im, rel in row]
        s = (inner - len(tiles) * margin - gap * (len(tiles) - 1)) / sum(t.width for t in tiles)
        tiles = [add_letter(t.resize((round(t.width * s), round(t.height * s)), Image.LANCZOS), L, fnt, margin)
                 for t, (L, _, _) in zip(tiles, row)]
        rows.append(hstack(tiles, gap, valign=valigns[len(rows)]))
    return pad(vstack(rows, gap), gap, gap, gap, gap)


def save(canvas, out_base, dpi=300, pdf=True):
    canvas.save(out_base + '.png', dpi=(dpi, dpi))
    if pdf:
        canvas.save(out_base + '.pdf', resolution=dpi)
    return canvas.size


def compose_columns(columns, width, gap, letter_size):
    """columns: list of columns, each a list of (letter or '', PIL image) stacked top to bottom. Panels in a column
    share its width, all columns end up the same height, and the whole is fitted to `width`. Letters are drawn
    after scaling, so they are all the same size."""
    fnt = font(letter_size * width, bold=True)
    m = round(letter_size * width * 1.25)                     # letter margin left of / above every panel
    inner = width - 2 * gap
    ratios = [sum(im.height / im.width for _, im in col) for col in columns]       # column height per unit width
    fixed = [len(col) * m + (len(col) - 1) * gap for col in columns]               # non-image height per column
    target = inner - len(columns) * m - (len(columns) - 1) * gap                   # total image width
    H = (target + sum(k / r for k, r in zip(fixed, ratios))) / sum(1 / r for r in ratios)
    widths = [(H - k) / r for k, r in zip(fixed, ratios)]
    canvas = Image.new('RGB', (width, round(H) + 2 * gap), 'white')
    draw = ImageDraw.Draw(canvas)
    x = gap
    for col, w in zip(columns, widths):
        y = gap
        for L, im in col:
            tile = resize_w(im, w)
            canvas.paste(tile, (round(x + m), round(y + m)))
            if L:
                draw.text((round(x), round(y)), L, fill='black', font=fnt)
            y += m + tile.height + gap
        x += m + w + gap
    return canvas
