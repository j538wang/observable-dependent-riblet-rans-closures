"""Read descriptive points from the published Wang, Cui and Li PIV figures."""

import argparse
import csv
import hashlib
from math import log10
from pathlib import Path
from statistics import median

from PIL import Image
from pypdf import PdfReader
import pdfplumber


WANG_HASH = "4f66083223b51e376dab3d98eba5e59cce6a3498325d9e30c2d50112d513d81c"
CUI_HASH = "f6d01351c60a800ef4eb531d3e0aa5300fee30402fe8d9c31de6c5f23789b71d"
LI_HASH = "1f4a9ac9e35433b6776275d703d8f402bb4a4f8bfc60d276ca0378dff79a09a7"


def verified_input(path, expected_hash):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Input hash differs from the audited edition: {path}")
    return path


def read_curve(image, x, y_bounds, select, y_axis, scale=1.0):
    """Read the local stroke median and enclose the ink and axis-picking error."""
    column = round(x)
    pixels = image.load()
    ink = [
        row
        for c in range(column - 1, column + 2)
        for row in range(*y_bounds)
        if select(pixels[c, row])
    ]
    if not ink:
        raise ValueError(f"No curve ink at x={x:.2f} in {y_bounds}")
    top, bottom, span = y_axis
    unit = scale * span / (bottom - top)
    center = (bottom - median(ink)) * unit
    lower = (bottom - max(ink) - 1) * unit
    upper = (bottom - min(ink) + 1) * unit
    return center, lower, upper


def difference_row(figure, observable, coordinate, height, smooth, riblet):
    s, sl, sh = smooth
    r, rl, rh = riblet
    return [figure, observable, coordinate, height, s, r, r - s, rl - sh, rh - sl, 100 * (1 - r / s)]


def wang_rows(image):
    # The tick locations are x=47.5 at 2 and x=319.5 at 200 on a log axis.
    # The riblet panel uses its own u_tau. Apply the nominal rescaling on both axes.
    friction_ratio = 0.0095 / 0.0098
    y_axis = (9.5, 230.5, 25)
    for height, smooth_band, riblet_band in (
        (30, (109, 122), (96, 109)),
        (60, (92, 105), (80, 92)),
        (100, (79, 94), (65, 79)),
    ):
        smooth_x = 47.5 + 136 * log10(height / 2)
        riblet_x = 47.5 + 136 * log10(height * friction_ratio / 2)
        dark = lambda rgb: max(rgb) < 195
        smooth = read_curve(image, smooth_x, smooth_band, dark, y_axis)
        riblet = read_curve(image, riblet_x, riblet_band, dark, y_axis, friction_ratio)
        yield difference_row("Wang2018_Fig2", "U/u_tau_s", "nominal_smooth_y_plus", height, smooth, riblet)


def cui_rows(image):
    y_axis = (10, 447, 2.5)
    blue = lambda rgb: rgb[2] > max(rgb[0], rgb[1]) + 60
    red = lambda rgb: rgb[0] > max(rgb[1], rgb[2]) + 60
    for height in (20, 29, 50, 100):
        x = 109 + (758 - 109) * height / 500
        smooth = read_curve(image, x, (60, 310), blue, y_axis)
        riblet = read_curve(image, x, (60, 310), red, y_axis)
        yield difference_row("Cui2019_Fig3", "1000*(-u_prime_v_prime)/U_infinity^2", "published_y_plus", height, smooth, riblet)


def read_li_line(segments, height, scale):
    left, right, top, bottom = 101.2456, 266.361, 249.225, 382.332
    x = left + (right - left) * height / 200

    def value(column):
        for (x0, y0), (x1, y1) in segments:
            if min(x0, x1) <= column <= max(x0, x1) and x0 != x1:
                y = y0 + (y1 - y0) * (column - x0) / (x1 - x0)
                return 3 * scale * (bottom - y) / (bottom - top)
        raise ValueError(f"No bracket on the published shear line at {height:.2f}")

    delta = 3 * scale * 0.30 / (bottom - top)
    bracket = [value(x - 0.30), value(x), value(x + 0.30)]
    return bracket[1], min(bracket) - delta, max(bracket) + delta


def li_rows(pdf_path):
    # Figure 3(b) shear traces are the magenta and dark blue vector segments.
    with pdfplumber.open(pdf_path) as doc:
        panel = doc.pages[4].crop((101.24, 335, 266.37, 382.34))
        smooth_lines = [line["pts"] for line in panel.lines if line["stroking_color"] ==
                        (3.052e-05, 0.845703, 3.052e-05, 3.052e-05)]
        riblet_lines = [line["pts"] for line in panel.lines if line["stroking_color"] ==
                        (1.0, 0.982422, 0.135986, 0.167725)]
    friction_ratio = 0.0097 / 0.0101
    # Convert the source's virtual origin to the crest using its stated 0.18s shift.
    origin_offset = 0.18 * 1.4 / (19.3 / 185)
    for height in (20, 29, 50, 100):
        smooth = read_li_line(smooth_lines, height, 1.0)
        riblet = read_li_line(riblet_lines, (height + origin_offset) * friction_ratio, friction_ratio**2)
        yield difference_row("Li2018_Fig3b", "(-u_prime_v_prime)/u_tau_s^2",
                             "nominal_crest_aligned_smooth_y_plus", height, smooth, riblet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wang-fig2", required=True, type=Path)
    parser.add_argument("--cui-pdf", required=True, type=Path)
    parser.add_argument("--li-pdf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with Image.open(verified_input(args.wang_fig2, WANG_HASH)) as source:
        wang_image = source.convert("RGB")
    cui = PdfReader(verified_input(args.cui_pdf, CUI_HASH))
    cui_image = next(img.image.convert("RGB") for img in cui.pages[4].images if img.image.size == (785, 531))
    if wang_image.size != (334, 269):
        raise ValueError("Unexpected Wang panel dimensions")
    li_pdf = verified_input(args.li_pdf, LI_HASH)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["source_figure", "observable", "coordinate", "height", "smooth", "riblet",
                         "riblet_minus_smooth", "graphical_lower", "graphical_upper", "decrease_percent"])
        for row in [*wang_rows(wang_image), *cui_rows(cui_image), *li_rows(li_pdf)]:
            writer.writerow([f"{value:.6f}" if isinstance(value, float) else value for value in row])


if __name__ == "__main__":
    main()
