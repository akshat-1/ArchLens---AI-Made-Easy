"""Standard-14 font metrics (Adobe AFM widths, 1/1000 em) for layout and tight cropping.

SVG and PDF output share these metrics, so text boxes and bounding boxes agree across formats.
Characters are mapped through WinAnsi (cp1252), which is also the PDF encoding we emit.
"""

from __future__ import annotations

_ASCII = "".join(chr(c) for c in range(32, 127))


def _table(widths: str) -> dict[str, int]:
    vals = [int(v) for v in widths.split()]
    assert len(vals) == len(_ASCII), len(vals)
    return dict(zip(_ASCII, vals, strict=True))


# chars 32..126 in order
HELVETICA = _table(
    "278 278 355 556 556 889 667 191 333 333 389 584 278 333 278 278 "
    "556 556 556 556 556 556 556 556 556 556 278 278 584 584 584 556 1015 "
    "667 667 722 722 667 611 778 722 278 500 667 556 833 722 778 667 778 722 667 611 722 667 944 667 667 611 "
    "278 278 278 469 556 333 "
    "556 556 500 556 556 278 556 556 222 222 500 222 833 556 556 556 556 333 500 278 556 500 722 500 500 500 "
    "334 260 334 584"
)
HELVETICA_BOLD = _table(
    "278 333 474 556 556 889 722 238 333 333 389 584 278 333 278 278 "
    "556 556 556 556 556 556 556 556 556 556 333 333 584 584 584 611 975 "
    "722 722 722 722 667 611 778 722 278 556 722 611 833 722 778 667 778 722 667 611 722 667 944 667 667 611 "
    "333 278 333 584 556 333 "
    "556 611 556 611 556 333 611 611 278 278 556 278 889 611 611 611 611 389 556 333 611 556 778 556 556 500 "
    "389 280 389 584"
)
TIMES = _table(
    "250 333 408 500 500 833 778 180 333 333 500 564 250 333 250 278 "
    "500 500 500 500 500 500 500 500 500 500 278 278 564 564 564 444 921 "
    "722 667 667 722 611 556 722 722 333 389 722 611 889 722 722 556 722 667 556 611 722 722 944 722 722 611 "
    "333 278 333 469 500 333 "
    "444 500 444 500 444 333 500 500 278 278 500 278 778 500 500 500 500 333 389 278 500 500 722 500 500 444 "
    "480 200 480 541"
)
TIMES_BOLD = _table(
    "250 333 555 500 500 1000 833 278 333 333 500 570 250 333 250 278 "
    "500 500 500 500 500 500 500 500 500 500 333 333 570 570 570 500 930 "
    "722 667 722 722 667 611 778 778 389 500 778 667 944 722 778 611 778 722 556 667 722 722 1000 722 722 667 "
    "333 278 333 581 500 333 "
    "500 556 444 556 444 333 500 556 278 333 556 278 833 556 500 556 556 444 389 333 556 500 722 500 500 444 "
    "394 220 394 520"
)
_EXTRA = {"×": (584, 570, 564, 570), "·": (278, 278, 250, 250), "–": (556, 556, 500, 500), "—": (1000, 1000, 1000, 1000)}

FONTS = {
    ("sans", False): ("Helvetica", HELVETICA, 0),
    ("sans", True): ("Helvetica-Bold", HELVETICA_BOLD, 1),
    ("serif", False): ("Times-Roman", TIMES, 2),
    ("serif", True): ("Times-Bold", TIMES_BOLD, 3),
}
SVG_FAMILY = {
    "sans": "Helvetica, Arial, 'Liberation Sans', sans-serif",
    "serif": "'Times New Roman', Times, 'Liberation Serif', serif",
}


def text_width(text: str, size: float, family: str = "sans", bold: bool = False) -> float:
    _, table, idx = FONTS[(family, bold)]
    total = 0
    for ch in text:
        w = table.get(ch)
        if w is None:
            w = _EXTRA.get(ch, (556, 556, 500, 500))[idx]
        total += w
    return total * size / 1000.0


def pdf_font_name(family: str, bold: bool) -> str:
    return FONTS[(family, bold)][0]
