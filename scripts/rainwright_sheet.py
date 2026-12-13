"""Plot an SVG cutting sheet straight from a Rainwright construction report."""
from argparse import ArgumentParser
from html import escape
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.architecture.io import _atomic_write


def sheet(report, collector=None):
    catchments = {c['collector']: c for c in report['catchments']}
    if collector is None:
        collector = max(catchments, key=lambda k: catchments[k]['projected_m2'])
    if collector not in catchments:
        raise ValueError('choose a collector: ' + ', '.join(catchments))
    patterns = [p for p in report['kiln']['templates'] if p['collector'] == collector]
    target = catchments[collector]
    if not patterns or sum(len(p['placements']) for p in patterns) != target['tiles']:
        raise ValueError('incomplete kiln schedule')
    # All units on one common scale. Do not enlarge the tiny intake pieces.
    def extent(p):
        xs, ys = zip(*p['flat_mm'])
        return min(xs), max(xs), min(ys), max(ys)

    bounds = [extent(p) for p in patterns]
    scale = min(208 / max(b-a for a, b, _, _ in bounds), 135 / max(d-c for _, _, c, d in bounds))
    col, row, pitch, rise = 0, 0, 252, 201
    columns = 6
    detail = []
    for pattern, (x0, x1, y0, y1) in zip(patterns, bounds):
        x, y = 42 + col * pitch, 155 + row * rise
        flat = pattern['flat_mm']
        cut = [(x + 117 + (u - (x0+x1)/2) * scale, y + 80 - (v - (y0+y1)/2) * scale) for u, v in flat]
        face = ' '.join(f'{a:.2f},{b:.2f}' for a, b in cut)
        ink = '#%02x%02x%02x' % tuple(pattern['rgba'][:3])
        members = pattern['placements']
        description = escape(', '.join(p[2] for p in members))
        label = f"{escape(pattern['mould'])}  ×{len(members)}"
        angle = pattern['fold_degrees']
        detail.extend([f'<g><title>{description}</title>',
                       f'<rect x="{x}" y="{y}" width="236" height="188" fill="#fffdf7"/>',
                       f'<polygon points="{face}" fill="{ink}" stroke="#194742"/>',
                       f'<path d="M{cut[0][0]:.2f},{cut[0][1]:.2f} L{cut[2][0]:.2f},{cut[2][1]:.2f}" '
                       'stroke="#143839" stroke-dasharray="4 3"/>',
                       f'<circle cx="{cut[0][0]:.2f}" cy="{cut[0][1]:.2f}" r="3" fill="#143839"/>',
                       f'<text x="{x+11}" y="{y+175}">{label}</text>',
                       f'<text x="{x+222}" y="{y+175}" text-anchor="end">{angle:+.2f}°</text></g>'])
        col = (col + 1) % columns
        row += int(col == 0)
    height = 175 + rise * math.ceil(len(patterns)/columns)
    name = escape(report['product'].replace('-', ' ').title())
    caption = f"{target['tiles']} tiles   /   {len(patterns)} moulds   /   {target['projected_m2']:.2f} m² in plan"
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1580" height="{height}" viewBox="0 0 1580 {height}">',
             f'<title>{name} · {escape(collector)} · ceramic schedule</title>',
             '<style>text{font:16px monospace;fill:#143839}.title{font:38px serif}g:hover polygon{fill:#ffbb5c}</style>',
             '<rect width="100%" height="100%" fill="#ede9dc"/>',
             f'<text class="title" x="42" y="61">{name}   /   {escape(collector)}</text>',
             f'<text x="1538" y="56" text-anchor="end">{caption}</text>',
             '<path d="M42 84H1538" stroke="#375a57"/>',
             '<text x="42" y="122">KILN   /   unfolded top faces, inside corner marked · dashed diagonal = fold</text>',
             f'<path d="M1538 119h-{scale*1000:.2f}" stroke="#143839" stroke-width="4"/>',
             f'<text x="{1520-scale*1000:.2f}" y="123" text-anchor="end">1 m</text>', *detail, '</svg>']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--collector', help='default: largest collector by plan area')
    args = parser.parse_args()
    if args.out.suffix.lower() != '.svg':
        parser.error('choose an .svg file')
    try:
        drawing = sheet(json.loads(args.report.read_text(encoding='utf-8')), args.collector)
        print(_atomic_write(args.out, drawing.encode('utf-8')))
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        parser.error(f'cannot draw kiln sheet: {exc}')
