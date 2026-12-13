"""Render a browsable, replayable seed atlas, without a GUI or graphics driver.

Example: python scripts/fantasy_atlas.py builds/my-atlas --seed 42 --count 8
Each entry is a real quality-checked build. The accumulating index can be
opened while the studio is running. No network access or web server needed.
In studio mode drop e.g. an empty rainbell-palace-481 file into the inbox
to render that seed next. Idle workers discover designs in catalog rotation.
"""
import argparse
from html import escape
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.architecture import build, list_products, roll_request, section_svg
from core.architecture.agent import SCHEMA
from core.architecture.projection import png, raster
from core.architecture.rainchecks import catchments
from core.architecture.rainkiln import mould_schedule
from scripts.rainwright_sheet import sheet

PRODUCTS = ('rainbell-crossing', 'rainbell-palace', 'orrery-citadel', 'norman-shell-keep',
            'rainbell-harbour', 'rainbell-keep', 'rainbell-aqueduct', 'rainbell-temple',
            'rainbell-cathedral', 'rainbell-castle', 'rainbell-village')


CATALOG = tuple(item['name'] for item in list_products())


def thumbnail(result, azimuth, elevation, width=480, height=368):
    """Orthographic plate of compiled members; use a second sample per axis."""
    w, h = 2 * width, 2 * height
    blocks = result.scene.blocks
    a, b = map(math.radians, (azimuth, elevation))
    x = [math.cos(a), 0., -math.sin(a)]
    view = [math.sin(a) * math.cos(b), math.sin(b), math.cos(a) * math.cos(b)]
    transform = np.array([x, np.cross(x, view), view])
    normals = np.concatenate([p.mesh.face_normals for p in blocks])
    keep = normals @ view > 1.e-6
    faces = np.concatenate([p.mesh.triangles for p in blocks])[keep] @ transform.T
    ids = np.repeat(np.arange(len(blocks)), [len(p.mesh.faces) for p in blocks])[keep]
    lo, hi = faces.min(axis=(0, 1)), faces.max(axis=(0, 1))
    scale = .9 * min(w / (hi[0] - lo[0]), h / (hi[1] - lo[1]))
    depth, index = raster((faces - (lo + hi) / 2) * scale + [w / 2, h / 2, 0], w, h)
    visible = index >= 0
    if not np.any(visible):
        raise ValueError('empty plate')
    colors = np.asarray([p.color[:3] for p in blocks], dtype=float)
    colors *= (1 + .025 * np.sin(np.arange(len(colors)) * 73.89))[:, None]
    sunlight = np.maximum(0., normals[keep] @ [-.5, .78, -.74])
    values = colors[ids] * (.55 + .5 * sunlight[:, None])
    rgb = values[index]
    # Screen-space creases and contact shadows. No artificial material edits.
    shade = np.ones_like(depth)
    depth[~visible] = -1.e5
    for span in (1, 3, 8, 17, 32):
        for axis in (0, 1):
            for step in (span, -span):
                diff = np.roll(depth, step, axis) - depth
                shade -= .045 * np.clip((diff - span * .65) / (span + 4), 0., 1.)
    rgb *= shade[:, :, None]
    y = np.nonzero(~visible)[0] / h
    rgb[~visible] = (1 - y[:, None]) * [174, 199, 204] + y[:, None] * [248, 230, 198]
    return png(rgb.reshape(height, 2, width, 2, 3).mean(axis=(1, 3)).clip(0, 255).astype('uint8'))


def publish(path, data):
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_bytes(data if isinstance(data, bytes) else data.encode())
    temp.replace(path)


def page(rows):
    cards = []
    for r in reversed(rows):
        stem = escape(r['stem'])
        caption = escape(r['product'].replace('-', ' ').title())
        line = escape(f"{r['variant']} · {r['members']:,} members")
        note = f'<p>{escape(r["note"])}</p>' if r.get('note') else ''
        drawings = ''.join(f'<a href="{stem}-{suffix}.svg">{label}</a>'
                           for suffix, label in r.get('drawings', {}).items())
        cards.append(f'<article data-form="{escape(r["product"])}"><a href="{stem}.png"><img loading="lazy" src="{stem}.png" alt="{caption}"></a>'
                     f'<h2>{caption}</h2><p>{line}</p>{note}<a download href="{stem}.json">Seed {r["seed"]} · recipe ↓</a>'
                     f'<nav>{drawings}</nav><details><summary>Rebuild</summary><code>python -m blockn agent build {stem}.json '
                     f'--output builds/{stem}</code></details></article>')
    options = ''.join(f'<option value="{escape(key)}">{escape(key.replace("-", " ").title())}</option>'
                      for key in sorted({r['product'] for r in rows}))
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>BlockN · Seed atlas</title><style>body{background:#122429;color:#fff7ea;margin:4vw;font:16px system-ui}
h1,h2{font:normal 2em Georgia,serif;margin:10px 0}h1{font-size:clamp(40px,6vw,90px)}main{display:grid;gap:2rem;
grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr))}article{max-width:600px;border-top:1px solid #ad925c;
padding-top:1rem}img{width:100%;aspect-ratio:480/368}a,summary{color:#ffd68b}p{color:#bed1d0;margin:7px 0}
select{font:inherit;color:inherit;background:#163339;border:1px solid #ad925c;border-radius:4px;padding:.5rem}
nav{display:flex;gap:1rem;margin:12px 0}label{margin-top:1rem;display:block}article[hidden]{display:none}summary{cursor:pointer}details{margin:10px 0;overflow-wrap:anywhere}header{margin-bottom:3rem}</style>
<header>BLOCKN &nbsp; / &nbsp; ARCHITECTURAL STUDIES<h1>Seed atlas</h1>''' + (
        f'{len(rows)} audited plates · newest first · download a recipe to rebuild the model'
        f'<label>Filter &nbsp;<select id="form"><option value="">All buildings</option>{options}</select></label>'
        '</header><main>' + ''.join(cards) + '</main>' + '''<script>
const form = document.getElementById('form');
function filter() {
    for (const plate of document.querySelectorAll('article')) {
        plate.hidden = !!form.value && plate.dataset.form !== form.value;
    }
}
form.addEventListener('change', filter);
filter();
</script></html>''')


def plate(out, name, seed, drawings=False):
    request = roll_request(name, seed, detail='concept')
    result = build(request)
    if result.quality.status != 'pass':
        raise ValueError(', '.join(c.code for c in result.quality.checks if c.status != 'pass'))
    if len(result.document.placements) > 30000:
        raise ValueError('plate exceeds the agent recipe member budget')
    stem = f'{name}-{seed}'
    recipe = {'schema_version': SCHEMA, 'buildings': [{'id': stem, 'request': request.to_dict()}]}
    angle = 180 + (-1 if (seed // 4) % 2 else 1) * (12 + (seed % 13))
    elevation = {'norman-shell-keep': 28, 'rainbell-keep': 27, 'rainbell-harbour': 33, 'rainbell-palace': 20,
                 'rainbell-village': 38, 'rainbell-castle': 25, 'rainbell-temple': 24}.get(name, 16)
    image = thumbnail(result, angle, elevation)
    notes, sheets = [], {}
    rules = result.document.metadata.get('rainwright_rules')
    if rules:
        roofs = catchments(result.document.placements)
        area = sum(v['projected_m2'] for v in roofs)
        notes.append(f"{len(rules['collectors'])} collectors · {area:.1f} m²")
        if 'spans' in rules:
            notes.append(f"{rules['spans']} spans")
        if 'flights' in rules:
            notes.append(f"{rules['flights']} flights · {rules['hand']} start")
        if 'bridge_stations' in rules:
            bridges = len(rules['bridge_stations'])
            notes.append(f"{len(rules['plots'])} plots · {bridges} crossing{'s' if bridges != 1 else ''}")
        elif 'plots' in rules:
            notes.append(f"{len(rules['plots'])} houses")
        if 'grade_mm_per_m' in rules:
            notes.append(f"{rules['grade_mm_per_m']:g} mm/m")
    else:
        w, h, d = result.quality.metrics['bounds_size']
        notes.append(f'{w:.1f} × {h:.1f} × {d:.1f} m')
        if request.bays:
            notes.append(f'{request.bays} bays')
    if drawings:
        axis, at = 'x', None
        if name == 'rainbell-harbour':
            axis, at = 'y', rules['deck'] + 1.12
        elif name == 'rainbell-village':
            axis, at = 'y', 2.1
        elif name == 'rainbell-aqueduct':
            axis, at = 'z', 1.13
        elif name == 'rainbell-crossing':
            axis, at = 'z', 1.17
        sheets['section'] = ('Floor plan' if axis == 'y' else 'Section', section_svg(result, axis, at))
        if rules:
            kiln = mould_schedule(result.document.placements)
            sheets['kiln'] = ('Moulds', sheet(dict(product=name, catchments=roofs, kiln=kiln)))
    for suffix, (_, svg) in sheets.items():
        publish(out / f'{stem}-{suffix}.svg', svg)
    publish(out / (stem + '.png'), image)
    publish(out / (stem + '.json'), json.dumps(recipe, indent=2) + '\n')
    return dict(stem=stem, product=name, seed=seed, variant=request.variant, quality=result.quality.status,
                drawings={k: label for k, (label, _) in sheets.items()},
                note=' · '.join(notes),
                members=len(result.document.placements), fingerprint=result.document.fingerprint())


def jobs(out, seed, products, count):
    """The live studio accepts priority requests by name, never as code."""
    inbox = out / 'inbox'
    if count is None:
        inbox.mkdir()
    issued = set()
    i = 0
    while count is None or i < count:
        urgent = None
        if count is None:
            for item in sorted(inbox.iterdir()):
                product, _, key = item.name.rpartition('-')
                if (product in CATALOG and key.isascii() and key.isdigit() and len(key) <= 12
                        and (product, int(key)) not in issued):
                    urgent = (product, int(key))
                    break
        if urgent is None:
            order = products[i % len(products)], seed + i
            i += 1
        else:
            order = urgent
        if order not in issued:
            issued.add(order)
            yield order


def studio(out, seed, products, count, until, drawings=False):
    """Publish each verified design atomically. Stop between plates on a STOP file."""
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Choose an empty output directory; atlas files are never overwritten.')
    rows, failures = [], []
    started = time.time()
    for i, (name, key) in enumerate(jobs(out, seed, products, count)):
        if time.time() >= until or (out / 'STOP').exists():
            break
        try:
            row = plate(out, name, key, drawings)
        except ValueError as error:
            failures.append(dict(product=name, seed=key, reason=str(error)))
            publish(out / 'failures.json', json.dumps(failures, indent=2))
            print(failures[-1], flush=True)
            if len(failures) >= 5:
                break
            continue
        rows.append(row)
        publish(out / 'index.html', page(rows))
        publish(out / 'atlas.json', json.dumps(rows, indent=2) + '\n')
        print(f"{i+1} {row['stem']} {row['variant']} {row['members']} members · pass", flush=True)
    print(f'{len(rows)} plates, {len(failures)} rejected, {time.time()-started:.1f}s', flush=True)
    return int(bool(failures) or not rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--products', nargs='+', default=PRODUCTS, choices=CATALOG, metavar='PRODUCT',
                        help='Any catalog products, in rotation. Defaults to fantasy and castle studies.')
    parser.add_argument('--seed', type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--count', type=int, default=8)
    mode.add_argument('--studio', action='store_true', help='run the local inbox and discovery renderer')
    parser.add_argument('--drawings', action='store_true', help='include sections and Rainwright cutting sheets')
    parser.add_argument('--minutes', type=float, default=120, help='stop starting plates after this many minutes')
    args = parser.parse_args()
    if not 0 < args.minutes <= 120 or not 0 < args.count <= 1200 or not 0 <= args.seed < 10**12:
        parser.error('use up to 120 minutes, 1–1200 plates and a nonnegative seed of up to 12 digits')
    return studio(args.output, args.seed, args.products, None if args.studio else args.count,
                  time.time() + 60 * args.minutes, args.drawings)


if __name__ == '__main__':
    raise SystemExit(main())
