"""Comparable +Z entrances. All drawings and costs come from reloaded GLBs."""
from hashlib import sha256

import numpy as np
import trimesh

from core.architecture.arrival import arrival_profile
from core.architecture.projection import perspective, png
from core.architecture.surfaces import absolute_vertex_colors


CUT = -.50


def cross_cut(world, profile, release):
    """Transverse solids and air below the walk, between the two route edges.

    Only for disjoint members with rectangular sections here. Intersect faces,
    not bounding boxes (the public flags have inclined tops). Prove every
    rectangle's perimeter before counting its area. No capacity inference.
    """
    x, datum, door = profile.origin
    left, right = profile.across[[0, -1]]
    z = door + CUT
    blocks = []
    for mesh in world:
        lo, hi = mesh.bounds
        if (lo[1] >= release or lo[0] >= x+right or hi[0] <= x+left or
                lo[2] > z or hi[2] < z):
            continue
        if z in (lo[2], hi[2]) or hi[1] >= release:
            raise ValueError('move cut off member ends or clear release plane')
        lines = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z])[:, :, :2]
        a, b = lines.min((0, 1)), lines.max((0, 1))
        used = 0
        for axis in (0, 1):
            for bound in (a[axis], b[axis]):
                sides = lines[(abs(lines[:, :, axis]-bound) < 1e-9).all(1), :, 1-axis]
                used += len(sides)
                cursor = a[1-axis]
                for start, end in sorted(map(sorted, sides)):
                    if abs(start-cursor) > 1e-9:
                        raise ValueError('broken section edge')
                    cursor = end
                if abs(cursor-b[1-axis]) > 1e-9:
                    raise ValueError('incomplete section')
        if used != len(lines):
            raise ValueError('nonrectangular section')
        blocks.append([max(a[0]-x, left), a[1]-datum, min(b[0]-x, right), b[1]-datum])

    if not blocks:
        raise ValueError('empty cross section')
    base = min(r[1] for r in blocks)
    edges = sorted(set(profile.across).union(v for r in blocks for v in r[::2]))
    air = 0.
    for a, b in zip(edges, edges[1:]):
        low = base
        for y, top in sorted((y, t) for l, y, r, t in blocks if l <= a and b <= r):
            if y < low-1e-7:
                raise ValueError('overlapping cut members')
            air += (b-a)*max(0., y-low)
            low = top
        expected = profile.eye(CUT, offset=(a+b)/2)[1] - 1.60 - datum
        if abs(expected-low) > 1e-7:
            raise ValueError('transverse and longitudinal sections disagree')
    return blocks, air


def views(path, world, triangles, eye):
    # Trial 21: identical lens, pitches, material decoding and lighting.
    colors = np.concatenate([
        absolute_vertex_colors(m)[m.faces, :3].mean(1) *
        np.clip(.90 + .42*(m.face_normals @ [.32, .78, -.55]), .59, 1.25)[:, None]
        for m in world])
    for angle in (12, 62):
        target = eye + [0., -np.tan(np.deg2rad(angle)), 1.]
        depth, owner = perspective(triangles, eye, target, 480, 300, hfov=94.)
        hit = owner >= 0
        rgb = np.full((300, 480, 3), [215, 236, 244], dtype=np.uint8)
        rgb[hit] = np.clip(colors[owner[hit]] * (.78 + .30*np.exp(-depth[hit, None]/10)), 0, 255)
        path.with_name(f'{path.stem}-{angle}.png').write_bytes(png(rgb))


def drawing(p, blocks):
    # Long section: 220 units/m forward, 3000 units/m vertically. A true-scale
    # transverse cut below it exposes the difference between surfacing and fill.
    row = p.height[p.across.searchsorted(0., side='right')-1]
    points = ' '.join(f'{250+220*z:.3f},{48-3000*y:.3f}' for j, levels in enumerate(row)
                      for z, y in zip(p.stations[j:j+2], levels))
    rects = ''.join(f'<rect x="{250+440*a:.3f}" y="{146-440*t:.3f}" '
                    f'width="{440*(b-a):.3f}" height="{440*(t-y):.3f}"/>' for a, y, b, t in blocks)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 254"
        font-family="sans-serif" font-size="13" fill="#263e3c">
    <title>Walking surface and transverse section at half a metre outside</title>
    <text x="30" y="20">01   /   Centreline · heights from inside lip</text>
    <path d="M30 48H470 M30 78H470 M250 33V87" stroke="#a8b5ae" stroke-dasharray="4 3"/>
    <text x="26" y="45" text-anchor="end">0</text><text x="26" y="83" text-anchor="end">−10</text>
    <polyline points="{points}" stroke="#006961" stroke-width="4" fill="none"/>
    <path d="M140 34V87" stroke="#ae481c" stroke-width="2"/>
    <text x="30" y="103">−1 m</text><text x="140" y="103" text-anchor="middle" fill="#ae481c">Cut</text>
    <text x="250" y="103" text-anchor="middle">Door</text><text x="470" y="103" text-anchor="end">+1 m</text>
    <text x="30" y="133">02   /   Cut at −0.50 m · equal scales</text>
    <g fill="#d8b886" stroke="#374b47" stroke-width="1">{rects}</g>
    <path d="M250 140v94" stroke="#ae481c" stroke-dasharray="3 4"/>
    <text x="30" y="248">−0.50 m</text><text x="250" y="248" text-anchor="middle">Centre</text>
    <text x="470" y="248" text-anchor="end">+0.50 m</text></svg>'''


def plate(path, case):
    world = trimesh.load_scene(path).dump()
    triangles = np.concatenate([m.triangles for m in world])
    p = arrival_profile(triangles, x=case['x'], z=float(np.float32(case['z'])), release=.9)
    blocks, air = cross_cut(world, p, .9)
    eye = p.eye(-1.)
    views(path, world, triangles, eye)
    path.with_suffix('.svg').write_text(drawing(p, blocks), encoding='utf-8')
    data = path.read_bytes()
    report = dict(sha256=sha256(data).hexdigest(), bytes=len(data), instances=len(world),
                  triangles=len(triangles), bounds_m=[triangles.min((0, 1)).tolist(), triangles.max((0, 1)).tolist()],
                  origin_xyz_m=p.origin.tolist(), eye_xyz_m=eye.tolist(), across_m=p.across.tolist(),
                  station_m=p.stations.tolist(), height_m=p.height.tolist(), cut_station_m=CUT,
                  cut_xyxy_m=blocks, air_m2=air)
    k = path.stem
    if k == 'bank':
        title = 'Mudhif · ' + case['name']
        seed = case['request']['seed']
        site = f"{case['fit']['bank_length']:.2f} m bank · {case['landing']['width']:.2f} m landing width"
    else:
        title = 'Machiya · Street ' + case['name']
        seed = case['plots'][case['entry']]['seed']
        site = f"{sum(b['width'] for b in case['plots']):.2f} m frontage · {case['site']['walk_depth']:.2f} m walk depth"
    entry = 1000 * (eye[1]-1.6-p.origin[1])
    jump = 1000 * max(abs(p.steps).max(initial=0.), abs(p.side_steps).max(initial=0.))
    column = f'''<article>
    <h2>{title}</h2><p>Enter seed {seed} · {site}</p>
    <figure><img src="{k}-12.png" alt="{title}, facing the entrance"><figcaption>Approach · 12° down</figcaption></figure>
    <figure><img src="{k}-62.png" alt="{title}, looking down at the joint"><figcaption>Inspection · 62° down</figcaption></figure>
    <img src="{k}.svg" alt="{title}, centre profile and cross section">
    <dl><dt>Start relative to lip</dt><dd>{round(entry)} mm</dd>
    <dt>Largest step · full strip</dt><dd>{jump:.2f} mm</dd>
    <dt>Air below walk · at cut</dt><dd>{air*1e6:,.0f} mm²</dd></dl>
    <a href="{k}.glb" download>Save {title} ↓</a>
    <p>{len(data):,} bytes · {len(world):,} instances · {len(triangles):,} triangles</p></article>'''
    return report, column
