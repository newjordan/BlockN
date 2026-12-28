"""Loose joinery for a native machiya export. Y up, metres; street at -Z."""
from io import BytesIO
from math import isfinite
from numbers import Real

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .grammar import Bounds, TOL, paved_below
from .io import _linearize_glb, _pack_glb, _parse_glb
from .street import _append_parts
from .surfaces import _material, _paint


def _joinery():
    """Local origin: street end, worker side, deck level. Passage to +X."""
    for i, (a, b) in enumerate(((0., .21), (.21, .44), (.44, .65))):
        yield f'top.{i}', (a, .71, 0.), (b, .75, 1.8)
    # Both caps carry all three planks. Stop the long aprons between
    # the trestles; the 180 mm overhang is to the outer face of the legs.
    for i, z in enumerate((.11, 1.62)):
        yield f'cap.{i}', (.045, .625, z), (.605, .71, z+.07)
        for j, x in enumerate((.06, .40)):
            yield f'leg.{i}.{j}', (x, 0., z), (x+.07, .625, z+.07)
            if i == 0:
                yield f'apron.{j}', (x+.02, .56, .18), (x+.05, .71, 1.62)


def _fit(scene, setback, court_gap):
    boards, posts, obstacles = [], [], []
    for mesh in scene.geometry.values():
        low, high = mesh.bounds
        if low[2] >= 0:
            continue
        box = Bounds(tuple(low), tuple(high))
        role = mesh.metadata.get('role')
        if role == 'boards':
            boards.append(box)
        if role == 'post':
            posts.append(box)
        obstacles.append(box)
    if not boards:
        raise ValueError('Missing front deck')
    edge = max(b.high[0] for b in boards)
    jambs = sorted((p for p in posts if abs(p.high[0]-edge) < TOL), key=lambda p: p.low[2])
    if len(jambs) != 2:
        raise ValueError('Expected two passage jambs flush with the front deck')
    start, end = jambs[0].high[2], jambs[1].low[2]
    z = (start+end)/2-.90 if court_gap is None else end-court_gap-1.80
    if z < start-TOL or z+1.80 > end+TOL:
        raise ValueError('Counter must fit between the jambs')
    y = max(b.high[1] for b in boards)
    origin = np.array([edge-setback-.65, y, z])
    envelope = Bounds(tuple(origin), tuple(origin+[.65, .75, 1.80]))
    if any(envelope.intersects(b) for b in obstacles):
        raise ValueError('Obstructed counter space')
    for name, a, b in _joinery():
        box = Bounds(tuple(origin+a), tuple(origin+b))
        if name.startswith('leg.') and not paved_below(box, boards):
            raise ValueError(f'Missing deck bearing at {name}')
        yield name, box


def _clip_corner(box, cut):
    """Take an equal bite out of the +X and +Z edges of the outer plank."""
    x, y, z = box.low
    u, v, w = box.high
    part = extrude_profile([(x, z), (u, z), (u, w-cut), (u-cut, w), (x, w)], v-y)
    # Turn the XY profile into a plan without reversing the winding.
    part.apply_transform([[1, 0, 0, 0], [0, 0, -1, (y+v)/2],
                          [0, 1, 0, 0], [0, 0, 0, 1]])
    return part


def work_counter(house: bytes, *, setback=.10, court_gap=None, court_chamfer=0.) -> bytes:
    """Add a 650 × 1800 × 750 mm counter on the shop deck before street assembly.

    Centre between inner jamb faces, or leave `court_gap` to the court end.
    Set the passage-side lip back from the deck edge, not from a foot centre.
    Optional experimental `court_chamfer`: trim 1–100 mm along each edge
    where the passage turns toward the court-end gap. Leave at least 10 mm
    before the cap. Keep fitting the full rectangular envelope; the cut is
    for circulation, not permission to overlap a neighbouring fixture.
    Assumes a native, axis-aligned machiya with rectangular deck members.
    Keep the building bill unchanged and the loose `counter.*` parts flat
    and separately editable. Design study, not a historical furnishing spec.
    """
    if (isinstance(court_chamfer, bool) or not isinstance(court_chamfer, Real)
            or not (court_chamfer == 0 or .001 <= court_chamfer <= .10)):
        raise ValueError('Expected zero or a 1–100 mm court chamfer')
    for value in (setback,) if court_gap is None else (setback, court_gap):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
            raise ValueError('Expected nonnegative finite setback and optional court gap')
    out, blob = _parse_glb(house)
    nodes = out['nodes']
    if (len(out['scenes']) != 1 or out['scenes'][0]['nodes'] != list(range(len(nodes)))
            or sorted(n.get('mesh', -1) for n in nodes) != list(range(len(out['meshes'])))
            or any(set(n)-{'mesh', 'name', 'extras'} or n['name'].startswith('counter.') for n in nodes)):
        raise ValueError('Expected a flat unfurnished house before street assembly')
    scene = trimesh.load_scene(BytesIO(house), file_type='glb')
    kit = trimesh.Scene()
    light = np.array([195, 136, 76])
    cedar = _material({}, 'counter-cedar', light, .65, 0.)
    for name, box in _fit(scene, setback, court_gap):
        if court_chamfer and name == 'top.2':
            part = _clip_corner(box, float(court_chamfer))
        else:
            part = trimesh.creation.box(bounds=[box.low, box.high])
        part.unmerge_vertices()
        tone = {'top.0': .93, 'top.1': 1., 'top.2': .87}.get(name, .54)
        rgb = np.tile(np.round(light*tone), (len(part.vertices), 1))
        _paint(part, cedar, rgb, light, 255)
        part.metadata = dict(primitive_id=name, role='work-counter', substance='cedar')
        kit.add_geometry(part, geom_name=name, node_name=name, metadata=part.metadata)
    roots = dict(name='counter', children=out['scenes'][0]['nodes'])
    _append_parts(out, blob, roots, *_parse_glb(_linearize_glb(kit.export(file_type='glb'))))
    out['buffers'][0]['byteLength'] = len(blob)
    return _pack_glb(out, blob)
