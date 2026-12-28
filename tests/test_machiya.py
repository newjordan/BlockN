from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.machiya import Machiya, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=19, variant=VARIANTS[width == 8]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth), abs=1e-5)
    assert sum(p.role == 'post' and 'frame' in p.parameters for p in result.document.placements) == (
        12 if depth == 12 else 24)


def test_replay_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, seed=17))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert Machiya(doc.request).layout() != Machiya(replace(doc.request, seed=12)).layout()
    post = next(p for p in doc.placements if p.role == 'post' and 'frame' in p.parameters)
    x = Machiya(doc.request).w / 2
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != post.id] + [
        replace(post, id='obstruction', role='lintel', position=(x-.65, 1, 0))])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'paired_frames', 'open_light_court', 'clear_earthen_passage'}
    path = export_mesh_artifact(result.scene, tmp_path / 'machiya.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((5.8, 5.2, 17), abs=1e-5)


def test_footing_requires_the_entire_width_and_both_thresholds():
    doc = build_document(BuildRequest(product=PRODUCT, seed=17))

    def failed(placements):
        model = replace(doc, placements=placements)
        return {code for code, ok, *_ in rule_checks(model, None) if not ok}

    stone = next(p for p in doc.placements if p.role == 'stepping')
    other = [p for p in doc.placements if p != stone]
    assert not failed(other + [replace(stone, role='earth')])
    x, y, z = stone.position
    # A 15 mm side slip covers the centre line but duplicates one edge at
    # the expense of the other. A sunken pad still fills its plan footprint.
    for position in ((x+.015, y, z), (x, y-.005, z)):
        assert failed(other + [replace(stone, position=position)]) == {'continuous_footing'}
    for side in (-1, 1):
        threshold = max((p for p in doc.placements if p.role == 'earth'),
                        key=lambda p: side*p.position[2])
        assert failed([p for p in doc.placements if p != threshold]) == {'continuous_footing'}


def test_passage_frames_require_flush_heads_and_both_jambs():
    doc = build_document(BuildRequest(product=PRODUCT, seed=17))
    x = Machiya(doc.request).w/2
    heads = [p for p in doc.placements if p.role == 'lintel' and p.position[0] > x-1.35]
    assert len(heads) == 4

    def failed(piece, **changes):
        parts = [p for p in doc.placements if p != piece]
        if changes:
            parts.append(replace(piece, **changes))
        return {code for code, ok, *_ in rule_checks(replace(doc, placements=parts), None) if not ok}

    for head in heads:
        cx, cy, z = head.position
        left, right = sorted((p for p in doc.placements if p.role == 'post' and p.position[0] > 0
                              and abs(p.position[2]-z) < 1e-6), key=lambda p: p.position[0])
        assert not failed(head, role='post')  # geometry, not a lintel census
        assert failed(head) == failed(left) == {'passage_frames'}
        assert failed(head, position=(cx, cy, z+.012)) == {'passage_frames'}
        assert failed(head, dimensions=(1.14, .14, .16)) == {'passage_frames'}
        assert failed(head, block_type='MESH') == {'passage_frames'}
        assert failed(left, position=(left.position[0], 1.2, z), dimensions=(.15, 2.25, .16)) == {'passage_frames'}
        rx, ry, _ = right.position
        assert failed(right, position=(rx+.005, ry, z)) == {'passage_frames'}


def test_jamb_seat_damage_is_geometric():
    doc = build_document(BuildRequest(product=PRODUCT, seed=17))
    pad = next(p for p in doc.placements if p.role == 'sill' and p.dimensions[1] < .1)
    others = [p for p in doc.placements if p != pad]
    x, y, z = pad.position

    def defects(*pieces):
        model = replace(doc, placements=others + list(pieces))
        return {code for code, ok, *_ in rule_checks(model, None) if not ok}

    assert not defects(replace(pad, role='earth'))
    assert defects(replace(pad, position=(x-.005, y, z))) == {'jamb_seats'}
    assert defects(replace(pad, position=(x, y-.005, z))) == {'jamb_seats'}
    assert defects(replace(pad, block_type='MESH')) == {'jamb_seats'}
    assert defects(pad, replace(pad, id='copy')) == {'jamb_seats'}
    # An otherwise flush return board slips just 3 mm into the post.
    corner, = [p for p in others if p.role == 'boards' and abs(p.position[0]-x) < 1e-6
               and abs(p.position[2]-p.dimensions[2]/2-z-.08) < 1e-6]
    others.remove(corner)
    cx, cy, cz = corner.position
    assert defects(pad, replace(corner, position=(cx, cy, cz-.003))) == {'jamb_seats'}


def test_slab_cuts_preserve_grid_and_remove_only_the_union():
    builder = Machiya(BuildRequest(product=PRODUCT, seed=17))
    # One whole tile and an interior hole with overlapping cuts. The other
    # two modules must be untouched; no strips at shared boundaries.
    cuts = [(0., 1., 0., 1.), (1.2, 1.7, .2, .8), (1.5, 1.8, .2, .8)]
    builder.slab('boards', 0., 2., 0., 2., 0., .1, module=1., cutouts=iter(cuts))
    pieces = builder.placements
    assert [p.position for p in pieces if p.dimensions == (1., .1, 1.)] == [(.5, .05, 1.5), (1.5, .05, 1.5)]
    assert sum(p.dimensions[0]*p.dimensions[2] for p in pieces) == pytest.approx(3-.6**2)
    occupied = []
    for p in pieces:
        x, _, z = p.position
        w, _, d = p.dimensions
        assert w > 0 and d > 0
        for a, b, c, e in cuts + occupied:
            assert min(b, x+w/2)-max(a, x-w/2) < 1e-6 or min(e, z+d/2)-max(c, z-d/2) < 1e-6
        occupied.append((x-w/2, x+w/2, z-d/2, z+d/2))


def test_deck_bearing_requires_full_width_separate_grounded_stones():
    doc = build_document(BuildRequest(product=PRODUCT, width=5.9, depth=16, seed=31))
    # A pad return has only one little sleeper of its own. Damage it without
    # touching the main transverse course or the adjacent jamb footing.
    bed = next(p for p in doc.placements if p.role == 'sleeper' and abs(p.dimensions[0]-.15) < 1e-6)
    x, y, z = bed.position
    board, = [p for p in doc.placements if p.role == 'boards' and abs(p.position[0]-x) < 1e-6
              and abs(p.position[2]-z) < p.dimensions[2]/2]

    def loose(*replacements):
        model = replace(doc, placements=[p for p in doc.placements if p != bed] + list(replacements))
        return {code: ids for code, ok, _, _, ids in rule_checks(model, None) if not ok}

    assert not loose(replace(bed, role='earth'))
    for altered in [(), (replace(bed, block_type='MESH'),),
                    (replace(bed, position=(x-.002, y, z)),),  # one unsupported edge
                    (replace(bed, position=(x, y-.002, z)),),  # misses the board
                    (replace(bed, position=(x, y+.002, z), dimensions=(.15, .116, .08)),),  # above grade
                    (replace(bed, position=(x, y, z+.01)),)]:
        assert loose(*altered) == {'deck_bearing': [board.id]}


def test_end_bearings_across_x_do_not_count_coincident_or_continuous_fill_twice():
    from core.architecture.grammar import Bounds, end_bearings
    panel = Bounds((1., .1, 2.), (2., .2, 2.3))
    left = Bounds((1., 0., 2.), (1.1, .1, 2.3))
    right = Bounds((1.9, 0., 2.), (2., .1, 2.3))

    def contacts(*boxes):
        return end_bearings(panel, boxes, zone=.1, seat=.1, axis=0)

    assert contacts(left, right) == (True, True)
    assert contacts(right, right) == (False, True)
    assert contacts(Bounds(left.low, right.high)) == (False, False)


def test_through_bent_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, seed=17))
    doc = result.document
    assert result.quality.status == 'pass'
    parts = [p for p in doc.placements if p.role in ('post', 'strut', 'nuki') and p.block_type == 'MESH']
    post = next(p for p in parts if p.role == 'post')
    tie = next(p for p in parts if p.role == 'nuki')
    strut = next(p for p in parts if p.role == 'strut')
    x, y, z = tie.position
    for old, new in [(post, replace(post, block_type='CUBE')), (strut, None),
                     (tie, replace(tie, position=(x, y+.05, z))), (tie, None)]:
        damaged = replace(doc, placements=[p for p in doc.placements if p != old] + ([new] if new else []))
        assert 'through_bents' in {code for code, ok, *_ in rule_checks(damaged, None) if not ok}

    path = export_mesh_artifact(result.scene, tmp_path/'shop.glb')
    scene = trimesh.load_scene(path, process=False)
    for part in parts:
        transform, key = scene.graph[part.id]
        raw = scene.geometry[key]
        mesh = trimesh.Trimesh(trimesh.transform_points(raw.vertices, transform), raw.faces)
        assert mesh.is_volume
        assert mesh.euler_number == (0 if part.role == 'post' else 2)
        if part.role == 'post':
            assert mesh.volume == pytest.approx(.2*(.16*mesh.extents[1]-.08*.22), rel=1e-5)
        if part.role == 'nuki':
            assert mesh.volume == pytest.approx(.22*(5.4*.16+.4*.08), rel=1e-5)
