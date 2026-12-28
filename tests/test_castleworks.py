"""Exercise the castle trades on actual gatehouse stone, oak and glass."""
from copy import deepcopy
from collections import Counter

from core.architecture import BuildRequest, build
from core.architecture.castle import Castle
from core.architecture.castleworks import checks
from core.architecture.construction import construction_report


def gate(seed=0, variation=1):
    architect = Castle(BuildRequest(product='norman-shell-keep', seed=seed, parameters={'variation': variation}))
    architect.gate_tower(3., -5., 5.6, 4., 0., 10., 1.1)
    return architect.placements


def failures(parts):
    return {code for code, ok, *_ in checks(parts) if not ok}


def test_seeded_cut_stone_stays_clear_of_the_opening():
    assert gate(0, 0) == gate(13, 0)
    patterns = set()
    for seed in (0, 13):
        parts = gate(seed)
        assert not failures(parts)
        keys = Counter(p.parameters['order_index'] for p in parts if p.role == 'archivolt' and p.parameters['keystone'])
        assert keys == {0: 1, 1: 1}
        for p in parts:
            if p.role == 'portal_carving':
                patterns.add(p.parameters['construction'])
            if p.role.startswith('portal_') or p.role == 'archivolt':
                assert p.position[2] + p.dimensions[2] / 2 <= -5. + 1e-6
                if p.position[1] < 2.3:
                    assert abs(p.position[0] - 3.) - p.dimensions[0] / 2 >= 1.1 - 1e-6
    assert patterns == {'billet', 'chevron'}


def test_missing_key_and_shifted_infill_fail_without_metadata():
    parts = gate()
    key = next(p for p in parts if p.role == 'archivolt' and p.parameters['keystone'])
    assert 'stone_joints' in failures([p for p in parts if p is not key])
    for role in ('archivolt', 'casement', 'light'):
        edited = deepcopy(parts)
        moved = next(p for p in edited if p.role == role)
        x, y, z = moved.position
        moved.position = (x + .025, y, z)
        assert ('stone_joints' if role == 'archivolt' else 'window_fit') in failures(edited)


def test_castle_report_counts_members_not_people():
    result = build(BuildRequest(product='norman-shell-keep', seed=13, detail='concept'))
    assert result.quality.status == 'pass'
    report = construction_report(result.document, result.quality)
    assert sum(report['castle_trades'].values()) == len(result.scene.blocks)
    assert {'stonemasons', 'joiners', 'glaziers'} <= report['castle_trades'].keys()
    assert {'castle.stone_joints', 'castle.window_fit'} <= {check['code'] for check in report['checks']}


def test_gate_chamber_spans_the_vault_and_has_real_bearings():
    parts = gate()
    top = lambda p: p.position[1] + p.dimensions[1] / 2
    vault = max(top(p) for p in parts if p.role == 'gate_passage')
    lights = {p.parameters['opening_id'] for p in parts if p.role == 'chamber_wedge'}
    assert len(lights) in (2, 3)
    assert all(top(p) - p.dimensions[1] > vault for p in parts if p.role == 'chamber_joist')
    for role in ('chamber_board', 'chamber_joist', 'chamber_ledger'):
        row = [p for p in parts if p.role == role]
        assert 'chamber_floor' in failures([p for p in parts if p is not row[len(row) // 2]])


def test_short_interior_joist_and_raised_board_are_not_a_level_deck():
    for role, sign in (('chamber_joist', -1), ('chamber_board', 1)):
        parts = gate()
        row = [p for p in parts if p.role == role]
        p = row[len(row) // 2]
        x, y, z = p.position
        w, h, d = p.dimensions
        # Preserve the lower bearing. Only the top face moves.
        p.position = x, y + sign * .01, z
        p.dimensions = w, h + sign * .02, d
        assert 'chamber_floor' in failures(parts)


def test_grille_requires_seated_head_guides_and_clear_passage():
    parts = gate()
    assert not failures(parts)
    for role in ('gate_guide', 'gate_header', 'portcullis'):
        member = next(p for p in parts if p.role == role)
        assert 'raised_grille' in failures([p for p in parts if p is not member])
    pale = next(p for p in parts if p.role == 'portcullis')
    x, y, z = pale.position
    pale.position = x, y - .8, z
    assert 'raised_grille' in failures(parts)


def test_reloaded_ward_gate_rejects_a_dropped_grille(tmp_path):
    import numpy as np
    import trimesh
    from core.architecture.io import export_mesh_artifact

    result = build(BuildRequest(product='norman-castle', variant='drum-towers', seed=13,
                                detail='concept', parameters={'variation': 0}))
    assert result.quality.status == 'pass'
    scene = trimesh.load_scene(export_mesh_artifact(result.scene, tmp_path / 'ward.glb'), process=False)

    def blocks_gate(vertices):
        low = np.maximum(vertices.min(0), [-.75, .01, -30])
        high = np.minimum(vertices.max(0), [.75, 2.1, -19])
        return np.all(high - low > 1e-5)

    boxes, courses = [], []
    dropped = []
    for node in scene.graph.nodes_geometry:
        matrix, key = scene.graph[node]
        vertices = trimesh.transform_points(scene.geometry[key].vertices, matrix)
        assert not blocks_gate(vertices), node
        boxes.append([vertices.min(0), vertices.max(0)])
        if '.ward_step.' in node:
            courses.append(boxes[-1])
        if '.portcullis.' in node:
            dropped.append(blocks_gate(vertices - [0, .9, 0]))
    assert any(dropped)
    low, high = np.array(boxes).transpose(1, 0, 2)
    assert len(courses) == 210
    # Sweep both timber decks and all four returns through the breastwork.
    for sign in (-1, 1):
        for x0, x1, z0, z1 in ((15.764, 16.964, -4.698, 4.698),
                               (16.364, 19.314, 3.498, 4.698),
                               (16.364, 19.314, -4.698, -3.498)):
            left, right = sorted((sign * x0, sign * x1))
            overlap = np.minimum(high, [right, 9.94, z1]) - np.maximum(low, [left, 7.84, z0])
            assert not (overlap > 1e-4).all(1).any()
    # Sweep each exposed tread and its level turn on the reloaded solid bounds.
    for a, b in courses:
        axis = 0 if a[2] > 22 else 2
        end = b.copy()
        if b[1] < 7.84 - 1e-4:
            end[axis] = a[axis] + .30
        else:
            cross = 2 - axis
            a = a.copy()
            if a[cross] < 0:
                a[cross] -= 1.1
            else:
                end[cross] += 1.1
        floor = [a[0], b[1], a[2]]
        end[1] += 2.1
        assert not (np.minimum(high, end) - np.maximum(low, floor) > 1e-4).all(1).any()


def test_ward_flights_need_bearing_and_an_open_turn():
    for variant in ('square-towers', 'drum-towers'):
        c = Castle(BuildRequest(product='norman-castle', variant=variant, detail='concept',
                                parameters={'variation': 0}))
        c.compose()
        parts = c.placements
        steps = [p for p in parts if p.role == 'ward_step']
        assert len({p.parameters['flight'] for p in steps}) == 5
        assert 'ward_access' not in failures(parts)
        assert 'ward_access' in failures([p for p in parts if p is not steps[10]])
        deleted = steps[-1].parameters['flight']
        assert 'ward_access' in failures([p for p in parts if p.parameters.get('flight') != deleted])
        landing = steps[-1]
        plug = deepcopy(next(p for p in parts if p.role == 'parapet'))
        x, y, z = landing.position
        plug.position = x, y + .3, z + .85
        plug.dimensions = 1.3, .5, .4
        assert 'ward_access' in failures(parts + [plug])


def test_mural_gallery_requires_seats_boards_and_open_returns():
    for variant in ('square-towers', 'drum-towers'):
        c = Castle(BuildRequest(product='norman-castle', variant=variant, detail='concept',
                                parameters={'variation': 0}))
        c.compose()
        parts = c.placements
        beams = [p for p in parts if p.role == 'gallery_girder']
        assert len(beams) == 4
        assert 'mural_gallery' not in failures(parts)
        for role in ('gallery_girder', 'gallery_board', 'gallery_pier'):
            lost = next(p for p in parts if p.role == role)
            assert 'mural_gallery' in failures([p for p in parts if p is not lost])
        plug = deepcopy(next(p for p in parts if p.role == 'parapet'))
        plug.position = -18.1, 8.1, 4.1
        plug.dimensions = 3, .5, .8
        assert 'mural_gallery' in failures(parts + [plug])
