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
