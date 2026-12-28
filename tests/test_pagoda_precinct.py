from dataclasses import replace

from core.architecture import build, export_mesh_artifact
from core.architecture.pagoda import build_document, rule_checks
from scripts.precinct_plates import REQUEST, inspect


def test_precinct_export(tmp_path):
    result = build(REQUEST)
    assert result.quality.status == 'pass'
    inspect(export_mesh_artifact(result.scene, tmp_path / 'precinct.glb'))


def test_broken_hall_and_gate():
    doc = build_document(REQUEST)
    parts = doc.placements

    def check(members):
        checks = rule_checks(replace(doc, placements=members), None)
        return next(ok for name,ok,*_ in checks if name == 'precinct')

    assert check(parts)
    for role in ('pad','engawa','nuki','king','ridge','step','path','pantile','veranda','hip','plate','eavesill'):
        piece = next(p for p in parts if p.id.startswith('hall.') and p.role == role)
        assert not check([p for p in parts if p != piece]), role
    screen = next(p for p in parts if p.role == 'shoji')
    assert not check(parts+[replace(screen, id='barrier', position=(-15.5,2,-3))])
    tie = next(p for p in parts if p.role == 'tie')
    assert not check([replace(p,position=(-15.5,1,-12)) if p == tie else p for p in parts])


def test_skirt_seats_reject_reversed_pitch_and_shifted_supports():
    from core.architecture.precinct import defects
    parts = build_document(REQUEST).placements
    hip = next(p for p in parts if p.role == 'hip')
    flipped = [(x,-y,z) for x,y,z in hip.parameters['vertices']]
    wrong = replace(hip, parameters=dict(hip.parameters, vertices=flipped))
    assert 'hip seat' in list(defects([wrong if p == hip else p for p in parts], -15.5))
    for role in ('veranda','plate','eavesill'):
        piece = next(p for p in parts if p.role == role)
        x,y,z = piece.position
        moved = replace(piece, position=(x+.3,y,z))
        assert list(defects([moved if p == piece else p for p in parts], -15.5))
