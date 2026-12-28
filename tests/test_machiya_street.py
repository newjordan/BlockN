from dataclasses import replace

from core.architecture import BuildRequest, build, export_mesh_artifact
from core.architecture.machiya import PRODUCT, build_document, rule_checks, street_defects
from scripts.street_plates import inspect


REQUEST = BuildRequest(product=PRODUCT, seed=17, parameters={'row': True})


def test_three_shop_export(tmp_path):
    result = build(REQUEST)
    assert result.quality.status == 'pass'
    assert len({p.id for p in result.document.placements}) == len(result.document.placements)
    inspect(export_mesh_artifact(result.scene, tmp_path / 'row.glb'))


def test_street_damage():
    doc = build_document(REQUEST)
    parts = doc.placements
    assert not list(street_defects(parts, 5.8, 17))
    flag = next(p for p in parts if p.role == 'bridge')
    bank = next(p for p in parts if p.role == 'bank' and p.dimensions[1] == .02)
    for piece, error in ((flag, 'gap'), (bank, 'missing bank')):
        issues = list(street_defects([p for p in parts if p != piece], 5.8, 17))
        assert any(issue.startswith(error) for issue in issues)
    barrier = replace(flag, id='barrier', position=(0, 1, 9))
    assert 'blocked by barrier' in street_defects(parts+[barrier], 5.8, 17)
    tie = next(p for p in parts if p.id.startswith('plot2.') and p.role == 'nuki')
    damaged = replace(doc, placements=[p for p in parts if p != tie])
    assert {k for k, ok, *_ in rule_checks(damaged, None) if not ok} == {'plot2.through_bents'}
