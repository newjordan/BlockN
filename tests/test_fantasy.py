"""A complete assembly and edit probes on the actual contact faces."""

import pytest

from core.architecture import BuildDocument, BuildRequest, build, describe_product
from core.architecture.construction import construction_report
from core.architecture.fantasy import Citadel, PRODUCT, FORMS, rule_checks
from core.architecture.historic import roll_request
from core.architecture.members import oversized
from core.architecture.masonry import placement_is_masonry_cube, placement_is_oversized


@pytest.mark.parametrize('variant, moons', [('sunwheel', 0), ('twin-moons', 4)])
def test_celestial_orders_compile_and_replay(variant, moons):
    request = BuildRequest(product=PRODUCT, variant=variant, seed=12, detail='concept')
    result = build(request)
    doc = result.document
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx([36, 40, 24])
    assert all(b.mesh.is_watertight and b.mesh.is_winding_consistent and b.mesh.volume > 0
               for b in result.scene.blocks)
    assert BuildDocument.from_dict(doc.to_dict()).fingerprint() == doc.fingerprint()
    report = construction_report(doc, result.quality)
    assert 'celestial-court' in report['traditions']
    assert sum(report['castle_trades'].values()) == len(result.scene.blocks)
    assert 'metalworkers' in report['castle_trades']
    assert {'fantasy.chamber_floor', 'fantasy.rim_joints', 'fantasy.wheel_seating', 'fantasy.ray_fit'} <= {
        c['code'] for c in report['checks']}
    assert len({p.parameters['ring'] for p in doc.placements if p.role == 'orbit'}) == moons
    assert report['role_counts']['sky_rim'] == doc.metadata['fantasy_rules']['meridian']['rim_stones']
    doc.metadata.clear()
    for role, code in [('sky_rim', 'rim_joints'), ('orbit', 'rim_joints'), ('bearing', 'wheel_seating'),
                       ('saddle', 'wheel_seating'), ('ray', 'ray_fit'), ('chamber_board', 'chamber_floor')]:
        if role == 'orbit' and not moons:
            continue
        p = next(p for p in doc.placements if p.role == role and
                 (role != 'ray' or 'spoke' in p.parameters))
        saved = p.position
        p.position = (saved[0] + .02, saved[1], saved[2])
        assert code in {k for k, ok, *_ in rule_checks(doc, FORMS[PRODUCT]) if not ok}
        p.position = saved


def test_architect_rerolls_and_redivides_without_stretching():
    assert describe_product(PRODUCT)['architect_id'] == 'fantasy'
    assert roll_request(PRODUCT, 24) == roll_request(PRODUCT, 24)
    arches = []
    for w, h, d in [(30, 32, 20), (44, 52, 36)]:
        req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, levels=4,
                           parameters={'rays': 14, 'phase': 32, 'variation': 0}, detail='concept')
        doc = Citadel(req).compose()
        parts = doc.placements
        assert not oversized(parts)
        assert not any(placement_is_oversized(p) for p in parts if placement_is_masonry_cube(p))
        assert all(ok for _, ok, *_ in rule_checks(doc, FORMS[PRODUCT]))
        arches.append(sum(p.role == 'bridge_arch' and p.parameters.get('keystone', False)
                          and p.parameters.get('opening_id', '').startswith('bridge.') for p in parts))
        assert sum(p.parameters.get('construction') == 'radial stile' for p in parts) == 14
    assert arches == [5, 9]


def test_invalid_instrument_orders_fail_before_laying_stone():
    for opts in [dict(levels=5), dict(parameters={'rays': 11}), dict(parameters={'phase': -181}),
                 dict(width=44, height=32), dict(depth=12)]:
        with pytest.raises(ValueError):
            Citadel(BuildRequest(product=PRODUCT, **opts)).compose()
