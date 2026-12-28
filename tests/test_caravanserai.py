from dataclasses import replace

from core.architecture import BuildRequest, build, rebuild
from core.architecture.caravanserai import PRODUCT


def test_han_repeats_cells_and_preserves_the_court():
    counts = []
    for width, height, depth, variant in [(18, 5.2, 18, 'limestone'),
                                          (62, 8, 62, 'brick-and-stone')]:
        request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                               variant=variant, detail='concept', seed=31)
        result = build(request)
        assert result.quality.status == 'pass', [c.to_dict() for c in result.quality.checks if c.status == 'fail']
        assert all(abs(a-b) < 1e-6 for a, b in zip(result.quality.metrics['bounds_size'], (width, height, depth)))
        rules = result.document.metadata['caravanserai_rules']
        counts.append(rules['cells']['front'])
        assert counts[-1] % 2 == 1
    assert counts[1] > counts[0]


def test_han_replay_and_missing_gate_segment():
    request = BuildRequest(product=PRODUCT, width=18, depth=20, seed=31, detail='concept')
    result = build(request)
    assert result.document.fingerprint() == build(request).document.fingerprint()
    parts = result.document.placements
    gate = next(p for p in parts if p.role == 'gate')
    edited = replace(result.document, placements=[p for p in parts if p.id != gate.id], metadata={})
    assert 'caravanserai.complete_court_arcades' in {c.code for c in rebuild(edited).quality.checks if c.status == 'fail'}
