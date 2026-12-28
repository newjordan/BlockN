from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.africanum import Africanum, BINDER, POST, PRODUCT, PROFILES, SIZE, rule_checks
from core.architecture.historic import roll_request


@pytest.mark.parametrize('width,height,depth,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(width, height, depth, profile):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=23, parameters={'chain-spacing': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth), abs=1e-5)


def test_chain_grammar_and_replay():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'chain-spacing': PROFILES[0]})
    doc = Africanum(req).compose()
    assert Africanum(req).compose().fingerprint() == doc.fingerprint()
    assert Africanum(replace(req, seed=31)).compose().fingerprint() != doc.fingerprint()
    assert describe_product(PRODUCT)['architect_id'] == 'africanum'
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)
    for changed, key in ((replace(req, width=10), 'chains'), (replace(req, height=4), 'lifts')):
        assert Africanum(changed).compose().metadata['africanum_rules'][key] > doc.metadata['africanum_rules'][key]
    assert len(Africanum(replace(req, parameters={'chain-spacing': PROFILES[1]})).layout()[0]) < len(Africanum(req).layout()[0])
    for role, width in (('orthostat', POST), ('binder', BINDER)):
        nodes = {(p.parameters['chain'], p.parameters['lift']): p for p in doc.placements if p.role == role}
        assert len(nodes) == doc.metadata['africanum_rules']['chains'] * doc.metadata['africanum_rules']['lifts']
        assert all(p.dimensions[0] == pytest.approx(width) for p in nodes.values())
        if role == 'orthostat':
            uprights = nodes
        else:
            for key, binder in nodes.items():
                upright = uprights[key]
                assert binder.position[0] == pytest.approx(upright.position[0])
                assert binder.position[1]-binder.dimensions[1]/2 == pytest.approx(upright.position[1]+upright.dimensions[1]/2)
    stone = next(p for p in doc.placements if p.role == 'binder')
    assert not next(rule_checks(replace(doc, placements=[p for p in doc.placements if p.id != stone.id]), None))[1]
    assert not next(rule_checks(replace(doc, placements=[*doc.placements, stone]), None))[1]


def test_bundle(tmp_path):
    import json
    import subprocess
    import sys

    import trimesh

    completed = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                                '--variant', 'sandstone-and-basalt', '--param', 'chain-spacing=open-chains',
                                '--bundle', str(tmp_path/'wall'), '--json-summary'],
                               capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(completed.stdout)
    assert not completed.stderr
    assert summary['quality'] == 'pass'
    assert set(summary['artifacts']) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert len(list(tmp_path.iterdir())) == 6 and all(p.stat().st_size for p in tmp_path.iterdir())
    assert trimesh.load_scene(summary['artifacts']['glb']).extents == pytest.approx((5.4, 2.6, .52), abs=1e-5)
