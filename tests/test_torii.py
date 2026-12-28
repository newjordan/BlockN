from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.torii import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_size_limits(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[PROFILES.index(profile)],
                                parameters={'cap-sweep': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    for p in result.document.placements:
        if p.position[1]-p.dimensions[1]/2 < 2.0:
            assert abs(p.position[0])-p.dimensions[0]/2 > .50


def test_seed_sweep_and_damage():
    req = BuildRequest(product=PRODUCT, seed=23, parameters={'cap-sweep': PROFILES[0]})
    doc = build_document(req)
    assert doc.fingerprint() == build_document(req).fingerprint()
    assert doc.fingerprint() != build_document(replace(req, seed=24)).fingerprint()
    steep = build_document(replace(req, parameters={'cap-sweep': PROFILES[1]}))
    assert steep.metadata['torii_rules']['eave_rise'] > 2*doc.metadata['torii_rules']['eave_rise']
    assert roll_request(PRODUCT, 23) == roll_request(PRODUCT, 23)
    assert describe_product(PRODUCT)['architect_id'] == 'torii'
    tie = next(p for p in doc.placements if p.role == 'tie')
    rest = [p for p in doc.placements if p.id != tie.id]
    for placements in (rest, rest+[replace(tie, position=(0, 0, 0))], [*doc.placements, tie]):
        assert not next(rule_checks(replace(doc, placements=placements), None))[1]


def test_cli_bundle(tmp_path):
    prefix = tmp_path/'torii'
    result = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                             '--variant', VARIANTS[0], '--param', 'cap-sweep=deep-sweep',
                             '--bundle', str(prefix), '--json-summary'], capture_output=True,
                            text=True, check=True, timeout=30)
    summary = json.loads(result.stdout)
    assert not result.stderr and summary['quality'] == 'pass'
    assert set(summary['substances']) == {'cedar', 'granite'}
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in paths.values())
    scene = trimesh.load_scene(paths['glb'])
    assert scene.extents == pytest.approx((5.4, 4.5, .76), abs=1e-5)


def test_joinery_damage_and_reload(tmp_path):
    from core.architecture.io import export_mesh_artifact
    from scripts.torii_plates import inspect_gate

    result = build(BuildRequest(product=PRODUCT, seed=17))
    doc = result.document
    for role in ('seat', 'wedge', 'post'):
        part = next(p for p in doc.placements if p.role == role)
        rest = [p for p in doc.placements if p is not part]
        assert not next(rule_checks(replace(doc, placements=rest), None))[1]
        displaced = replace(part, position=(0, 1, 0))
        assert not next(rule_checks(replace(doc, placements=rest+[displaced]), None))[1]
    path = tmp_path/'gate.glb'
    export_mesh_artifact(result.scene, path)
    scene = trimesh.load_scene(path, process=False)
    assert inspect_gate(scene) == 2
    post = next(n for n in scene.graph.nodes_geometry if '.post.' in n)
    key = scene.graph[post][1]
    scene.geometry[key] = scene.geometry[key].convex_hull
    with pytest.raises(AssertionError, match='mortise'):
        inspect_gate(scene)
