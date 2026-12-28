from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.cloisonne import (
    BRICK, CAP, Cloisonne, PRODUCT, PROFILES, SIZE, SKIN, VARIANTS, rule_checks,
)
from core.architecture.historic import roll_request


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope(w, h, d, profile):
    variant = VARIANTS[PROFILES.index(profile)]
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=variant, parameters={'brick-bands': profile}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    assert all(p.dimensions[2] == pytest.approx(SKIN) for p in result.document.placements if p.role == 'ashlar')


def test_cell_frames_growth_and_damage():
    request = BuildRequest(product=PRODUCT, seed=23, parameters={'brick-bands': 'double-bed'})
    doc = Cloisonne(request).compose()
    assert doc.fingerprint() == Cloisonne(request).compose().fingerprint()
    assert doc.fingerprint() != Cloisonne(replace(request, seed=24)).compose().fingerprint()
    assert roll_request(PRODUCT, 23) == roll_request(PRODUCT, 23)
    assert describe_product(PRODUCT)['architect_id'] == 'cloisonne'
    rules = doc.metadata['cloisonne_rules']
    for arg, key in [('width', 'nominal_cells'), ('height', 'stone_lifts')]:
        assert Cloisonne(replace(request, **{arg: SIZE[arg][1]})).compose().metadata['cloisonne_rules'][key] > rules[key]
    units = {(p.role, p.parameters.get('row'), p.parameters.get('cell')): p for p in doc.placements
             if p.parameters.get('face') == 1 and p.role in ('ashlar', 'head_tile', 'bed_brick')}
    tile = units['head_tile', 0, 1]
    stone = units['ashlar', 0, 1]
    assert stone.position[0]-stone.dimensions[0]/2 > tile.position[0]+tile.dimensions[0]/2
    assert stone.position[1:] == pytest.approx(tile.position[1:])
    assert units['ashlar', 1, 0].dimensions[0] < units['ashlar', 0, 0].dimensions[0]
    assert units['bed_brick', 0, 0].dimensions[1] == pytest.approx(BRICK)
    assert max(p.position[1]+p.dimensions[1]/2 for p in units.values()) < 2.4-CAP
    rest = [p for p in doc.placements if p.id != tile.id]
    for placements in (rest, rest+[replace(tile, position=(0, 0, 0))], [*doc.placements, tile]):
        assert not next(rule_checks(replace(doc, placements=placements), None))[1]


def test_export(tmp_path):
    prefix = tmp_path/'cloisonne'
    proc = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                           '--variant', VARIANTS[0], '--param', 'brick-bands=double-bed',
                           '--bundle', str(prefix), '--json-summary'], capture_output=True,
                          text=True, check=True, timeout=30)
    summary = json.loads(proc.stdout)
    assert not proc.stderr and summary['quality'] == 'pass'
    assert set(summary['substances']) == {'limestone', 'fired-clay-brick', 'lime-mortar'}
    paths = summary['artifacts']
    assert set(paths) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in paths.values())
    assert trimesh.load_scene(paths['glb']).extents == pytest.approx((5.2, 2.4, .48), abs=1e-5)
