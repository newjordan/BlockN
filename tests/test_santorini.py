from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import pytest
import trimesh

from core.architecture import BuildRequest
from core.architecture.santorini import PRODUCT, PROFILES, SIZE, VARIANTS, VaultHouse, rule_checks


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_barrel_envelope(w, h, d, profile):
    house = VaultHouse(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=19,
                                    parameters={'vault-profile': profile}))
    doc = house.compose()
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    for i, span in enumerate((w, h, d)):
        lo = min(p.position[i]-p.dimensions[i]/2 for p in doc.placements)
        hi = max(p.position[i]+p.dimensions[i]/2 for p in doc.placements)
        assert hi-lo == pytest.approx(span, abs=1e-6)
    outer, inner = house.geometry()
    assert outer[0][1] == inner[0][1] >= 2.48-1e-9
    assert outer[len(outer)//2][1]-inner[len(inner)//2][1] == pytest.approx(.24)
    count = sum(p.role == 'vault' and p.parameters['course'] == 0 for p in doc.placements)
    assert sum(p.role == 'vault' and p.parameters['course'] == 1 for p in doc.placements) == count+1


def test_seed_and_damage():
    request = BuildRequest(product=PRODUCT, seed=19, parameters={'vault-profile': PROFILES[0]})
    house = VaultHouse(request)
    doc = house.compose()
    assert doc.fingerprint() == VaultHouse(request).compose().fingerprint()
    assert house.layout() != VaultHouse(replace(request, seed=20)).layout()
    wedge = next(p for p in doc.placements if p.role == 'vault')
    displaced = replace(wedge, position=(0.,1.1,-house.d/2))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != wedge.id] + [displaced])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'barrel_bond', 'clear_entry'}


@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
def test_cli_export(tmp_path, profile, variant):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '19',
                          '--variant', variant, '--param', f'vault-profile={profile}',
                          '--bundle', str(tmp_path/'house'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    report = json.loads(run.stdout)
    assert not run.stderr and report['quality'] == 'pass'
    artifacts = report['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size > 0 for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((4.8, 4.3, 8.), abs=1e-5)
