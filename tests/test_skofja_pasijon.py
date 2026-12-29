from collections import Counter
import numpy as np
import pytest
from core.architecture.skofja_pasijon import bent, members
from core.architecture.timber_monuments import builder


def fit(parts):
    beam = parts[0]
    for post,key in zip(parts[1::2],parts[2::2]):
        for p in post.vertices:
            if .17 < abs(p[0]) < .25 and 4.67 < p[1] < 5.53:
                assert np.linalg.norm(beam.vertices-p,axis=1).min()<1e-8
        for p in key.vertices:
            if 4.67 < p[1] < 5.53:
                assert np.linalg.norm(beam.vertices-p,axis=1).min()<1e-8
        assert np.isclose(abs(post.bounds[:,2]).max(),abs(key.vertices[:,2]).min())


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in bent()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_closure():
    parts = [m for _,m in bent()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        2*.9*5.8*.8+.72*5.2+2*(.42*.56*.6+.18*.22*(1.52-.56)))
    parts[-1] = list(bent(0))[-1][1]
    with pytest.raises(AssertionError):
        fit(parts)


def test_ring():
    assert builder('skofja_pasijon') is members
    parts = list(members())
    centers = [tuple(m.bounds.mean(0)[[0,2]]) for role,m in parts if role=="tie"]
    assert all((x,z) in centers for x,z in [(0,24),(0,-24),(24,0),(-24,0)])
    c = Counter(role for role,m in parts)
    assert c['post']==c['tusk']==88 and c['tie']==44
    assert c['ridge']==4 and c['kawara']==20736 and c['mast']==304
