from collections import Counter
from math import pi
import numpy as np
import pytest
from core.architecture import takagari
from core.architecture.timber_monuments import builder


@pytest.mark.parametrize('angle',[0,pi/4,pi/2])
def test_balance(angle):
    parts = list(takagari.screen(angle))
    moving = [m for r,m in parts if r in {'roller','horn','stile','rail','cane','tail','trunnion'}]
    def balanced():
        return np.linalg.norm(sum(m.volume*m.center_mass[1:] for m in moving))<1e-8
    assert balanced()
    assert min(m.bounds[0,1] for m in moving)>-4.5
    moving[-1].apply_translation([0,0,.12])
    assert not balanced()


def test_capture():
    parts = list(takagari.screen(0))
    key = next(m for r,m in parts if r=='lockbar')
    posts = [m for r,m in parts if r=='cheekpost'][:2]
    box = next(m for r,m in parts if r=='journal')
    pin = next(m for r,m in parts if r=='trunnion')
    def retained():
        return key is not None and np.isclose(key.bounds[0,1],box.bounds[1,1]) and all(
            p.euler_number==0 and key.bounds[0,2]<p.bounds[0,2]<p.bounds[1,2]<key.bounds[1,2]
            and all(np.isclose(p.vertices[:,:2],v[:2]).all(1).any() for v in key.vertices) for p in posts)
    def seated():
        return pin.bounds[0,0]<box.bounds[0,0]<box.bounds[1,0]<pin.bounds[1,0] and np.max(
            np.abs(pin.vertices[:,1:]-box.bounds.mean(0)[1:]))<.3
    assert retained() and seated()
    pin.apply_translation([0,.03,0])
    assert not seated()
    key.apply_translation([0,0,.4])
    assert not retained()
    key = None
    assert not retained()


def test_fort():
    counts = Counter(r for r,m in builder('takagari')())
    assert counts['cane']==620 and counts['pad']==32 and counts['journal']==10
    assert counts.total()>20000
