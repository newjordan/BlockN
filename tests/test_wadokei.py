from math import pi, sin, cos
from collections import Counter
import numpy as np
import pytest
from core.architecture import wadokei
from core.architecture.timber_monuments import builder


@pytest.mark.parametrize('beat',[0,1,73,192])
def test_lock_and_drop(beat):
    parts = list(wadokei.train(beat))
    pins = [m for r,m in parts if r=='pin']
    dogs = [m for r,m in parts if r=='pallet']
    def stops():
        contacts = []
        for i,d in enumerate(dogs):
            t = (8+9*i)*pi/24
            tangent = np.array([-sin(t),cos(t),0])
            for p in pins:
                if (p.bounds[0,2]<d.bounds[1,2] and np.linalg.norm((p.centroid-d.centroid)[:2])<.3
                        and np.isclose(max(p.vertices@tangent),min(d.vertices@tangent))):
                    contacts.append(i)
        return contacts
    assert stops()==[beat%2]
    dogs[beat%2].apply_translation([0,0,-.5])
    assert not stops()
    for z in (0,2):
        rope, = [m for r,m in parts if r=='cord' and abs(m.centroid[2]-z)<.1]
        weights = [m for r,m in parts if r=='weight' and abs(m.centroid[2]-z)<.1]
        def suspended():
            top = max(m.bounds[1,1] for m in weights)
            return np.isclose(top,rope.bounds[0,1]) and np.isclose(top+.84*beat*pi/24,1)
        assert suspended()
        weights[0].apply_translation([0,.1,0])
        assert not suspended()


def test_bearing():
    parts = list(wadokei.train(0))
    posts = [m for r,m in parts if r=='cheekpost'][:2]
    box = next(m for r,m in parts if r=='journal')
    key = next(m for r,m in parts if r=='lockbar')
    def trapped():
        return key is not None and np.isclose(key.bounds[0,1],box.bounds[1,1]) and all(
            p.is_volume and p.euler_number==0 and key.bounds[0,0]<p.bounds[0,0]<p.bounds[1,0]<key.bounds[1,0]
            and all(np.isclose(p.vertices[:,1:],v[1:]).all(1).any() for v in key.vertices) for p in posts)
    assert trapped()
    key.apply_translation([.3,0,0])
    assert not trapped()
    key = None
    assert not trapped()


def test_court():
    counts = Counter(r for r,m in builder('wadokei')())
    assert counts['marker']==24 and counts['hour']==48 and counts['journal']==3
    assert counts['altar']==2 and counts.total()>10000
