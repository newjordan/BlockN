import numpy as np
import pytest
from core.architecture.kangen import LANDING, collar, gangway, barge
from core.architecture.timber_monuments import builder


def test_butterfly_fit():
    parts = list(collar(1))
    def fits():
        jaws = [m for r,m in parts if r=='jaw']
        keys = [m for r,m in parts if r=='butterfly']
        sockets = np.vstack([m.vertices[:,::2] for m in jaws])
        return len(keys)==len(jaws)==2 and all(
            np.allclose(k.bounds[:,1],[.17,.93]) and all(
                np.any(np.all(np.isclose(sockets,v),axis=1)) for v in k.vertices[:,::2])
            for k in keys)
    assert fits()
    key = parts.pop()
    assert not fits()
    parts.append(key)
    key[1].apply_translation([.06,0,0])
    assert not fits()


def test_sliding_clearance():
    assert builder('kangen').__module__.endswith('.kangen')
    with pytest.raises(ValueError):
        next(builder('kangen')(2))
    for h in (.15,1.85):
        pile,cap,jaw = [m for r,m in collar(h)][:3]
        def free():
            return (jaw.bounds[1,1]<cap.bounds[0,1] and
                    np.all(pile.bounds[0,::2]>-.37) and np.all(pile.bounds[1,::2]<.37))
        assert free()
        pile.apply_translation([.05,0,0])
        assert not free()


def test_tidal_landings():
    for h in (.15,1.85):
        parts = list(barge(h))
        assert sum(r=='chime' for r,m in parts)==26
        deck = next(m for r,m in parts if r=='sole')
        boards = [m for r,m in gangway(h) if r=='ramp']
        def joined():
            return len(boards)==52 and np.isclose(boards[-1].bounds[1,0],23+deck.bounds[0,0]) and all(
                np.allclose(m.bounds[:,0],[3+i/4,3.25+i/4]) and
                np.isclose((m.vertices[:,1]-(m.vertices[:,0]-3)*(deck.bounds[1,1]-LANDING)/13).max(),LANDING)
                for i,m in enumerate(boards))
        assert joined()
        boards[17].apply_translation([0,-.2,0])
        assert not joined()
