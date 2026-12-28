from collections import Counter
import numpy as np
import pytest
from core.architecture.hida_yatai import slide, float_stage
from core.architecture.timber_monuments import builder


def locked(parts):
    for m,r in zip(parts,(.5,None,.6)):
        for y in (.32,.48):
            for s in (-1,1):
                for z in (-2.58,-2.42):
                    p = [s*(r or .2*(1.6-y)),y,z]
                    if not np.any(np.linalg.norm(m.vertices-p,axis=1)<1e-7):
                        return False
    return True


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(index,shift):
    parts = [m for _,m in slide()]
    assert locked(parts)
    parts[index].apply_translation(shift)
    assert not locked(parts)


def test_stroke():
    for d in np.linspace(0,2,41):
        bed,runner,key = [m for _,m in slide(d,1.1)]
        assert key.bounds[0,0]>=bed.bounds[1,0]
        assert runner.bounds[1,2]-bed.bounds[0,2]==pytest.approx(5-d)
        if (2*d).is_integer():
            assert locked([m for _,m in slide(d)])
        else:
            with pytest.raises(ValueError):
                list(slide(d,1.09))


def test_dovetail():
    bed,runner,key = [m for _,m in slide(0)]
    assert all(m.is_volume for m in (bed,runner,key))
    # Rectangular blank plus proud neck, less four empty bores.
    assert bed.volume+runner.volume+key.volume/1.2 == pytest.approx(
        5*(.7+.36*.22)-4*.16**2*.48)
    for m in (bed,runner):
        for y,w in [(.2,.28),(.7,.18)]:
            x = m.vertices[np.isclose(m.vertices[:,1],y),0]
            assert np.any(np.isclose(abs(x),w))


def test_stage():
    for d in np.arange(5)*.5:
        stock = list(float_stage(d,'red'))
        deck = [m for r,m in stock if r=='board' and m.bounds[0,1]>8]
        assert len(deck)==14
        for r,m in stock:
            if r=='runner':
                assert m.bounds[1,1]==pytest.approx(deck[0].bounds[0,1])
                assert m.bounds[0,2]==deck[0].bounds[0,2]


def test_precinct():
    counts = Counter(r for r,m in builder('hida_yatai')())
    assert counts['wheel']==60 and counts['post']==78
    assert counts['runner']==counts['bed']==counts['kusabi']==30
    assert counts['kawara']==33312
