from collections import Counter
import numpy as np
import pytest
from core.architecture.setonoh import seat
from core.architecture.timber_monuments import builder


def seated(parts,lift):
    head,sleeper,*keys = parts
    for m,h in [(head,2.19),(sleeper,1.8+lift)]:
        x,y,z = m.vertices.T
        corners = np.isclose(abs(x),.13)&np.isclose(abs(z),.1)&np.isclose(y,h)
        if corners.sum()!=4:
            return False
    for i,key in enumerate(keys):
        s = -1 if i<2 else 1
        x,y,z = key.vertices.T
        if not np.allclose(abs(z-.21*s),.11):
            return False
        if not np.allclose(abs(x-s*lift*(2.5 if i%2 else -2.5)),.48):
            return False
        bed = np.isclose(y,1.7+.2*s*x+.5*lift)
        if bed.sum()!=4 or not np.allclose(y[~bed],1.8+lift if i%2 else 1.6):
            return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('member',range(6))
def test_damage(axis,member):
    parts = [m for _,m in seat()]
    assert seated(parts,0)
    parts[member].apply_translation(.025*axis)
    assert not seated(parts,0)


def test_levelling():
    for lift in np.linspace(-.04,.04,81):
        parts = [m for _,m in seat(lift)]
        assert seated(parts,lift)
        assert sum(m.volume for m in parts)==pytest.approx(
            .72*.4*.64+.26*.2*.59+(2.88*.64-.26*.2)*.5+2*.96*.22*.2)
        for key in parts[2:]:
            assert key.bounds[0,0]<=-.36 and key.bounds[1,0]>=.36
    with pytest.raises(ValueError):
        list(seat(.041))


def test_theatre():
    counts = Counter(r for r,_ in builder('setonoh')())
    assert counts['jar']==32 and counts['sleeper']==40
    assert counts['sole']==counts['crown']==80
    assert counts['tier']==576 and counts['step']==192
    assert counts['mat']==5760 and counts['kawara']>11520
