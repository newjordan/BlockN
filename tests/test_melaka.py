from collections import Counter
import numpy as np
import pytest
from core.architecture.melaka import shoulder, screen
from core.architecture.timber_monuments import builder


def seated(parts):
    post,step,*cuts,pin = [m.bounds for _,m in parts]
    if not np.allclose(post[1],step[0]+[.76,0,.2]):
        return False
    for i in range(3):
        base,head,left,right = cuts[4*i:4*i+4]
        if not np.allclose(base[:,0],post[:,0]):
            return False
        if not np.allclose(base[0,1],(step if i==2 else post)[1,1]):
            return False
        if not np.allclose([left[1,0],right[0,0],base[1,1],head[0,1]],pin.T[:2].flatten()):
            return False
        if not np.allclose([left[:,2],right[:,2],head[:,2]],base[:,2]):
            return False
        if i and not np.isclose(base[0,2],cuts[4*i-4][1,2]):
            return False
    return np.allclose(pin[:,2],[cuts[0][0,2]-.2,cuts[-1][1,2]+.2])


@pytest.mark.parametrize('piece',[0,1,2,6,10,14])
@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('seat',[9.8,19.8])
def test_damage(piece,axis,seat):
    parts = list(shoulder(seat,1))
    assert seated(parts)
    parts[piece][1].apply_translation(axis*.05)
    assert not seated(parts)


def test_palace():
    counts = Counter(role for role,_ in builder('melaka')())
    assert counts['pasak']==counts['post']==94
    assert counts['atap']==14*6*(36*3+20*4)
    assert counts['vent']==(14+6+6)*48
    assert sum(m.volume for role,m in screen() if role=='vent') < 3.2*2*.16/3
