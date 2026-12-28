from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nagahama import mast
from core.architecture.timber_monuments import builder


def registered(parts):
    for mesh,ends in zip(parts,[(-.34,-.2,.2,.34),(-.2,.2),(-.54,.54)]):
        for point in product(ends,(5.42,5.58),(-.08,.08)):
            if not np.any(np.all(np.isclose(mesh.vertices,point),axis=1)):
                return False
    return True


@pytest.mark.parametrize('lift,index',list(product(range(3),range(3))))
@pytest.mark.parametrize('direction',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(lift,index,direction):
    parts = [m for _,m in mast(lift)]
    assert registered(parts)
    parts[index].apply_translation(direction*.03)
    assert not registered(parts)


def test_stroke():
    for lift in np.linspace(0,2,41):
        (_,case),(_,stem) = mast(lift,False)
        assert case.is_volume and stem.is_volume
        assert stem.bounds[:,1]==pytest.approx([2+lift,6.5+lift])
        assert np.abs(stem.vertices[:,[0,2]]).max()==pytest.approx(.2)
        assert case.volume==pytest.approx(4*(.68**2-.4**2)-.28*.16**2)
        assert stem.volume==pytest.approx(.4**2*4.5-3*.4*.16**2)
        if lift not in (0,1,2):
            with pytest.raises(ValueError):
                list(mast(lift))


def test_workshops():
    counts = Counter()
    stops = Counter()
    for role,m in builder('nagahama')():
        counts[role]+=1
        if role=='slider':
            stops[m.bounds[1,1]]+=1
    assert stops=={6.5:8,7.5:8,8.5:8}
    assert counts['wheel']==counts['bar']==counts['sleeve']==24
    assert counts['post']==54 and counts['bracket']==162
    assert counts['kawara']==21888 and counts['ridge']==9
