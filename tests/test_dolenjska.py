from collections import Counter
import numpy as np
import pytest
from core.architecture.dolenjska import rack
from core.architecture.timber_monuments import builder


def check(parts,slide):
    for post,z in zip(parts[:2],(-2.5,2.5)):
        assert np.allclose(post.bounds,[[-.25,0,z-.25],[.25,4.4,z+.25]])
    for i in range(8):
        h = .75+i*.5
        rail,left,right = parts[2+3*i:5+3*i]
        assert np.allclose(rail.bounds,[[-.09,h-.1,slide-3],[.09,h+.1,slide+3]])
        for post,pin,z in zip(parts,(left,right),(-2.5,2.5)):
            assert np.allclose(pin.bounds,[[-.36,h-.04,z-.04],[.36,h+.04,z+.04]])
            for m,n in ((post,16),(rail,8)):
                x,y,w = m.vertices.T
                assert np.sum(np.isclose(abs(y-h),.04)&np.isclose(abs(w-z),.04))==n


@pytest.mark.parametrize('index',[0,1,2,3,4])
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(index,delta):
    parts = [m for _,m in rack()]
    check(parts,0)
    parts[index].apply_translation(delta)
    with pytest.raises(AssertionError):
        check(parts,0)


@pytest.mark.parametrize('d',[-.14,0,.14])
def test_index(d):
    parts = [m for _,m in rack(d)]
    check(parts,d)
    assert all(m.is_volume for m in parts)
    assert [m.volume for m in parts[:4]]==pytest.approx([
        .25*4.4-8*(.18*.2*.5+.32*.08**2)]*2+[.18*(.2*6-6*.08**2),.72*.08**2])


def test_travel():
    for d in np.linspace(-.14,.14,29):
        a,b,*rails = [m for _,m in rack(d,False)]
        for m in rails:
            assert m.bounds[0,2]<a.bounds[0,2] and m.bounds[1,2]>b.bounds[1,2]
            assert m.bounds[1,2]==pytest.approx(m.bounds[0,2]+6)
    with pytest.raises(ValueError):
        list(rack(.07))


def test_court():
    c = Counter(r for r,_ in builder('dolenjska')())
    assert c['comb']==368 and c['rail']==1472 and c['pin']==2944
    assert c['kusabi']==368 and c['bridge']==22
    assert c['fir']+c['larch']==43200
