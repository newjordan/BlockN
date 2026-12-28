from collections import Counter
import numpy as np
import pytest
from core.architecture.kisogawa import hanger,comb
from core.architecture.timber_monuments import builder


def seated(parts):
    bar,base,fold,left,right = parts
    v = bar.vertices
    eye = v[(v[:,1]>=7.99)&(v[:,1]<=8.33)&(abs(v[:,0])<.2)]
    if len(eye)!=8 or not np.allclose(eye.mean(0),[0,8.16,0]):
        return False
    seam = base.vertices[base.vertices[:,1]>base.bounds[0,1]]
    if not np.allclose(seam,fold.vertices[fold.vertices[:,1]<fold.bounds[1,1]]):
        return False
    for s,m in ((-1,left),(1,right)):
        if not np.allclose(m.bounds.mean(0),[0,base.bounds[0,1]-.3,s*.65]):
            return False
    return np.allclose(base.bounds.mean(0)[[0,2]],eye.mean(0)[[0,2]])


@pytest.mark.parametrize('piece',range(5))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.06)
def test_damage(piece,delta):
    stock = list(comb(2))
    parts = [stock[i][1] for i in (0,1,2,3,7)]
    for m in parts[:3]:
        m.apply_translation([4,0,0])
    assert seated(parts)
    parts[piece].apply_translation(delta)
    assert not seated(parts)


def test_travel():
    for h in np.linspace(0,3.2,81):
        rack,a,b = [m for _,m in hanger(h,1.6)]
        assert b.bounds[1,2]<rack.bounds[0,2]<rack.bounds[1,2]<a.bounds[0,2]
        assert rack.volume==pytest.approx(.6*(.8*5.2-5*.34*.32))
        if not np.isclose(h/.8,round(h/.8)):
            with pytest.raises(ValueError):
                list(hanger(h,1.3))
    for index in range(5):
        stock = list(comb(index))
        assert all(m.is_volume for _,m in stock)
        assert stock[8][1].bounds[1,1] < stock[3][1].bounds[0,1]
        assert stock[1][1].volume+stock[2][1].volume==pytest.approx(.34*.32*2.2)


def test_castle():
    c = Counter(r for r,m in builder('kisogawa')())
    assert c['rack']==10 and c['pale']==105 and c['boom']==120
    assert c['shinbashira']==2 and c['kawara']>10000


def test_shoes():
    from core.architecture.kisogawa import pavilion
    stock = list(pavilion(4,True))
    shoes = [i for i,(role,m) in enumerate(stock) if role=='shoe']
    assert len(shoes)==34
    for i in shoes:
        shoe,rafter = stock[i][1],stock[i+1][1]
        assert shoe.is_volume and np.isclose(shoe.bounds[0,1],18.31)
        assert np.allclose(shoe.vertices[[2,3,6,7]],rafter.vertices[[0,1,4,5]])
