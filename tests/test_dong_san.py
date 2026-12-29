from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.dong_san import frame
from core.architecture.timber_monuments import builder


def check(parts,w):
    # Inspect each actual mortise mouth and each dog bore in world coordinates.
    def point(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,j in product(range(2),repeat=2):
        x,z = (2*i-1)*1.9,(2*j-1)*1.9
        post = parts[2*i+j]
        for axis,index in enumerate((4+7*j,18+7*(1-i))):
            beam = parts[index]
            y = 8+.6*axis
            def at(a,b,h):
                return [x+b,y+h,z+a] if axis else [x+a,y+h,z+b]
            for s,t,h in product((-1,1),(-1,1),(0,.44)):
                point(post,at(.42*s,.18*t,h))
                for side in (-1,1):
                    a = side*(.42+w)+s*w
                    point(beam,at(a,t*w,h))
                    dog = parts[index+1+2*(j if axis else i)+int(side>0)]
                    point(dog,at(a,t*w, -.12 if not h else .56))
            for k in (5,6):
                shoe = parts[index+k]
                assert shoe.bounds[0,1]==pytest.approx(y+.44)
                assert shoe.bounds[1,1]==pytest.approx(9.34)


@pytest.mark.parametrize('w',[.05,.08,.11])
def test_stock(w):
    parts = [m for _,m in frame((8,),w)]
    check(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[0].volume==pytest.approx(.84**2*9.34-2*.84*.36*.44)
    assert parts[4].volume==pytest.approx((11.2*.36-4*(2*w)**2)*.44)


@pytest.mark.parametrize('i,k',list(product([i for i in range(32) if i<4 or (i-4)%7<5],range(3))))
def test_damage(i,k):
    parts = [m for _,m in frame((8,))]
    parts[i].apply_translation(np.eye(3)[k]*.03)
    with pytest.raises(AssertionError):
        check(parts,.08)


def test_precinct():
    counts = Counter(role for role,_ in builder('dong_san')())
    assert counts['mast']==12 and counts['dog']==240
    assert counts['warp']==counts['weft']==30
    assert counts['shoe']==counts['ring']==120
    assert counts['kawara']==19200
