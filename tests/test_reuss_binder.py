from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.reuss_binder import hanger, SIDES, STATIONS, soffit
from core.architecture.timber_monuments import builder


def fit(parts,d):
    def hit(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,z in enumerate(SIDES):
        fork,pin = parts[i*2:i*2+2]
        for a,b in product((-1,1),repeat=2):
            for y in (-.3,0,.6,.9):
                p = a*(.12+d*(y-.3)),y,z+b*.12
                hit(fork,p)
                if y in (0,.6):
                    hit(parts[-1],p)
                assert abs(pin.vertices[pin.vertices[:,0]>0,0].mean()-.12)<1e-8
                for h in (-.42,1.02):
                    hit(pin,(a*(.12+d*(h-.3)),h,z+b*.12))


@pytest.mark.parametrize('d',[0,.04,.08])
def test_stock(d):
    parts = [m for _,m in hanger(0,d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    # Windows beneath the curved cap leave only two .34 cheeks above the foot.
    head = (soffit(0)+soffit(.5))/2+2.4
    expected = 2*(1.88*(1.2+.42)+.68*(head-.9)-1.88*.36)+14*.36
    assert sum(m.volume for m in parts)==pytest.approx(expected+2*.24**3)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in hanger(0)]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.04)


def test_crossing():
    counts = Counter()
    layers = {}
    for role,m in builder('reuss_binder')():
        counts[role] += 1
        x,y,z = m.vertices.T
        if role in ('fir','heart'):
            depth = y-soffit(x)
            assert np.ptp(depth)==pytest.approx(.2)
            layers.setdefault((round(z.mean(),2),round(depth.min(),2)),[]).append((x.min(),x.max()))
        if role=='fork':
            mask = y>2
            assert np.allclose(np.unique(np.round(y[mask]-soffit(x[mask]),4)),[2.4,2.82])
    assert len(layers)==24
    for (z,h),spans in layers.items():
        starts,ends = zip(*spans)
        assert starts[0]==-60 and ends[-1]==60 and starts[1:]==ends[:-1]
        if h:
            assert set(starts[1:]).isdisjoint(a for a,b in layers[z,round(h-.2,2)])
    assert counts['fork']==counts['tusk']==2*len(STATIONS)==58
    assert counts['board']==1200 and counts['kawara']==23180
