from collections import Counter
from itertools import product
from math import pi
import numpy as np
import pytest
from core.architecture.chichibu_sode import members, pintle, screen
from core.architecture.timber_monuments import builder


def fit(parts):
    bed,lintel,pin,key,eye = parts
    for s,t in product((-1,1),repeat=2):
        for m,y in ((bed,-.74),(lintel,.74)):
            for piece in (m,pin):
                assert np.linalg.norm(piece.vertices-[s*.24,y,t*.24],axis=1).min()<1e-8
        assert np.linalg.norm(pin.vertices-[s*.24,.92+s*.018,t*.1],axis=1).min()<1e-8
        assert np.linalg.norm(key.vertices-[s*.86,.92+s*.0645,t*.1],axis=1).min()<1e-8
    assert eye.bounds.mean(0)==pytest.approx([0,0,0],abs=1e-9)
    assert eye.bounds[:,1]==pytest.approx([bed.bounds[1,1],lintel.bounds[0,1]])
    # Inscribed circle clears all four pin corners even midway between facets.
    assert np.linalg.norm(eye.vertices[:,[0,2]],axis=1).min()*np.cos(pi/48)>.24*np.sqrt(2)


@pytest.mark.parametrize('part,axis',list(product(range(5),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in pintle(0)]
    fit(parts)
    parts[part].apply_translation(.09*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_wedge():
    parts = [m for _,m in pintle(0)]
    assert sum(m.volume for m in parts[2:4])==pytest.approx(.86**2*.22+.48**2*1.86+1.24*.18*.2)
    v = parts[3].vertices
    v[v[:,1]>.74,1] = .92
    with pytest.raises(AssertionError):
        fit(parts)


def test_sweep():
    for angle in np.linspace(0,pi/2,25):
        stock = screen(angle,'jade')
        for h in (0,4):
            fit([next(stock)[1].apply_translation([0,-h,0]) for _ in range(5)])
        for h in (0,4):
            arm = next(stock)[1]
            axis = np.array([np.cos(angle),0,-np.sin(angle)])
            assert (arm.vertices@axis).min()==pytest.approx(.62)
            assert arm.centroid[1]==pytest.approx(h,abs=1e-9)


def test_avenue():
    assert builder('chichibu_sode') is members
    c = Counter(r for r,_ in members())
    assert c['pin']==c['eye']==c['key']==c['arm']==96
    assert c['wheel']==36 and c['paper']==960 and c['board']==1152
