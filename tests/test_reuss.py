from collections import Counter
import numpy as np
import pytest
from core.architecture import reuss
from core.architecture.timber_monuments import builder


def fit(parts,i):
    # Undo the arch slope and compare both notch boundaries and wedge seam.
    def local(m):
        x,y,z = m.vertices.T
        u = x-(6*i-24)
        return np.column_stack((u-3,y-reuss.rise(i)-u*(5.25-1.5*i)/6,z))
    a,b,c,d = map(local,parts)
    for p,sign in [(a,-1),(b,1)]:
        for x in (-.2,.2):
            for y in (0,sign*.2):
                zs = p[np.isclose(p[:,0],x)&np.isclose(p[:,1],y),2]
                if len(zs)!=2 or not np.allclose(sorted(zs),[-.36,.36]):
                    return False
    for p,h in [(c,-.2),(d,.2)]:
        for x in (-.2,.2):
            for z in (-.55,.55):
                ys = p[np.isclose(p[:,0],x)&np.isclose(p[:,2],z),1]
                if len(ys)!=2 or not np.allclose(sorted(ys),sorted([h,.22*z])):
                    return False
    return True


@pytest.mark.parametrize('piece',range(4))
@pytest.mark.parametrize('axis',np.eye(3))
def test_damage(piece,axis):
    for i in range(8):
        parts = [m for _,m in reuss.scarf(i)]
        assert fit(parts,i)
        parts[piece].apply_translation(.06*axis)
        assert not fit(parts,i)


def test_crossing():
    counts = Counter(role for role,_ in builder('reuss')())
    assert counts['heel']==counts['toe']==48
    assert counts['oak']==counts['strut']==96
    assert counts['hanger']==100 and counts['transom']==25
    assert counts['shake']+counts['larch']==15360
