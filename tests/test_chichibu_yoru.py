from collections import Counter
from math import pi
import numpy as np
import pytest
from core.architecture.chichibu_yoru import saddle
from core.architecture.timber_monuments import builder


def check(parts,d):
    bed,spine,*rest = parts
    assert np.allclose(bed.bounds,[[-1.1,0,-1.3],[1.1,.1,1.3]])
    assert np.allclose(spine.bounds,[[-.1,.1,-1.3],[.1,.68,1.3]])
    for s in (-1,1):
        fence,a,b,end,slide,shoe = rest[:6]
        del rest[:6]
        def local(m):
            return m.vertices*[s,1,s]
        for m,c in [(fence,[.97,.39,0]),(a,[.97,.965,-1.08]),(b,[.97,.965,1.08]),(end,[.47,.38,1.2])]:
            assert np.allclose(local(m).mean(0),c)
        if d==.6:
            assert np.allclose(local(rest.pop(0)).mean(0),[.47,.38,.8])
        for m,base in [(slide,.1),(shoe,.86+.4*d)]:
            x,y,z = local(m).T
            assert np.allclose([min(x),max(x)],[.1,.84])
            assert np.allclose([min(z),max(z)],[-.5-d,1.1-d] if m is slide else [-.5,.5])
            assert np.allclose(sorted(y),sorted([base]*4+list(.39+.4*(np.array([min(z),max(z)]*2)+d))))
    for m,y in zip(rest,[.91,1.03,1.23,1.23,1.56],strict=True):
        assert np.allclose(m.bounds.mean(0),[0,y+.4*d,0])


@pytest.mark.parametrize('idx',range(21))
@pytest.mark.parametrize('axis',range(3))
def test_damage(idx,axis):
    p = [m for _,m in saddle(.6,.7)]
    check(p,.6)
    p[idx].apply_translation(np.eye(3)[axis]*.05)
    with pytest.raises(AssertionError):
        check(p,.6)


def test_motion():
    for d in np.linspace(0,.6,31):
        p = [m for _,m in saddle(d)]
        check(p,d)
        assert p[6].volume==pytest.approx(.74*1.6*.41)
        assert p[7].volume==pytest.approx(.74*.47)
    for a in np.linspace(0,pi/2,37):
        check([m for _,m in saddle(.6,a)],.6)
    with pytest.raises(ValueError):
        list(saddle(.59,.1))


def test_avenue():
    c=Counter(r for r,_ in builder('chichibu_yoru')())
    assert c['wheel']==32 and c['slide']==16 and c['stop']==12
    assert c['mat']==1536 and c['amber']+c['flame']==1760
