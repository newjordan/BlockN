from collections import Counter
import numpy as np
import pytest
from core.architecture.sulawesi import fork, lift, roof
from core.architecture.timber_monuments import builder


def audit(parts,s):
    # Remove the rake to measure bearing faces and the square-sided key passage.
    local = {}
    for role,m in parts.items():
        assert m.is_volume
        x,y,z = m.vertices.copy().T
        y -= lift(16)+(s*z-16)*(lift(17)-lift(16))
        local[role] = np.array([x,y,z-s*16.5]).T
    for role,width,base in [('fork',.76,-2),('tongue',.4,0),('mast',.76,None)]:
        p = local[role]
        assert np.allclose(p[:,[0,2]].min(0),[-width,-.5])
        assert np.allclose(p[:,[0,2]].max(0),[width,.5])
        if base is None:
            assert np.count_nonzero(np.isclose(p[:,1],-2))==4
        else:
            assert np.allclose([p[:,1].min(),p[:,1].max()],[base,1])
            for y in (.32,.58):
                for z in (-.14,.14):
                    face = p[np.isclose(p[:,1],y)&np.isclose(p[:,2],z),0]
                    assert set(face)==({-.76,-.4,.4,.76} if role=='fork' else {-.4,.4})
    for name,h in [('lower',.32),('upper',.58)]:
        expected = [(x,y,z) for x in (-1.2,1.2) for y in (h,.45+.07*x) for z in (-.14,.14)]
        assert np.allclose(sorted(map(tuple,local[name].round(8))),sorted(expected))


@pytest.mark.parametrize('s',[-1,1])
@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('role','fork tongue mast upper lower'.split())
def test_damage(s,axis,role):
    parts = dict(fork(s))
    parts[role].apply_translation(.045*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts,s)


def test_saddle():
    for s in (-1,1):
        parts = dict(fork(s))
        audit(parts,s)
        total = sum(parts[r].volume for r in ('fork','tongue','lower','upper'))
        assert total==pytest.approx(3*1.52+(2.4-1.52)*.26*.28)
    ridge = sorted((m for r,m in roof() if r in ('spar','tongue')),key=lambda m:m.bounds[0,2])
    assert len(ridge)==40
    for a,b in zip(ridge,ridge[1:]):
        def end(m,k):
            face = m.vertices[m.vertices[:,2]==m.bounds[k,2]]
            corners = face[(face[:,1]==min(face[:,1])) | (face[:,1]==max(face[:,1]))]
            assert len(corners)==4
            return sorted(map(tuple,corners))
        assert np.allclose(end(a,1),end(b,0))


def test_court():
    c = Counter(r for r,m in builder('sulawesi')())
    assert c['fork']==c['mast']==c['lower']==c['upper']==22
    assert c['pile']==484 and c['nuki']==121 and c['kusabi']==484
    assert c['rib']==14080 and c['bamboo']+c['binding']+c['straw']==28160
