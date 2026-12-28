from collections import Counter
import numpy as np
import pytest
from core.architecture.sapmi import gate
from core.architecture.timber_monuments import builder


def fits(parts):
    stump,front,back,lower,upper,beam = parts
    def equal(a,b):
        return np.allclose(a,b,atol=1e-9,rtol=0)
    for m,z in [(front,-.27),(back,.27),(beam,0)]:
        bore = m.vertices[(abs(m.vertices[:,0]+2)<.15)]
        if not equal(bore.mean(0),stump.bounds.mean(0)+[0,1.6,z]):
            return False
        for key in (lower,upper):
            if not equal(key.bounds[:,0],[bore[:,0].min(),bore[:,0].max()]):
                return False
            if not equal(key.bounds[:,2],stump.bounds[:,2]+[-.22,.22]):
                return False
        if not equal([lower.bounds[0,1],upper.bounds[1,1]],[bore[:,1].min(),bore[:,1].max()]):
            return False
    return equal(lower.vertices[lower.vertices[:,1]>2.81],upper.vertices[upper.vertices[:,1]<2.99])


def joint():
    p = [m for r,m in gate() if r in ('stump','fork','heel','tip','lintel')]
    return p[:5]+[p[10]]


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = joint()
    assert fits(parts)
    parts[i].apply_translation(.018*d)
    assert not fits(parts)


def test_opposed_drive():
    _,a,b,lo,hi,t = joint()
    assert t.is_volume and t.volume==pytest.approx(.36*(5.2*.6-2*.2**2))
    assert a.volume+b.volume==pytest.approx(.36*(.48*.9-.2**2))
    assert lo.volume+hi.volume==pytest.approx(.2**2*1.16)
    for shift in np.linspace(0,.93,32):
        # Heel withdraws towards +Z, tip towards -Z. Compare seam planes over shared depth.
        z = np.linspace(-.58+shift,.58-shift,8)
        if z[0]>z[-1]:
            continue
        def seam(m,delta):
            v = m.vertices[(m.vertices[:,1]>2.81)&(m.vertices[:,1]<2.99)]
            return np.polyval(np.polyfit(v[:,2]+delta,v[:,1],1),z)
        assert np.allclose(seam(hi,-shift)-seam(lo,shift),.18*shift)


def test_ground():
    c = Counter(r for r,m in builder('sapmi')())
    assert c['stump']==c['heel']==c['tip']==48 and c['fork']==96
    assert c['pile']==48 and c['snow']==8928 and c['spar']==23
    assert c['shingle']==9672 and c['pale']==2256 and sum(c.values())>20000
