from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bhaktapur_tundal import saddle
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    seat,left,a,right,b = parts
    def contact(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,leg,key in [(-1,left,a),(1,right,b)]:
        for u,z in product((-.08,.08),(-.18,.18)):
            x = s*.46+u
            for m in (seat,leg,key):
                contact(m,(x,-.56,z))
            for m in (leg,key):
                contact(m,(x,-.79+s*z*draft,z))
            for m in (seat,leg):
                contact(m,(x,0,z))


@pytest.mark.parametrize('draft',[.03,.08,.13])
def test_joint(draft):
    parts = [m for r,m in saddle(draft) if r!='petal']
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[1].euler_number==parts[3].euler_number==-6
    assert sum(m.volume for m in parts)==pytest.approx(
        1.82*.56*.88+2*(.48*.3*.36+.23*.16*1.08+.46*(.52*3.6-3*.74*.16)))


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for r,m in saddle() if r!='petal']
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.08)


def test_shrine():
    counts = Counter()
    stairs,heads,noses = [],[],[]
    for role,m in builder('bhaktapur_tundal')():
        counts[role] += 1
        if role=='tread':
            stairs.append(m.bounds[1,1])
        if role=='tundal':
            heads.append(m.bounds[1,1])
        if role=='nose':
            noses.append(m.bounds[0,1])
    assert counts['seat']==100
    assert counts['tusk']==len(heads)==200
    assert counts['brass']==460 and counts['rafter']==720
    assert counts['clay']+counts['rust']+counts['ember']>16000
    np.testing.assert_allclose(stairs,np.arange(1,61)*.2)
    np.testing.assert_allclose(heads,np.repeat(noses,np.repeat([18,14,10,6,2],4)))
