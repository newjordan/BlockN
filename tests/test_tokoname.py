from collections import Counter
import numpy as np
import pytest
from core.architecture.tokoname import wheel, hall
from core.architecture.timber_monuments import builder


def seated(parts):
    sole,left,right,journal,collar,kick,shaft,head = parts
    if not np.allclose([left.bounds[1,2],right.bounds[0,2]],[0,0]):
        return False
    for m in parts:
        x,y,z = m.vertices.T
        if m in (left,right):
            r = np.hypot(x,z)
            if not np.allclose([min(r),max(r)],[.095,.31]):
                return False
        elif not np.allclose(m.bounds.mean(0)[[0,2]],0):
            return False
    for shoe in (left,right):
        if not np.allclose([shoe.bounds[0,1],shoe.bounds[1,1]],
                           [sole.bounds[1,1],collar.bounds[0,1]]):
            return False
    chain = [journal,collar,kick,shaft,head]
    return all(np.isclose(a.bounds[1,1],b.bounds[0,1]) for a,b in zip(chain,chain[1:]))


@pytest.mark.parametrize('part',range(8))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(part,shift):
    parts = [m for _,m in wheel()][:-1]
    assert seated(parts)
    parts[part].apply_translation(shift)
    assert not seated(parts)


def test_rotation_and_thrust():
    _,left,right,journal,collar,*_ = [m for _,m in wheel()]
    area = 16*np.sin(np.pi/16)
    assert left.volume+right.volume == pytest.approx(area*(.23**2*.1+.31**2*.05-.095**2*.15))
    bore = .095*np.cos(np.pi/32)
    assert min(journal.vertices[:,1])>.05
    for a in np.linspace(0,2*np.pi,65):
        c,s = np.cos(a),np.sin(a)
        points = journal.vertices[:,[0,2]] @ [[c,s],[-s,c]]
        assert np.linalg.norm(points,axis=1).max()<bore
    assert .095 < collar.extents[0]/2*np.cos(np.pi/16) < .31*np.cos(np.pi/32)


def test_roof_and_vault():
    parts = list(hall(True))
    for role,m in parts:
        if role in ('ridge','keta'):
            for x,y,z in m.vertices:
                if y>m.bounds[0,1]:
                    assert y==pytest.approx(14-.5*abs(x))
    arch = [m for role,m in parts if role=='clay' and m.bounds[0,2]==-5]
    assert len(arch)==24
    for a,b in zip(arch,arch[1:]):
        assert np.isclose(np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2),0).sum()==4


def test_palace():
    counts = Counter(role for role,m in builder('tokoname')())
    assert counts['kick']==162 and counts['shoe']==324
    assert counts['kawara']==30240 and counts['kusabi']==324
    assert counts['tread']==192
