from collections import Counter
import numpy as np
import pytest
from core.architecture.conwy import hoist, PITCH
from core.architecture.timber_monuments import builder


def aligned(parts):
    disks = [m for r,m in parts if r=='disk']
    pins = [m for r,m in parts if r=='stave']
    for disk in disks:
        v = disk.vertices
        for pin in pins:
            d = np.linalg.norm(v[:,:2]-pin.bounds.mean(0)[:2],axis=1)
            if np.count_nonzero(np.isclose(d,.1))!=48:
                return False
            if not np.isclose(pin.bounds[:,2].mean(),0) or not np.isclose(abs(disk.bounds[:,2].mean()),.33):
                return False
    return True


@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',[0,3,7,13])
def test_damage(index,shift):
    parts = list(hoist(.8))
    assert aligned(parts)
    parts[index][1].apply_translation(.04*shift)
    assert not aligned(parts)


def test_mesh_cycle():
    for lift in np.linspace(0,2,81):
        parts = list(hoist(lift))
        disks = [m for r,m in parts if r=='disk']
        assert all(m.is_volume and m.euler_number==-24 for m in disks)
        pins = np.array([m.bounds.mean(0)[:2] for r,m in parts if r=='stave'])
        teeth = np.array([m.bounds[:,:2] for r,m in parts if r=='tooth'])
        p = pins[:,None,:]
        gap = np.linalg.norm(np.clip(p,teeth[:,0],teeth[:,1])-p,axis=2).min()-.1
        assert .004<gap<.019
        assert np.allclose(np.diff(teeth[:,0,1]),PITCH)
        assert min(m.bounds[0,1] for r,m in parts if r=='gate')==pytest.approx(-8+lift)
    with pytest.raises(ValueError):
        list(hoist(2.01))


def test_mills():
    c = Counter(r for r,_ in builder('conwy')())
    assert c['disk']==12 and c['stave']==72 and c['tooth']==66
    assert c['gate']==96 and c['float']==96 and c['king']==18
    assert c['slate']+c['blue']==16512
