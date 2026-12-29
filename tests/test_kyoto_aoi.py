from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kyoto_aoi import members, sector, running_gear, T, PITCH
from core.architecture.timber_monuments import builder


def fit(parts,draw):
    for part,d in zip(parts,[.32,.11,.42]):
        x,y,z = part.vertices.T
        for s,t in product((-1,1),repeat=2):
            corner = np.isclose(x,s*.04)&np.isclose(z,t*d+(draw if d==.42 else 0))
            assert np.allclose(sorted(y[corner&(y>.5)&(y<.68)]),[.52,.60+.08*t*d])
    assert np.allclose(parts[3].bounds,[[-2*T,1.78,-.17],[2*T,2,.17]])
    assert parts[1].bounds[1,1]==pytest.approx(parts[3].bounds[0,1])


@pytest.mark.parametrize('draw',np.linspace(0,.8,17))
def test_key(draw):
    parts = [m for _,m in sector(draw)]
    fit(parts,draw)
    assert all(m.is_volume for m in parts)
    stock = T*(.72**2-.24**2)*.64+.184*(1.78-.72)*.22
    assert sum(m.volume for m in parts[:3])==pytest.approx(stock+.08**2*.2)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in sector()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises((AssertionError,ValueError)):
        fit(parts,0)


@pytest.mark.parametrize('angle',np.linspace(0,PITCH,25))
def test_bore(angle):
    shaft,bed,cap,*_ = [m for _,m in running_gear(angle)]
    # Support function against every bore flat; clearance holds between vertices too.
    a = (np.arange(32)+.5)*np.pi/16
    normals = np.stack([np.cos(a),np.sin(a)])
    for half in (bed,cap):
        xy = half.vertices[:,:2]
        ring = np.unique(xy[np.linalg.norm(xy,axis=1)<.3],axis=0)
        assert len(ring)==17
        assert np.allclose(np.linalg.norm(ring,axis=1),.25)
    assert (shaft.vertices[:,:2]@normals).max()<.25*np.cos(np.pi/32)
    assert bed.volume+cap.volume==pytest.approx(.76*(.92**2-16*.25**2*np.sin(np.pi/16)))


def test_galleries():
    assert builder('kyoto_aoi') is members
    c = Counter(role for role,_ in members())
    assert c['axle']==39 and c['bed']==c['cap']==78
    assert c['key']==c['hub']==c['rim']==c['spoke']==936
    assert c['mast']==170 and c['king']==71 and c['lantern']==1404
    assert c['kawara']>20000
