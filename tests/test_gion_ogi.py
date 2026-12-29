from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.gion_ogi import keeper, members, fan, leaf
from core.architecture.timber_monuments import builder
from scripts import gion_ogi_plates as plates


def fit(parts):
    def seats(m,points):
        assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
    seats(parts[0],[[.4,.2,0],[0,.7,0],[0,.4,.26],[0,.4,-.26]])
    seats(parts[1],[[.4,.2,0],[.8,.3,0],[0,.2,.4]])
    for s,key in zip((-1,1),parts[2:]):
        seats(key,[[1.16,.4,s*.18],[0,.3,s*.18],[0,.4,s*.26],[.3,.48+s*.018,s*.18]])
        seats(parts[0],[[.3,.48+s*.018,s*.18]])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in keeper()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in keeper()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        .7*.8**2+.3*(1.88**2-.8**2)+2*.16*.18*(2.32-.8))


def test_theatre():
    assert builder('gion_ogi') is members
    c = Counter(r for r,m in members())
    assert c['eye']==c['washer']==17 and c['keeper']==2
    assert c['batten']==816 and c['seat']==156 and c['stage']==296
    assert c['kawara']>15000


def test_fold(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',fan)
    path = tmp_path/'ogi.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==17
    # Vertical lanes and inscribed bore guarantee clearance between keys too.
    assert .61*np.cos(np.pi/48)>.6
    for i,ch in enumerate(anim['channels']):
        parent = doc['nodes'][ch['target']['node']]
        roles = [doc['nodes'][j]['name'].split('.')[1] for j in parent['children']]
        parts = list(leaf(i-8))
        assert roles==[r for r,m in parts]
        vertices = np.vstack([m.vertices for _,m in parts])
        assert vertices[:,1].min()==pytest.approx(9+.3*i)
        assert vertices[:,1].max()==pytest.approx(9.24+.3*i)
        output = anim['samplers'][ch['sampler']]['output']
        view = doc['bufferViews'][doc['accessors'][output]['bufferView']]
        q = np.frombuffer(raw,'<f4',129*4,end+8+view['byteOffset']).reshape(-1,4)
        assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(129))
        assert not q[:,::2].any()
        angle = 9*(i-8)+np.degrees(2*np.arctan2(q[:,1],q[:,3]))
        assert angle==pytest.approx((i-8)*(5+4*np.cos(np.linspace(0,2*np.pi,129))),abs=2e-5)
