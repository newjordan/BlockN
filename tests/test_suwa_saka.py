from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.suwa_saka import members, brake, incline, BASIS
from core.architecture.timber_monuments import builder
from scripts import suwa_saka_plates as plates


def fit(parts):
    def seats(m,points):
        assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
    for s in (-1,1):
        seats(parts[0],[[s*.21,.6,0],[0,.6,s*.24],[.34,.9,0]])
        seats(parts[1],[[s*.21,.6,0],[0,.6,s*.24],[0,.9,0],[0,1.02,s*.12]])
    for j,m in enumerate(parts[2:]):
        seats(m,[[0,.9+j*.24,0],[.5,1.075,0],[0,.96+j*.12,.12],[.69,.96+j*.16,0]])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in brake()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in brake()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        (.9*1.04-.42*.48)*.5+.42*(.48*1.78-.24**2)+1.38*.24**2)


def test_procession():
    assert builder('suwa_saka') is members
    c = Counter(r for r,m in members())
    assert c['trunk']==12 and c['dog']==c['guide']==c['backkey']==48
    assert c['rack']==672 and c['mat']==672 and c['onbashira']==4
    assert c['gilt']==240 and c['kawara']>12000


def test_release_before_haul(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',incline)
    path = tmp_path/'haul.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    paths = []
    for ch in anim['channels']:
        parent = doc['nodes'][ch['target']['node']]
        roles = Counter(doc['nodes'][i]['name'].split('.')[1] for i in parent['children'])
        if paths:
            assert roles==dict(dog=48,key=48,backkey=48)
        else:
            assert roles['runner']==24 and roles['guide']==48 and not roles['rack']
        output = anim['samplers'][ch['sampler']]['output']
        view = doc['bufferViews'][doc['accessors'][output]['bufferView']]
        paths.append(np.frombuffer(raw,'<f4',129*3,end+8+view['byteOffset']).reshape(-1,3)@BASIS.T)
    body,dogs = paths
    assert body[:,2]==pytest.approx(dogs[:,2],abs=1e-6)
    assert body[:,:2]==pytest.approx(np.zeros((129,2)),abs=1e-6)
    assert dogs[[0,-1]]==pytest.approx(np.array([[0,0,0],[0,0,6]]),abs=1e-6)
    # Every moving interpolation interval clears the rack; seated dogs
    # bear on the downhill tooth and leave 40 mm at the uphill face.
    teeth = [m.bounds[:,2] for r,m in incline() if r=='rack'][:84]
    for a,b in zip(dogs,dogs[1:]):
        if abs(b[2]-a[2])>1e-6:
            assert min(a[1],b[1])>.32
        else:
            for z in (10,18,34,42,58,66):
                j = round(z+a[2])
                assert teeth[j-1][1]==pytest.approx(z+a[2]-.24)
                assert teeth[j][0]==pytest.approx(z+a[2]+.28)
