from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.narita_gion import bolster, float_house, members, truck
from core.architecture.timber_monuments import builder
from scripts import narita_gion_plates as plates


def fit(parts):
    def seats(m,points):
        assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
    seats(parts[0],[[2,1,0],[0,1.2,0],[0,1,.22]])
    for s in (-1,1):
        seats(parts[1],[[.3,1,.22*s],[0,.6,.4*s],[.17,.7,.4*s],[0,1.2,0]])
    for j,m in enumerate(parts[2:]):
        seats(m,[[0,.6+.2*j,0],[.17,.65+.1*j,0],[0,.74,.5],[0,.65+.13*j,.79]])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in bolster()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in bolster()]
    assert all(m.is_volume for m in parts)
    # Fork blank less throat and both eyes, plus full axle and paired wedges.
    assert sum(m.volume for m in parts)==pytest.approx(
        .88*(1.08**2-.76*.44)-.34*.2*.64+4*.4*.44+.34*.2*1.58)


def test_avenue():
    assert builder('narita_gion') is members
    c = Counter(r for r,m in members())
    assert c['fork']==c['kingpin']==20 and c['wheel']==c['cotter']+c['counterkey']==40
    assert c['lamp']==200 and c['hashira']==24 and c['kawara']==12416


def test_steering(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',float_house)
    path = tmp_path/'truck.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==2
    assert .215*np.cos(np.pi/48)>.21
    for i,ch in enumerate(anim['channels']):
        parent = doc['nodes'][ch['target']['node']]
        assert parent['translation']==pytest.approx([0,1,4*i-2])
        roles = [doc['nodes'][j]['name'].split('.')[1] for j in parent['children']]
        assert roles==[r for r,m in truck()][:-1]
        output = anim['samplers'][ch['sampler']]['output']
        view = doc['bufferViews'][doc['accessors'][output]['bufferView']]
        q = np.frombuffer(raw,'<f4',129*4,end+8+view['byteOffset']).reshape(-1,4)
        a = (-1)**i*np.pi/12*np.sin(np.linspace(0,2*np.pi,129))
        assert q==pytest.approx(np.column_stack([0*a,np.sin(a/2),0*a,np.cos(a/2)]),abs=1e-7)
        # Half wheelbase budget, including all tyre and key protrusions.
        for role,m in truck():
            x,y,z = m.vertices.T
            assert np.max(abs(z[:,None]*np.cos(a)-x[:,None]*np.sin(a)))<2
            if role not in ('socket','kingpin'):
                assert y.max()<=2.06
