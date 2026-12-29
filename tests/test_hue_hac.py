from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.hue_hac import crane, members, swivel
from core.architecture.timber_monuments import builder
from scripts import hue_hac_plates as plates


def fit(parts):
    def seats(m,points):
        assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
    seats(parts[0],[[.155,.3,0],[0,.6,.4],[0,.3,.72]])
    for i,s in enumerate((-1,1)):
        lug,spar,key = parts[1+3*i:4+3*i]
        seats(lug,[[.36,.4,.8*s],[0,.21,.95*s],[0,.3,.87*s]])
        seats(spar,[[.36*s,.3,0],[.4*s,.6,0],[.4*s,.3,.87*s]])
        seats(key,[[.67,.3,.95*s],[0,.21,.95*s],[0,.3,.87*s]])


@pytest.mark.parametrize('part',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in swivel()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in swivel()]
    assert all(m.is_volume for m in parts)
    bore = 24*.155**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(
        .6*(.72*2.36-bore+2*.16*11)+2*.16*.18*(1.34-1.04))


def test_theatre():
    assert builder('hue_hac') is members
    c = Counter(r for r,m in members())
    assert c['boss']==c['pintle']==15 and c['drift']==c['spar']==30
    assert c['wing']==300 and c['pillar']==74 and c['kawara']==19278


def test_wave(tmp_path,monkeypatch):
    def pair():
        for x in (0,4):
            for r,m in crane():
                yield r,m.apply_translation([x,0,0])
    monkeypatch.setattr(plates,'members',pair)
    path = tmp_path/'flight.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==2
    assert .155*np.cos(np.pi/48)>.15
    vertices = np.vstack([m.vertices for r,m in list(crane())[:-4]])
    for i,ch in enumerate(anim['channels']):
        parent = doc['nodes'][ch['target']['node']]
        assert parent['translation']==pytest.approx([4*i,.3,0])
        roles = [doc['nodes'][j]['name'].split('.')[1] for j in parent['children']]
        assert roles==[r for r,m in crane()][:-4]
        output = anim['samplers'][ch['sampler']]['output']
        view = doc['bufferViews'][doc['accessors'][output]['bufferView']]
        q = np.frombuffer(raw,'<f4',129*4,end+8+view['byteOffset']).reshape(-1,4)
        a = .14*np.sin(np.linspace(0,2*np.pi,129)-i*np.pi/4)
        assert q==pytest.approx(np.column_stack([0*a,np.sin(a/2),0*a,np.cos(a/2)]),abs=1e-7)
        x,y,z = vertices.T
        # The tips can leave their nominal lanes; compare the two envelopes.
        projected = x[:,None]*np.cos(a)+z[:,None]*np.sin(a)+4*i
        if i:
            assert np.all(right<projected.min(0))
        right = projected.max(0)
