import json
import struct
import numpy as np
import pytest
from core.architecture import osaka_butai as theatre
from core.architecture.timber_monuments import builder
from scripts import osaka_butai_plates as plates


def fit(parts,p):
    for i,(m,z,h) in enumerate(zip(parts,[0,-.475,.475,-.345,.345,0],[.98,.03,.03,.23,.23,.44],strict=True)):
        radius = np.linalg.norm(m.vertices[:,:2],axis=1)
        assert np.allclose(m.bounds[:,2],z+np.array([-.5,.5])*h)
        if i==0:
            assert radius.max()==pytest.approx(p)
        else:
            bore = m.vertices[radius<.115,:2]
            assert len(bore)==96
            assert np.allclose(np.linalg.norm(bore,axis=1),p+(.004 if i>=3 else 0))
            if i>=3:
                assert radius.min()*np.cos(np.pi/48)>p


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(6))
def test_damage(axis,part):
    parts = [m for _,m in theatre.hinge()]
    fit(parts,.075)
    parts[part].apply_translation(.02*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.075)


@pytest.mark.parametrize('p',[.05,.075,.1])
def test_bearing(p):
    parts = [m for _,m in theatre.hinge(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[3].bounds[1,2]<parts[5].bounds[0,2]<parts[5].bounds[1,2]<parts[4].bounds[0,2]
    assert parts[5].bounds[1,0]==pytest.approx(.6)


def test_tracks(tmp_path,monkeypatch):
    assert builder('osaka_butai') is theatre.members
    monkeypatch.setattr(theatre,'stage',lambda n: iter(()))
    path = tmp_path/'test.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    nodes = doc['nodes']
    anim, = doc['animations']
    def samples(ch):
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(601,4)
    tracks = {ch['target']['node']:samples(ch) for ch in anim['channels']}
    assert len(tracks)==20
    roots = [j for j in doc['scenes'][0]['nodes'] if j in tracks]
    assert len(roots)==10
    for k,j in enumerate(roots):
        x,z,n = theatre.FLEET[k//2]
        s = (-1,1)[k%2]
        assert np.allclose(nodes[j]['translation'],[x+s*7.25,1.06,z])
        *wing,lamp = nodes[j]['children']
        assert len(wing)==17*17
        assert len(nodes[lamp]['children'])==17*4
        assert np.allclose(nodes[lamp]['translation'],[s*4.88,-.16,0])
        q = tracks[j]
        assert np.allclose(q*[1,1,-1,1],tracks[lamp])
        assert np.allclose(np.linalg.norm(q,axis=1),1)
        a = 2*s*np.arctan2(q[:,2],q[:,3])
        assert np.allclose(a,np.radians(82)*np.sin(np.linspace(0,np.pi,601))**(2*n),atol=3e-7)
        assert (1.06+4.88*np.sin(a)-.16*np.cos(a)-1.2).min()>-1.35
