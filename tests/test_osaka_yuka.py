from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.osaka_yuka import carriage, members, machinery, CENTER
from core.architecture.timber_monuments import builder
from scripts import osaka_yuka_plates as plates


def fit(parts):
    def seats(m,*points):
        assert max(trimesh.proximity.closest_point_naive(m,points)[1])<1e-8
    base,left,k1,right,k2,pin,roller = parts
    seats(base,[.72,.45,0],[0,.62,0],[0,.5,.4])
    seats(pin,[.68,1.2,0],[0,1.3,0],[0,1.2,.1])
    seats(roller,[.27,1.5,0],[0,1.6,0],[0,1.2,.4])
    for s,c,k in [(-1,left,k1),(1,right,k2)]:
        x = .47*s
        seams = [[x+.09,.5,0],[x,.5,.23],[x,.62,.29]]
        seats(base,*seams)
        seats(c,*seams,[x,1.3,0],[x,1.2,.1])
        key = [[x,.23+s*.006,.1],[x+.05,.3,0]]
        seats(c,*key)
        seats(k,*key,[x,.28,.46])


@pytest.mark.parametrize('part',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in carriage()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in carriage()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:-1])==pytest.approx(
        1.44*.27*.8+2*(.24*.88*.68+.18*.25*.46+.1*.12*.46)+.2**2*(1.36-.48))
    assert .1*np.sqrt(2)<.144*np.cos(np.pi/48)


def test_house():
    assert builder('osaka_yuka') is members
    c = Counter(r for r,m in members())
    assert c['roller']==c['sleeper']==16 and c['cheek']==c['key']==32
    assert c['seat']==450 and c['coffer']==360 and c['lectern']==4


def test_exchange(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',machinery)
    path = tmp_path/'yuka.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==17
    turn = np.pi*(1-np.cos(np.linspace(0,2*np.pi,129)))/2
    for i,ch in enumerate(anim['channels']):
        parent = doc['nodes'][ch['target']['node']]
        roles = Counter(doc['nodes'][j]['name'].split('.')[1] for j in parent['children'])
        output = anim['samplers'][ch['sampler']]['output']
        view = doc['bufferViews'][doc['accessors'][output]['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(129,4)
        assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(129))
        if i:
            assert roles=={'roller':1}
            axis = (parent['translation']-CENTER-[0,1.2,0])/3.2
            assert np.linalg.norm(axis)==pytest.approx(1)
            angle = 2*np.unwrap(np.arctan2(q[:,:3]@axis,q[:,3]))
            assert .4*angle==pytest.approx(-3.2*turn,abs=1e-6)
        else:
            assert roles['lectern']==4 and roles['track']==1
            assert 2*np.arctan2(q[:,1],q[:,3])==pytest.approx(turn,abs=1e-6)
