import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.aki_mai import cradle, members, unit
from core.architecture.timber_monuments import builder
from scripts import aki_mai_plates as plates


def fit(parts):
    fork,lid,left,right,liner = parts
    for s,key in [(-1,left),(1,right)]:
        for x in (-.16,.16):
            for z in (.46*s,.74*s):
                for m in (fork,lid):
                    assert np.linalg.norm(m.vertices-[x,.46,z],axis=1).min()<1e-8
        for m,a in [(key,.44),(fork,.16)]:
            for x in (-a,a):
                for z in (.52*s,.68*s):
                    assert np.linalg.norm(m.vertices-[x,.62+.11*x,z],axis=1).min()<1e-8
    assert liner.bounds==pytest.approx(np.array([[-.32,-.3,-.3],[.32,.3,.3]]))


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in cradle()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in cradle()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    bore = 24*.21**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.64*(1.64-bore)+2*(.32*.28*.32+.56*.16*.16))


def test_precinct():
    assert builder('aki_mai') is members
    c = Counter(r for r,m in members())
    assert c['fork']==12 and c['cotter']==24 and c['pivot']==6
    assert c['plank']==174 and c['brocade']==600 and c['silk']==600


def test_tide(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',unit)
    path = tmp_path/'tide.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    def data(ch):
        node = doc['nodes'][ch['target']['node']]
        sampler = anim['samplers'][ch['sampler']]
        return [doc['nodes'][i] for i in node['children']],read(sampler['output']).reshape(129,-1)
    bridge,q = data(anim['channels'][0])
    raft,d = data(anim['channels'][1])
    assert d[:,1].max()==pytest.approx(1.2)
    assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(129))
    assert not q[:,1:3].any()
    def centers(nodes,role):
        for n in nodes:
            if '.'+role+'.' in n['name']:
                prim = doc['meshes'][n['mesh']]['primitives'][0]
                v = read(prim['attributes']['POSITION']).reshape(-1,3)+n['matrix'][12:15]
                yield (v.max(0)+v.min(0))/2
    a,b = centers(bridge,'pivot')
    assert np.linalg.norm(a)<1e-6
    axis = (b[1]+1j*b[2])*(q[:,3]+1j*q[:,0])**2
    liners = list(centers(raft,'liner'))
    assert len(liners)==2
    for x,y,z in liners:
        assert abs(x)==pytest.approx(2.6)
        assert abs(axis-(y+d[:,1]+1j*(z+d[:,2]))).max()<4e-6
