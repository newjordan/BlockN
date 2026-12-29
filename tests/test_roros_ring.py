from collections import Counter
import json
import struct
import numpy as np
import pytest
import trimesh
from core.architecture.roros_ring import cheeks, bell, members
from core.architecture.timber_monuments import builder
from scripts import roros_ring_plates as plates


def fit(seat,cap,left,right):
    def on(m,p):
        assert trimesh.proximity.closest_point_naive(m,[p])[1][0]<1e-8
    for s,pin in [(-1,left),(1,right)]:
        assert pin.bounds[:,0]==pytest.approx([-.46,.46])
        for x in (-.17,.17):
            for y in (-.62,-.46):
                for z in (.60,.74):
                    for m in (pin,seat,cap):
                        on(m,[x,y,s*z])
            for z in (.50,.84):
                for m in (seat,cap):
                    on(m,[x,-.62,s*z])
        for m,d in [(seat,-1),(cap,1)]:
            on(m,[s*.36,d*.32,0])
            on(m,[0,d*.32,0])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    pieces = [m for _,m in cheeks()]
    fit(*pieces)
    pieces[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(*pieces)


def test_stock():
    parts = [m for _,m in cheeks()]
    assert all(m.is_volume for m in parts)
    bore = 24*.32**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.72*(2*1.49-bore)+2*.2*.14*.16)
    assert .316 < .32*np.cos(np.pi/48)


def test_palace():
    assert builder('roros_ring') is members
    c = Counter(r for r,m in members())
    assert c['spire']==5 and c['bronze']==69 and c['mast']==460
    assert c['seat']==138 and c['trenail']==276 and c['stave']==7360
    assert c['shake']+c['snow']==187*128


def test_peal(tmp_path,monkeypatch):
    def pair():
        for y in (6,16):
            for role,m in bell():
                yield role,m.apply_translation([33,y,0])
    monkeypatch.setattr(plates,'members',pair)
    path = tmp_path/'pair.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    assert len(anim['channels'])==2
    for i,ch in enumerate(anim['channels']):
        parent = doc['nodes'][ch['target']['node']]
        assert parent['translation']==pytest.approx([33,6+10*i,0])
        roles = Counter(doc['nodes'][j]['name'].split('.')[1] for j in parent['children'])
        assert roles['journal']==2 and not roles['seat'] and roles['bronze']==1
        s = anim['samplers'][ch['sampler']]
        q = read(s['output']).reshape(129,4)
        assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(129))
        assert not q[:,1:3].any()
        angle = 2*np.arctan2(q[:,0],q[:,3])
        assert angle==pytest.approx((-1)**i*.85*np.sin(np.pi*read(s['input']).astype(float)),abs=1e-6)
