from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.nagasaki_suwa import hinge, members
from core.architecture.timber_monuments import builder
from scripts import nagasaki_suwa_plates as plates


def fit(parts):
    for m,r,ends in zip(parts,[.157,.157,.157,.15,.23],
                         [(-.42,-.22),(.22,.42),(-.21,.21),(-.42,.42),(.42,.51)]):
        for z in ends:
            for x in (-r,r):
                assert np.linalg.norm(m.vertices-[x,0,z],axis=1).min()<1e-8
    for m,w in zip(parts[-2:],[.1,.29]):
        for x in (-w,w):
            for y in (-.04,.04):
                for z in (-.53,-.43):
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in hinge(False)]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in hinge(True)]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[-2].volume+parts[-1].volume==pytest.approx(.2**2*.28+.38*.08*.1)
    assert builder('nagasaki_suwa') is members
    c = Counter(r for r,m in members())
    assert c['pin']==c['key']==32 and c['pole']==16
    assert c['mat']==1468
    assert c['kawara']==15840


def test_wave(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'pavilion',lambda:())
    path = tmp_path/'wave.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    nodes = doc['nodes']
    assert len(anim['channels'])==32
    p = np.zeros((129,3))
    frame = np.tile(np.eye(3),(129,1,1))
    parent = doc['scenes'][0]['nodes']
    for n,ch in enumerate(anim['channels']):
        i = ch['target']['node']
        assert i in parent and ch['target']['path']=='rotation'
        parent = nodes[i]['children']
        roles = Counter(nodes[k]['name'].split('.')[1] for k in parent if 'mesh' in nodes[k])
        assert roles['tongue']==1 and roles['pin']==(n<31)
        sampler = anim['samplers'][ch['sampler']]
        v = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        q = np.frombuffer(raw,'<f4',v['byteLength']//4,end+8+v['byteOffset']).reshape(129,4)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and np.allclose(q[[0,-1]], [0,0,0,1])
        axis = 1+n%2
        assert not q[:,[0,3-axis]].any()
        p += frame@nodes[i]['translation']
        assert np.allclose(p[0],[6*(n//2)-48+2*(n%2),5,0])
        a,b = (axis+1)%3,(axis+2)%3
        rot = np.tile(np.eye(3),(129,1,1))
        rot[:,a,a] = rot[:,b,b] = 1-2*q[:,axis]**2
        rot[:,a,b] = -2*q[:,axis]*q[:,3]
        rot[:,b,a] = -rot[:,a,b]
        frame = frame@rot
        if n%2:
            assert (p+frame@[4,-3.45,0])[:,1].min()>.28
    head = p+frame@[4,0,0]
    assert np.ptp(head[:,2])>1 and np.ptp(head[:,1])>.5
