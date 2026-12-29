from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.inuyama_dolls import drive, members
from core.architecture.timber_monuments import builder
from scripts import inuyama_dolls_plates as plates


def check(p):
    shaft,key,top,bottom,shoe,stem = p[:6]
    assert np.allclose(shaft.bounds,[[-1.5,-.24,-.24],[1.5,.24,.24]])
    assert np.allclose(key.bounds,[[-1.5,.14,-.08],[1.5,.36,.08]])
    for s in (-1,1):
        for m,y,z in [(top,.36,.08),(top,.24,.24),(bottom,-.24,.24),(shaft,.14,.08)]:
            assert np.linalg.norm(m.vertices-[.27 if m is not shaft else 1.5,y,s*z],axis=1).min()<1e-8
    h = max(top.bounds[1,1],bottom.bounds[1,1])
    assert np.allclose(shoe.bounds,[[-.4,h,-.75],[.4,h+.17,.75]])
    assert np.allclose(stem.bounds,[[-.13,h+.17,-.13],[.13,h+3,.13]])


@pytest.mark.parametrize('i,k',list(product(range(6),range(3))))
def test_damage(i,k):
    p = [m for _,m in drive(1,.8)]
    check(p)
    p[i].apply_translation(.1*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(p)


def test_program(tmp_path,monkeypatch):
    # Decode actual glTF animation streams independently of the plate renderer.
    monkeypatch.setattr(plates,'members',lambda:drive(1,.8))
    path = tmp_path/'rig.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    def data(i):
        ac = doc['accessors'][i]
        b = doc['bufferViews'][ac['bufferView']]
        return np.frombuffer(raw,'<f4',b['byteLength']//4,end+8+b['byteOffset']).reshape(ac['count'],-1)
    anim, = doc['animations']
    a,b,c = anim['samplers']
    assert np.allclose(data(a['input']).ravel(),np.arange(97)/24)
    assert np.array_equal(data(a['output']),data(b['output']))
    assert [len(doc['nodes'][ch['target']['node']]['children']) for ch in anim['channels']]==[2,2,11]
    p = [m for _,m in drive(1,.8)]
    assert all(m.is_volume for m in p)
    assert p[0].volume+p[1].volume==pytest.approx(3*(.48**2+.12*.16))
    rim = np.vstack([p[2].vertices,p[3].vertices])
    for (x,y,z,w),delta in zip(data(b['output']),data(c['output']),strict=True):
        assert y==z==0
        height = rim[:,1]*(1-2*x*x)-rim[:,2]*2*x*w
        contact = height.argmax()
        assert abs(rim[contact,1]*2*x*w+rim[contact,2]*(1-2*x*x))<.75
        assert np.allclose(delta,[0,height.max()-p[4].bounds[0,1],0],atol=1e-6)


def test_cascade():
    assert builder('inuyama_dolls') is members
    counts = Counter(r for r,m in members())
    assert counts['shaft']==counts['key']==23
    assert counts['cam']==counts['heel']==counts['mask']==131
    assert counts['kusabi']==276
    assert counts['kawara']>18000
