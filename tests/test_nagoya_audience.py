from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.nagoya_audience import bay, jamb, members
from core.architecture.timber_monuments import builder
from scripts.nagoya_audience_plates import build


def check(parts,f):
    for i,s in enumerate((-1,1)):
        post = parts[i]
        assert np.allclose(post.bounds,[[3*s-.2,.4,-.2],[3*s+.2,6,.2]])
        for x,y,z in product((2.8,2.95),(.86,1,5,5.14),(-.1,.1)):
            corner = [s*x,y,z]
            for m in (post,parts[2+int(y>3)]):
                assert np.linalg.norm(m.vertices-corner,axis=1).min()<1e-8
        a = -1.38+2.76*f if i==0 else 1.38
        b = s*.09
        group = parts[4+i*26:30+i*26]
        for m,(lo,hi) in zip(group,[(1.04,1.14),(4.86,4.95)]):
            assert np.allclose(m.bounds,[[a-1.42,lo,b-.045],[a+1.42,hi,b+.045]])
        for m in group:
            assert np.all(m.bounds[0]>=[-2.800001,1.039999,b-.050001])
            assert np.all(m.bounds[1]<=[2.800001,4.950001,b+.050001])
        for m,y in zip(parts[2:4],(1.04,4.96)):
            for z in (b-.05,b+.05):
                assert np.linalg.norm(m.vertices-[2.8,y,z],axis=1).min()<1e-8


def assembly(f):
    return [jamb().apply_translation([x,0,0]) for x in (-3,3)]+[m for _,m in bay(f)]


@pytest.mark.parametrize('f',np.linspace(0,1,17))
def test_slide(f):
    parts = assembly(f)
    check(parts,f)
    assert all(m.is_volume for m in parts)
    assert parts[0].volume==pytest.approx(.16*5.6-4*.15*.14*.2)
    assert parts[2].volume==pytest.approx(5.6*(.36*.3-2*.1*.06)+.3*.14*.2)


@pytest.mark.parametrize('i,k',list(product([0,1,2,3,4,5,30,31],range(3))))
def test_damage(i,k):
    parts = assembly(.5)
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(parts,.5)


def test_export(tmp_path):
    assert builder('nagoya_audience') is members
    path = tmp_path/'audience.glb'
    build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    counts = Counter(n['name'].split('.')[1] for n in doc['nodes'] if 'mesh' in n)
    assert counts['ridge']==5 and counts['azure']==960 and counts['jamb']==100
    assert counts['shikii']==counts['kamoi']==80 and counts['shoe']==160
    anim, = doc['animations']
    assert len(anim['channels'])==80
    for channel in anim['channels']:
        node = doc['nodes'][channel['target']['node']]
        assert len(node['children'])==26
        sampler = anim['samplers'][channel['sampler']]
        ac = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][ac['bufferView']]
        travel = np.frombuffer(raw,'<f4',291,end+8+view['byteOffset']).reshape(97,3)
        assert np.allclose(travel[:,0],1.38*(1-np.cos(np.arange(97)*np.pi/48)))
        assert not travel[:,1:].any()
