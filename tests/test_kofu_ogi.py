import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kofu_ogi import socket, members, action, BAYS, LEAVES, STEP
from core.architecture.timber_monuments import builder
from scripts import kofu_ogi_plates as plates


def fit(parts,p):
    housing,rib,pin = parts
    for x,dy,z in product((-.105,.105),(-.04,.04),(-.027,.027)):
        for m in housing,rib:
            assert np.linalg.norm(m.vertices-[x,p+dy,z],axis=1).min()<1e-8
    assert np.allclose(pin.bounds,[[-.39,p-.04,-.027],[.39,p+.04,.027]])


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in socket()]
    fit(parts,.92)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.92)


@pytest.mark.parametrize('p',[.72,.92,1.2])
def test_stock(p):
    parts = [m for r,m in socket(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.64*.92*.16+.21*8.08*.16+.14*.08*.054)


def test_theatre():
    assert builder('kofu_ogi') is members
    c = Counter(r for r,m in members())
    assert c['seat']==760 and c['shaft']==5 and c['pin']==c['eye']==85
    assert c['sun']==5*2*25
    stream = action()
    for x in BAYS:
        edges = []
        for j in LEAVES:
            stock = [next(stream) for _ in range(22)]
            assert np.allclose(stock[0][1].bounds.mean(0)[[0,2]],[x,j*.22],atol=.08)
            edges.append([min(m.bounds[0,2] for r,m in stock),max(m.bounds[1,2] for r,m in stock)])
        assert np.all(np.array(edges)[1:,0]>np.array(edges)[:-1,1])


def test_fold(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',action)
    path = tmp_path/'fan.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==80
    for n,ch in enumerate(anim['channels']):
        i,k = divmod(n,16)
        j = k-8 if k<8 else k-7
        node = doc['nodes'][ch['target']['node']]
        assert node['translation']==[BAYS[i],4,0]
        assert len(doc['nodes'][node['children'][0]]['children'])==22
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4).astype(float)
        assert np.allclose(np.linalg.norm(q,axis=1),1)
        a = 2*np.arctan2(q[:,2],q[:,3])+j*STEP
        assert abs(a[144+72*i])<1e-7
        assert np.allclose(a[:72*i+1],j*STEP) and np.allclose(a[288+72*i:],j*STEP)
