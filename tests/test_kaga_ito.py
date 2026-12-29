import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.kaga_ito import yoke, BAYS, Z, moving, members
from core.architecture.timber_monuments import builder
from scripts import kaga_ito_plates as plates


def fit(parts,w):
    stile,comb,blade = parts
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,j,k in product((-1,1),repeat=3):
        for h in (.1,.26):
            at(stile,[i*.36,j*h,k*.16])
            at(comb,[i*.36,j*h,k*.16])
            at(comb,[.46+i*.1,j*h,k*w])
        at(blade,[.46+i*.1,j*.56,k*w])


@pytest.mark.parametrize('part,axis',list(product(range(3),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in yoke()]
    fit(parts,.09)
    parts[part].apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.09)


@pytest.mark.parametrize('w',[.06,.09,.12])
def test_stock(w):
    parts = [m for _,m in yoke(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        .72**2*1.4+.8*.52+.39*.32**2+.2*2*w*(1.12-.32))


def test_export(tmp_path,monkeypatch):
    assert builder('kaga_ito') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==54
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    def channel(i,key):
        c = anim['channels'][i]
        assert c['target']['path']==key
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,8,193))
        a = data(s['output'])
        np.testing.assert_allclose(a[0],node[key],atol=1e-6)
        np.testing.assert_allclose(a[0],a[-1],atol=1e-6)
        return node,a
    for j,x in enumerate(BAYS):
        boat,t = channel(9*j,'translation')
        assert len(boat['children'])==2
        u = t[:,0]-3.7
        np.testing.assert_allclose([u.min(),u.max()],[-3.7,3.7])
        heights = []
        for k in range(4):
            n,q = channel(9*j+1+2*k,'rotation')
            m,s = channel(9*j+2+2*k,'scale')
            assert n is m and len(n['children'])==16
            side = 2*(k%2)-1
            assert n['translation']==[x,3.5,Z+side*5]
            angle = 2*np.arctan2(q[:,0],q[:,3])
            np.testing.assert_allclose(s[:,2]*np.cos(angle),1,atol=2e-7)
            heights.append(side*5*s[:,2]*np.sin(angle))
        a,b,c,d = heights
        np.testing.assert_allclose([a,a,a],[b,-c,-d],atol=1e-6)
        np.testing.assert_allclose([a.min(),a.max()],[-1,1],atol=1e-6)
        assert np.all(abs(a[abs(u)<3.62])>.99)
    assert len(moved)==396 and moved.isdisjoint(roots)
