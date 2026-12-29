import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.himeji_taiko import shoe, groups, members, beater
from core.architecture.timber_monuments import builder
from scripts import himeji_taiko_plates as plates


def fit(parts,w):
    sleeper,tenon,pin = parts
    for m,y,z in [(sleeper,(-1,-.55),.43),(tenon,(-.91,-.32),.32)]:
        np.testing.assert_allclose(m.bounds,[[-.18,y[0],-z],[.18,y[1],z]])
        x,h,d = m.vertices.T
        mask = (abs(h+.75)<.13)&(abs(x)<.17)
        np.testing.assert_allclose(abs(h[mask]-.09*d[mask]+.75),w)
    x,h,d = pin.vertices.T
    np.testing.assert_allclose(abs(x),w)
    np.testing.assert_allclose(abs(d),.54)
    np.testing.assert_allclose(abs(h-.09*d+.75),w)


@pytest.mark.parametrize('part,axis',list(product(range(3),range(3))))
def test_damage(part,axis):
    p = [m for _,m in shoe()]
    fit(p,.05)
    p[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(p,.05)


@pytest.mark.parametrize('w',[.04,.05,.07])
def test_stock(w):
    p = [m for _,m in shoe(w)]
    fit(p,w)
    assert all(m.is_volume and m.body_count==1 for m in p)
    assert sum(m.volume for m in p)==pytest.approx(.36*(.45*.86+.23*.64)+.22*4*w*w)


def test_export(tmp_path,monkeypatch):
    assert builder('himeji_taiko') is members
    def moving():
        for pivot,stock in groups():
            for role,m in stock:
                yield role,m.apply_translation(pivot)
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==27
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
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,4,193))
        a = data(s['output'])
        np.testing.assert_allclose(a[0],node[key],atol=1e-6)
        np.testing.assert_allclose(a[0],a[-1],atol=1e-6)
        return node,a
    y,z = dict(beater())['hammer'].vertices[:,1:].T
    for j in range(9):
        drum,pos = channel(3*j,'translation')
        assert len(drum['children'])==148
        assert pos[:,2].max()==pytest.approx(.08)
        hits = []
        for k in (1,2):
            n,q = channel(3*j+k,'rotation')
            assert len(n['children'])==9
            a = 2*np.arctan2(q[:,0],q[:,3])
            front = n['translation'][2]+(np.outer(np.sin(a),y)+np.outer(np.cos(a),z)).max(1)
            gap = pos[:,2]-1.6-front
            assert gap.min()>-1e-6 and gap.max()>2
            hits.extend(np.flatnonzero(abs(gap[:-1])<1e-6))
        assert sorted(hits)==list(range(4*j%24,192,24))
    assert len(moved)==1494 and moved.isdisjoint(roots)
