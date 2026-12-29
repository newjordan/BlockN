import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.nikko_eto import collar, panel, groups, members, SIGNS
from core.architecture.timber_monuments import builder
from scripts import nikko_eto_plates as plates


def fit(parts,r):
    for s,m in zip((1,-1),parts):
        x,y,z = m.vertices.T
        assert (s*z>=-1e-10).all()
        np.testing.assert_allclose(np.unique(np.round(np.hypot(x,z),6)),[r+.004,.30,.36])
        np.testing.assert_allclose(np.unique(y),[0,.15,.33,.48])
    x,y,z = parts[2].vertices.T
    np.testing.assert_allclose(np.unique(np.round(np.hypot(x,z),6)),[.30,.38])
    np.testing.assert_allclose(np.unique(y),[.15,.33])


@pytest.mark.parametrize('part,axis',list(product(range(3),range(3))))
def test_damage(part,axis):
    p = [m for _,m in collar()]
    fit(p,.16)
    p[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(p,.16)


@pytest.mark.parametrize('r',[.13,.16,.19])
def test_stock(r):
    p = [m for _,m in collar(r)]
    fit(p,r)
    assert all(m.is_volume and m.body_count==1 for m in p)
    assert sum(m.volume for m in p)==pytest.approx(24*np.sin(np.pi/24)*(
        .30*.36**2+.18*.38**2-.48*(r+.004)**2))


def test_sweep():
    assert len(set(SIGNS))==12
    for i in range(12):
        for role,m in panel(i):
            x,y,z = m.vertices.T
            if role=='shaft':
                assert np.hypot(x,z).max()<.164*np.cos(np.pi/48)
            else:
                assert y.min()>=.48 and y.max()<=5.14
                assert np.hypot(x,z).max()<2.5-.55


def test_export(tmp_path,monkeypatch):
    assert builder('nikko_eto') is members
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
    assert len(anim['channels'])==12
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1)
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
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,8,385))
        a = data(s['output'])
        np.testing.assert_allclose(a[0],node[key],atol=1e-6)
        np.testing.assert_allclose(a[0],a[-1],atol=1e-6)
        return node,a
    total = 0
    for j,(pivot,stock) in enumerate(groups()):
        n,q = channel(j,'rotation')
        assert tuple(n['translation'])==pivot
        assert len(n['children'])==len(list(stock))
        total += len(n['children'])
        np.testing.assert_allclose(q[:,[0,2]],0)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        a = 2*np.arctan2(q[:,1],q[:,3])*(-1)**j
        assert np.all(np.diff(a[:193])>=0)
        np.testing.assert_allclose(a,a[::-1],atol=1e-6)
        np.testing.assert_allclose(a[160:225],np.pi,atol=1e-6)
        assert np.argmax(a>0)==int(.22*(j%6)*48)+1
    assert len(moved)==total and moved.isdisjoint(roots)
    return total
