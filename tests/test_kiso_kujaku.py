import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.kiso_kujaku import axle, ray, groups, members, bridge
from core.architecture.timber_monuments import builder
from scripts import kiso_kujaku_plates as plates


def fit(parts,r):
    for m,(a,b,outer,inner) in zip(parts,[(-.16,2.1,r,0),(-.16,0,.44,r),
            (1.76,1.87,.45,r),(1.87,2.1,.29,r),(1.87,2.1,.54,.29)],strict=True):
        x,y,z = m.vertices.T
        np.testing.assert_allclose(np.unique(np.round(np.hypot(x,y),6)),[inner,outer])
        np.testing.assert_allclose(np.unique(z),[a,b],atol=1e-8)


@pytest.mark.parametrize('part,axis',list(product(range(5),range(3))))
def test_damage(part,axis):
    p = [m for _,m in axle()]
    fit(p,.18)
    p[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(p,.18)


@pytest.mark.parametrize('r',[.13,.16,.19])
def test_stock(r):
    p = [m for _,m in axle(r)]
    fit(p,r)
    assert all(m.is_volume and m.body_count==1 for m in p)
    assert sum(m.volume for m in p)==pytest.approx(18*np.sin(np.pi/18)*(
        .16*.44**2+1.76*r**2+.11*.45**2+.23*.54**2))
    _,m = next(ray(1,r))
    x,y,z = m.vertices.T
    assert np.min(np.hypot(x,y))*np.cos(np.pi/36)>r


def test_sweep():
    from collections import Counter
    count = Counter(role for role,m in bridge())
    assert (count['pile'],count['deck'],count['anchor'])==(50,360,9)
    for role,m in ray(0):
        x,y,z = m.vertices.T
        assert np.hypot(x,y).max()<6
        assert -.040001<=z.min() and z.max()<=.080001
        # No point falls below the river in the entire +/-68.6 degree sweep.
        assert np.minimum(y,0).min()-abs(x).max()>-1


def test_export(tmp_path,monkeypatch):
    assert builder('kiso_kujaku') is members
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
    assert len(anim['channels'])==135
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
        np.testing.assert_allclose(q[:,[0,1]],0)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        a = np.rad2deg(2*np.arctan2(q[:,2],q[:,3]))
        np.testing.assert_allclose(a,a[::-1],atol=1e-5)
        k = j%15-7
        assert a[0]==pytest.approx(k*9.8,abs=1e-5)
        assert a[192]==pytest.approx(k*.2,abs=1e-5)
        assert np.all(np.diff(a[:193])*k<=0)
        if k:
            assert np.argmax(abs(a-a[0])>1e-5)==int(.18*(j//15)*48)+1
    assert len(moved)==total==1215 and moved.isdisjoint(roots)
    return total
