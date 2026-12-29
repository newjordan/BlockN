import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.sendai_uma import saddle, groups, members, SITES, THROW, HIPS
from core.architecture.timber_monuments import builder
from scripts import sendai_uma_plates as plates


def fit(parts,w):
    expected = [([.52,1.725,.4],[0,-1.275,0]),([.52,.45,.4],[0,0,0]),
                ([.68,w,w],[0,0,0]),([.13,.13,.18],[0,0,-.58])]
    for m,(half,c) in zip(parts,expected,strict=True):
        np.testing.assert_allclose(m.bounds,c+np.outer([-1,1],half),atol=1e-8)


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_shift(part,axis):
    parts = [m for _,m in saddle()]
    fit(parts,.075)
    parts[part].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.075)


@pytest.mark.parametrize('w',[.06,.075,.1])
def test_stock(w):
    parts = [m for _,m in saddle(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:3])==pytest.approx(1.04*3.45*.8+.32*(2*w)**2)
    assert parts[0].volume==pytest.approx(1.04*2.55*.8+.4*(.44*.9-4*w*w))


def test_rig(tmp_path,monkeypatch):
    assert builder('sendai_uma') is members
    def moving():
        for p,stock in groups():
            for role,m in stock:
                yield role,m.apply_translation(p)
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==63
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):
        bay,i = divmod(j,7)
        idx = c['target']['node']
        node = doc['nodes'][idx]
        assert (idx in roots)==(i<3)
        moved.update(node['children'])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,8,385))
        q = data(s['output'])
        field = c['target']['path']
        np.testing.assert_allclose(q[0],node[field],atol=1e-6)
        np.testing.assert_allclose(q[0],q[-1],atol=1e-6)
        if i<2:
            assert field=='rotation'
            np.testing.assert_allclose(node['translation'],np.array(SITES[bay])+[(2*i-1)*1.15,0,0])
            np.testing.assert_allclose(q[:,:2],0)
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
            if not i:
                first = q
            else:
                np.testing.assert_array_equal(q,first)
        elif i==2:
            assert field=='translation'
            body = node
            moved.difference_update(node['children'][-4:])
            a = np.unwrap(2*np.arctan2(first[:,2].astype(float),first[:,3]))
            assert a[-1]-a[0]==pytest.approx(8*np.pi)
            delta = q-SITES[bay]
            np.testing.assert_allclose(delta,THROW*np.column_stack((np.cos(a),np.sin(a),0*a)),atol=4e-6)
            assert THROW*(1-np.cos(np.abs(np.diff(a)).max()/2))+4e-6 < .105*np.cos(np.pi/36)-.1
            assert q[:,1].min()>np.hypot(2.1,.24)
        else:
            assert idx==body['children'][i-7]
            np.testing.assert_allclose(node['translation'],HIPS[i-3])
            np.testing.assert_allclose(2*np.arctan2(q[:,2],q[:,3]),.58*np.sin(a+(i-3)*np.pi/2),atol=2e-6)
    assert len(moved)==9*sum(len(list(stock)) for _,stock in list(groups())[:7])
    assert moved.isdisjoint(roots)
    return len(moved)
