from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.uji_chakai import stock, members, moving, runner, pivots
from core.architecture.timber_monuments import builder
from scripts import uji_chakai_plates as plates


def fit(parts,draft):
    table,shaft,key = parts[:3]
    for x,z in product((-.14,.14),(-.07,.07)):
        for m in (table,shaft):
            assert np.linalg.norm(m.vertices-[x,.71,z],axis=1).min()<1e-8
        for m,u in ((shaft,x),(key,np.sign(x)*.66)):
            for h in (.55+draft*u,.71):
                assert np.linalg.norm(m.vertices-[u,h,z],axis=1).min()<1e-8
    for m,y in zip(parts[3:6],[1.1,.98,1.36],strict=True):
        np.testing.assert_allclose(m.bounds.mean(0)[[0,2]],0,atol=1e-8)
        assert m.bounds[0,1]==pytest.approx(y)


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.04)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.04)


@pytest.mark.parametrize('draft',[.02,.04,.09])
def test_stock(draft):
    parts = [m for r,m in stock(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    total = 2.7**2*.27+.28**2*.37+.42**2*.12+(1.32-.28)*.14*.16
    assert sum(m.volume for m in parts[:3])==pytest.approx(total)


def test_tournament():
    assert builder('uji_chakai') is members
    c = Counter(r for r,m in members())
    assert c['runner']==c['table']==c['cotter']==104
    assert c['step']==80 and c['leaf']==1664 and c['kawara']>12000


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'tea.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==104
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(ch,(p,axis)) in enumerate(zip(anim['channels'],pivots(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        np.testing.assert_allclose(node['translation'],p)
        assert ch['target']['path']=='rotation' and len(node['children'])==34
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        theta = np.unwrap(2*np.arctan2(q[:,:3]@axis,q[:,3]))
        np.testing.assert_allclose(theta,2*np.pi*time*(2+i%3)/8,atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
    assert len(moved)==3536
    pin = dict(stock())['pin']
    wheel = dict(runner())['runner']
    assert np.linalg.norm(pin.vertices[:,[0,2]],axis=1).max()<np.linalg.norm(wheel.vertices[:,[0,2]],axis=1).min()*np.cos(np.pi/48)
