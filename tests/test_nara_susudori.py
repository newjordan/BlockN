from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.nara_susudori import stock, members, moving, rocker, pivots
from core.architecture.timber_monuments import builder
from scripts import nara_susudori_plates as plates


def fit(parts,rake):
    fork,tongue,peg,pillow = parts
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m,w in [(fork,.32),(tongue,.14),(peg,.51)]:
        for x,z,h in product((-w,w),(-.06,.06),(2.74,2.86)):
            has(m,[x,h+rake*x,z])
    for x,z in product((-.32,.32),(-.36,.36)):
        for m in (tongue,pillow):
            has(m,[x,3.24,z])
        for m in (fork,tongue):
            has(m,[x,3.06,z])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.08)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('rake',[-.12,.08,.16])
def test_stock(rake):
    parts = [m for r,m in stock(rake)]
    fit(parts,rake)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:3])==pytest.approx(.64*.72*3.24+.12**2*.38)


def test_cloister():
    assert builder('nara_susudori') is members
    c = Counter(r for r,m in members())
    assert (c['peg'],c['fork'],c['wick'],c['arbor'],c['clay']+c['soot'])==(56,56,140,28,588)
    assert c['kawara']>14000


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'ink.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==28
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    # Actual outer polygon edges in YZ, intersected by the vertical wick ray.
    edges = []
    for r,m in rocker():
        if r in ('soot','clay'):
            x,y,z = m.vertices.T
            mask = (x>0)&(np.hypot(y,z)>1.55)
            edges.append(np.sort(np.arctan2(z[mask],-y[mask])))
    edges = np.array(edges)
    np.testing.assert_allclose(edges[:-1,1],edges[1:,0])
    for i,(ch,(_,p,axis)) in enumerate(zip(anim['channels'],pivots(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        np.testing.assert_allclose(node['translation'],p)
        assert ch['target']['path']=='rotation' and len(node['children'])==28
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        a = .42*np.sin(time*np.pi/4)*(-1)**i
        np.testing.assert_allclose(q[:,:3],np.outer(np.sin(a/2),axis),atol=1e-7)
        np.testing.assert_allclose(q[:,3],np.cos(a/2))
        theta = 2*np.arctan2(q[:,:3]@axis,q[:,3])
        offset = abs(theta[:,None]-edges.mean(1)).min(1)
        assert max(offset)<=.030001
        gap = p[1]-1.58/np.cos(offset)-1.69
        assert gap.min()>.329 and gap.max()<=.330001
    assert len(moved)==784
