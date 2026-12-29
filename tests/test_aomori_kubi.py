import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.aomori_kubi import standard, head, moving, members, SITES
from core.architecture.timber_monuments import builder
from scripts import aomori_kubi_plates as plates


def fit(parts,t):
    pillow,post,tie,*keys = parts
    np.testing.assert_allclose(pillow.bounds,[[-.45]*3,[.45]*3])
    np.testing.assert_allclose(post.bounds,[[-.45,-3,-.45],[.45,-.45,.45]])
    np.testing.assert_allclose(tie.bounds,[[-.22,-2,-3],[.22,-1.4,3]])
    mouth = post.vertices[np.isclose(abs(post.vertices[:,0]),.22)]
    assert set(map(tuple,mouth))>=set(product([-.22,.22],[-2,-1.4],[-.45,.45]))
    for s,m in zip((-1,1),keys):
        x,y,z = m.vertices.T
        np.testing.assert_allclose(abs(x),.11)
        np.testing.assert_allclose(abs(y+1.7),.57)
        np.testing.assert_allclose(np.sort(z*s)[:4],.45)
        mask = z*s>.55
        np.testing.assert_allclose(z[mask]*s,.74+t*(y[mask]+1.7))
        a,b,c = tie.vertices.T
        slot = np.isclose(abs(a),.11)&(s*c>.5)&(s*c<1)
        assert slot.sum()==4
        np.testing.assert_allclose(c[slot]*s,.74+t*(b[slot]+1.7))


@pytest.mark.parametrize('i,axis',list(product(range(5),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in standard()]
    fit(parts,.1)
    parts[i].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.1)


@pytest.mark.parametrize('t',[.06,.1,.14])
def test_stock(t):
    parts = [m for _,m in standard(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[1].volume==pytest.approx(.9**2*2.55-.44*.6*.9)
    assert parts[2].volume==pytest.approx(.44*.6*6-2*.22*.6*.29)
    assert parts[3].volume==pytest.approx(.22*1.14*.29)
    # Circumradius of axle below sleeve apothem for every relative angle.
    sleeve = next(head(0))[1]
    assert np.linalg.norm(sleeve.vertices[:,1:],axis=1).min()*np.cos(np.pi/48)>.21
    assert sleeve.bounds[1,0]<2.4-.45


def test_bows(tmp_path,monkeypatch):
    assert builder('aomori_kubi') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==9
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,p in enumerate(SITES):
        c = anim['channels'][j]
        idx = c['target']['node']
        assert idx in roots and c['target']['path']=='rotation'
        np.testing.assert_allclose(nodes[idx]['translation'],p)
        children = nodes[idx]['children']
        assert len(children)==687 and 'sleeve' in nodes[children[0]]['name']
        moved.update(children)
        sampler = anim['samplers'][c['sampler']]
        t = np.arange(481)/60
        np.testing.assert_allclose(data(sampler['input']).ravel(),t)
        q = data(sampler['output'])
        assert q.shape==(481,4) and not q[:,1:3].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        a = 2*np.arctan2(q[:,0],q[:,3])
        np.testing.assert_allclose(a,-.33*np.sin(np.pi*t/4)**2*(1+np.cos(np.pi*(t-j/4))),atol=1e-7)
        assert abs(a[-1])<1e-10 and a.min()<-.35
    assert len(moved)==6183 and moved.isdisjoint(roots)
