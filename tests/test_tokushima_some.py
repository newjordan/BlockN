from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.tokushima_some import members, motion, trestle, SITES, LOW
from core.architecture.timber_monuments import builder
from scripts import tokushima_some_plates as plates


def fit(parts,t):
    post,rail,left,right,low,high = parts
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,h,z in product((-.15,.15),(.32,.68),(-.48,.48)):
        has(post,[x,h,z])
        assert rail.bounds[0,2]<z<rail.bounds[1,2]
    for s,key in [(-1,left),(1,right)]:
        for m,levels in [(rail,(.32,.68)),(key,(.12,.98))]:
            for x,h in product((-.08,.08),levels):
                for d in (.48,.66+t*(h-.5)):
                    has(m,[x,h,s*d])
    for h,bearing in [(LOW,low),(LOW+12,high)]:
        for x,y,z in product((-.28,.28),(-.36,.36),(-.36,.36)):
            for m in (post,bearing):
                has(m,[x,h+y,z])


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in trestle(60)]
    fit(parts,.12)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.12)


@pytest.mark.parametrize('t',[.05,.12,.18])
def test_stock(t):
    parts = [m for r,m in trestle(60,t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    extra = .16*(.5*.18+t*.86*.05)
    stock = .56*(.96*14.25-2*.72**2)+.3*.36*(3.2-.96)+2*extra
    assert sum(m.volume for m in parts[:4])==pytest.approx(stock)


def test_guild():
    assert builder('tokushima_some') is members
    c = Counter(r for r,m in members())
    assert (c['journal'],c['wedge'],c['vat'],c['link'],c['tooth'])==(54,54,24,5440,1920)
    assert c['kawara']>15000


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',motion)
    path = tmp_path/'guild.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==1026
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(281,-1).astype(float)
    tracks = {}
    for ch in anim['channels']:
        sampler = anim['samplers'][ch['sampler']]
        np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,14,281))
        tracks.setdefault(ch['target']['node'],{})[ch['target']['path']] = data(sampler['output'])
    it = iter(tracks.items())
    moved = set()
    for x,z,n in SITES:
        starts,ends = [],[]
        for j in range(-2,2*n+20):
            idx,t = next(it)
            parent = doc['nodes'][idx]
            children = doc['nodes'][parent['children'][0]]['children']
            moved.update(children)
            q = t['rotation']
            np.testing.assert_allclose(q[0],parent['rotation'],atol=1e-7)
            if j<0:
                np.testing.assert_allclose(np.unwrap(np.arctan2(q[:,0],q[:,3]))*2,
                                           np.linspace(0,(2*n+20)*np.pi/10,281),atol=2e-7)
                continue
            assert len(children)==56
            p = t['translation'][:,1:]
            s,c = q[:,0],q[:,3]
            v = .1*t['scale'][:,1,None]*np.column_stack([c*c-s*s,2*c*s])
            starts.append(p-v)
            ends.append(p+v)
            np.testing.assert_allclose(p[0],p[-1],atol=1e-6)
        np.testing.assert_allclose(ends,np.roll(starts,-1,axis=0),atol=2e-6,rtol=0)
    assert len(moved)==340*56+6*345
