from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.tokushima_shibori import members, moving, bearing, H, SITES
from core.architecture.timber_monuments import builder
from scripts import tokushima_shibori_plates as plates


def fit(parts,w):
    for i,s in enumerate((-1,1)):
        for x,y in product((-w,w),repeat=2):
            for m,ends in [(parts[i],(.45,.95)),(parts[i+2],(.43,1.13))]:
                for z in ends:
                    assert np.linalg.norm(m.vertices-[x,y,s*z],axis=1).min()<1e-8
    for m,r,h in [(parts[4],.29,.43),(parts[5],.295,.4)]:
        for z in (-h,h):
            for a in np.arange(32)*np.pi/16:
                p = [r*np.cos(a),r*np.sin(a),z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in bearing()]
    fit(parts,.19)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.19)


@pytest.mark.parametrize('w',[.16,.19,.20])
def test_stock(w):
    parts = [m for r,m in bearing(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:4])==pytest.approx(1.2*6.7+.4*(2*w)**2)
    assert .29 < .295*np.cos(np.pi/32)


def test_court():
    assert builder('tokushima_shibori') is members
    c = Counter(r for r,m in members())
    assert (c['hashira'],c['rocker'],c['bath'],c['stave'])==(54,21,42,2184)
    assert c['rice']+c['ai']+c['sky']==12096


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'light.glb'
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
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(x,z) in enumerate(SITES):
        for j,ch in enumerate(anim['channels'][3*i:3*i+3]):
            target = ch['target']
            node = doc['nodes'][target['node']]
            sampler = anim['samplers'][ch['sampler']]
            np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,8,193))
            v = data(sampler['output'])
            moved.update(node['children'])
            if j==0:
                assert target['path']=='rotation'
                np.testing.assert_allclose(np.linalg.norm(v,axis=1),1,atol=1e-7)
                a = 2*np.arctan2(v[:,2],v[:,3])
                assert max(a)==pytest.approx(.39)
                continue
            assert target['path']=='translation'
            arm = 4 if j==2 else -4
            np.testing.assert_allclose(v[:,0],x+arm*np.cos(a),atol=3e-6)
            np.testing.assert_allclose(v[:,1],H+arm*np.sin(a),atol=1e-6)
            assert np.all(v[:,2]==z)
            assert max(abs(v[:,0]-x-arm))+.06<1
            bottom = v[:,1]-4.52
            assert 0<min(bottom)<1.45<max(bottom)
            # Midpoint chord error under LINEAR interpolation stays inside socket play.
            assert max(4*(1-np.cos(np.diff(a)/2)))<.084*np.cos(np.pi/32)-.08
    assert len(moved)==12327 and moved.isdisjoint(doc['scenes'][0]['nodes'])
