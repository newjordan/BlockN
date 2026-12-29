import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hida_shishi import BAYS, action, toggle, members, place
from core.architecture.timber_monuments import builder
from scripts import hida_shishi_plates as plates


def fit(parts,p):
    left,right,link,*keys = parts
    for socket,key,c in zip((left,right),keys,(p,3.2-p)):
        for dx,y,z in product((-.07,.07),(-.07,.07),(-.11,.11)):
            for m in (socket,link):
                assert np.linalg.norm(m.vertices-[c+dx,y,z],axis=1).min()<1e-8
        assert np.allclose(key.bounds,[[c-.07,-.07,-.34],[c+.07,.07,.34]])


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in toggle()]
    fit(parts,.85)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.85)


@pytest.mark.parametrize('p',[.68,.85,1.02])
def test_stock(p):
    parts = [m for r,m in toggle(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*.83*.68*.5+.86*.36*.22+2*.14**2*.18)


def test_tribune():
    assert builder('hida_shishi') is members
    c = Counter(r for r,m in members())
    assert c['tread']==306 and c['seat']==680 and c['tusk']==28
    assert c['jaw']==7 and c['link']==14 and c['kawara']==23328


def test_roar(tmp_path,monkeypatch):
    def rig():
        for z in BAYS:
            yield from place(action(),0,z)
    monkeypatch.setattr(plates,'members',rig)
    path = tmp_path/'roar.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==28
    def data(ch):
        sampler = anim['samplers'][ch['sampler']]
        acc = doc['accessors'][sampler['output']]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1).astype(float)
    def angle(q):
        assert np.allclose(np.linalg.norm(q,axis=1),1)
        return 2*np.arctan2(q[:,2],q[:,3])
    for i,z in enumerate(BAYS):
        jaw,slider,link,foot = map(data,anim['channels'][4*i:4*i+4])
        assert np.array_equal(slider,foot) and np.all(foot[:,2]==z)
        a,b = angle(jaw),angle(link)+np.arccos(.75)
        assert a.min()==pytest.approx(-.5) and not a[:48*i].any()
        assert np.max(abs(2.4*np.cos(a)-3.2*np.cos(b)))<1e-6
        assert np.max(abs(6+2.4*np.sin(a)-foot[:,1]-3.2*np.sin(b)))<1e-6
