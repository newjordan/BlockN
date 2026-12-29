import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.matsuyama_toki import mast, members, action, signal, tower
from core.architecture.timber_monuments import builder
from scripts import matsuyama_toki_plates as plates


def fit(parts,p):
    top,heel,*pins = parts
    for pin,y,x in zip(pins,(28-p,28+p),(.2,-.2)):
        assert np.allclose(pin.bounds,[[-.6,y-.1,-.1],[.6,y+.1,.1]])
        for m in top,heel:
            for point in product([x],[y-.1,y+.1],[-.1,.1]):
                assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in mast()]
    fit(parts,.85)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.85)


@pytest.mark.parametrize('p',[.65,.85,1.2])
def test_stock(p):
    parts = [m for r,m in mast(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(39*1.2**2)


def test_sweep():
    assert builder('matsuyama_toki') is members
    counts = Counter()
    for r,m in tower():
        counts[r]+=1
        if r not in ('topmast','heel','drift'):
            assert m.bounds[1,1]<20.6 or m.bounds[0,1]>=39
    assert counts['seat']==22 and counts['kawara']==6912
    for r,m in signal():
        a,b = m.bounds
        assert 30.6<a[1]<b[1]<39
        assert max(*a[[0,2]],*-b[[0,2]])>=.65-1e-9


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',action)
    path = tmp_path/'relay.glb'
    plates.build(path)
    check(path)

def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==5
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==520
        assert ch['target']['path']=='translation'
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(1153,3)
        assert not q[:,[0,2]].any()
        y = q[:,1]
        k = i*72
        assert y[0]==y[k]==y[-1]==0 and y.min()==-10
        assert np.all(np.diff(y[k:k+49])<0)
        assert np.all(y[k+48:k+193]==-10)
        assert np.all(np.diff(y[k+192:k+769])>0)
