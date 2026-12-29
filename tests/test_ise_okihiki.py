from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.ise_okihiki import members, moving, stock, starts, SEATS
from core.architecture.timber_monuments import builder
from scripts import ise_okihiki_plates as plates


def fit(parts,draft):
    for j,z in enumerate(SEATS):
        for y,e in ((.32,.48),(.72,.38)):
            for m,xs,edges in [(parts[0],(-1.44,-.96),(-e,e)),(parts[1],(.96,1.44),(-e,e)),
                               (parts[2+j*2],(-1.65,1.65),(-e,None)),(parts[3+j*2],(-1.94,1.94),(None,e))]:
                for x in xs:
                    for t in edges:
                        p = [x,y,z+(.18+x*draft if t is None else t)]
                        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(8))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.025)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.025)


@pytest.mark.parametrize('draft',[.01,.025,.05])
def test_stock(draft):
    parts = [m for r,m in stock(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    blank = .36*(8+2*9.5+10)/2
    assert sum(m.volume for m in parts)==pytest.approx(.96*(blank-3*.4*.86)+3*.4*(3.3*.61+3.88*.25))


def test_procession():
    assert builder('ise_okihiki') is members
    c = Counter(r for r,m in members())
    assert c['drive']==c['bolster']==36 and c['runner']==24
    assert c['hinoki']==12 and c['way']==1020 and c['shide']==768 and c['fork']==6


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'sled.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(265,-1)
    moved = set()
    for i,(ch,(x,z)) in enumerate(zip(anim['channels'],starts(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        assert ch['target']['path']=='translation' and len(node['children'])==41
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,11,265))
        delta = data(sampler['output'])
        assert not delta[:,:2].any()
        d = delta[:,2]
        assert d[0]==0 and d[-1]==15 and np.all(np.diff(d)>=0)
        pulling = np.diff(d)>0
        assert np.count_nonzero(pulling[1:] & ~pulling[:-1])+int(pulling[0])==5
        if i%4:
            assert np.min(z+d-previous)>13.04
        previous = z+d
    assert len(moved)==492
