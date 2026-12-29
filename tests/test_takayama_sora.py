import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.takayama_sora import cage, members, float_unit
from core.architecture.timber_monuments import builder
from scripts import takayama_sora_plates as plates


def fit(parts):
    for m,ends,eyes in zip(parts,[(-1.8,-1.32),(-1.8,-.82),(-1.3,-.82),(-1.3,-.32),(-.8,-.32)],
                           [(9,),(9,),(6,9,10.5),(10.5,),(6.5,10.5)]):
        for z in ends:
            for h in eyes:
                for x in (-.21,.21):
                    for dy in (-.16,.16):
                        assert np.linalg.norm(m.vertices-[x,h+dy,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in cage()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in cage()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    def tube(r,n):
        return 28*(r*r-(r-.48)**2)-n*.42*.32*.48
    key = (.66*.23+.42*.98)*.32
    assert [m.volume for m in parts]==pytest.approx([tube(1.8,1),key,tube(1.3,3),key,tube(.8,2)])


def test_parade():
    assert builder('takayama_sora') is members
    c = Counter(r for r,m in members())
    assert c['dog']==c['catch']==c['slide']==c['piston']==7
    assert c['wheel']==42 and c['kawara']==15232


def test_interlock(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',float_unit)
    path = tmp_path/'star.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def channel(ch):
        node = doc['nodes'][ch['target']['node']]
        roles = Counter(doc['nodes'][i]['name'].split('.')[1] for i in node['children'])
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        return roles,np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,3)
    (dog,p),(slide,a),(catch,q),(top,b) = map(channel,anim['channels'])
    assert dog=={'dog':1} and slide=={'slide':1} and catch=={'catch':1}
    assert top['piston']==1 and top['kawara']==2176 and not top['wheel']
    assert not (a[:,[0,2]].any() or b[:,[0,2]].any() or p[:,:2].any() or q[:,0].any())
    assert np.array_equal(q[:,1],a[:,1])
    assert np.array_equal(b[[0,96,192],1],[0,7,0])
    assert not np.any(np.diff(a[:,1])*np.diff(b[:,1]-a[:,1]))
    for key,rise,h in [(p,a[:,1],3),(q,b[:,1]-a[:,1],4)]:
        assert np.array_equal(key[[0,96,192],2],[0,0,0])
        assert rise.min()==0 and rise.max()==h
        # Tip stays inside parent wall throughout every sliding interval.
        for j in np.flatnonzero(np.diff(rise)):
            tip = .98+key[j:j+2,2]
            assert np.all((tip>0)&(tip<.48))
