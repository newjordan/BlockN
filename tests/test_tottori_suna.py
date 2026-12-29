import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tottori_suna import crown, members, bay, pendulum, BAYS
from core.architecture.timber_monuments import builder
from scripts import tottori_suna_plates as plates


def fit(parts,t):
    leg,arm,key = parts
    for s,z in product([-1,1],[2,2.8]):
        for m in leg,arm:
            for y in (24,25):
                assert np.linalg.norm(m.vertices-[s*.4,y,z],axis=1).min()<1e-8
        for m,d in ((leg,z),(key,2.4+(z-2.4)*2.625)):
            for y in (25,25.4-t*(d-2.4)):
                assert np.linalg.norm(m.vertices-[s*.17,y,d],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in crown()]
    fit(parts,.13)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.13)


@pytest.mark.parametrize('t',[.08,.13,.22])
def test_stock(t):
    parts = [m for r,m in crown(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(23.5*1.4**2+2.8*1.4+.8**3+1.3*.34*.4)


def test_orbit():
    assert builder('tottori_suna') is members
    counts = Counter(r for r,m in bay())
    assert counts['seat']==400 and counts['kawara']==1408 and counts['tusk']==3
    for role,m in pendulum():
        x,y,z = m.vertices.T
        # Leg inner radius as a function of elevation; convex envelope suffices.
        assert (np.hypot(x,z)<1.7+(24-y)*6.6/23.5).all()
        assert y.min()>=.31-1e-9
        if role=='needle':
            assert np.allclose(m.bounds.mean(0)[[0,2]],[5,0])


def test_motion(tmp_path,monkeypatch):
    from core.architecture.tottori_suna import place
    monkeypatch.setattr(plates,'members',lambda: (item for x in BAYS for item in place(pendulum(),x,0)))
    path = tmp_path/'suna.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==len(BAYS)
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==291
        assert node['translation']==[BAYS[i],23,0]
        assert ch['target']['path']=='rotation' and ch['sampler']==i
        for name,width in [('input',1),('output',4)]:
            acc = doc['accessors'][anim['samplers'][i][name]]
            view = doc['bufferViews'][acc['bufferView']]
            q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(1153,width)
            if width==1:
                assert np.allclose(q[:,0],np.arange(1153)/24)
        assert not q[:,[0,2]].any() and np.allclose(np.linalg.norm(q,axis=1),1)
        phase = np.unwrap(np.arctan2(q[:,1],q[:,3]).astype(float))
        assert np.allclose(phase,np.linspace(0,(-1)**i*(4+i)*np.pi,1153),atol=1e-6)
