from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.lofoten_fleet import shoe, members, P, T, R, STEP
from core.architecture.timber_monuments import builder
from scripts import lofoten_fleet_plates as plates


def fit(parts):
    sector,bearer,peg = parts
    for s in (-1,1):
        for z in (-T,T):
            for m in (sector,bearer):
                assert np.linalg.norm(m.vertices-[s*.15,0,z],axis=1).min()<1e-9
        for m,w in zip(parts,[.15,.34,.48]):
            for z in (-P,P):
                assert np.linalg.norm(m.vertices-[s*w,-.37,z],axis=1).min()<1e-9


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in shoe()]
    fit(parts)
    parts[part].apply_translation(.13*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in shoe()]
    assert all(m.is_volume for m in parts)
    z = R*np.sin(STEP*np.arange(-22,23))
    depth = np.sqrt(R**2-z*z)-.55
    blank = np.diff(z)@((depth[1:]+depth[:-1])/2)
    assert sum(m.volume for m in parts)==pytest.approx(.68*(blank+.55*14)+.28*(2*P)**2)


def test_fleet():
    assert builder('lofoten_fleet') is members
    counts = Counter(r for r,m in members())
    assert counts['sector']==counts['way']==counts['peg']==38
    assert counts['mast']==380
    assert counts['clinker']+counts['larch']+counts['gilt']==19*642+5*2*2


def test_decoded_rolling(tmp_path,monkeypatch):
    from core.architecture.lofoten_fleet import hall
    monkeypatch.setattr(plates,'members',lambda:hall(1,28))
    path = tmp_path/'ship.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    parent = doc['nodes'][anim['channels'][0]['target']['node']]
    sectors = [doc['nodes'][i] for i in parent['children'] if '.sector.' in doc['nodes'][i]['name']]
    assert len(sectors)==2
    spin,move = [read(s['output']).reshape(257,-1) for s in anim['samplers']]
    assert np.allclose(2*np.arcsin(spin[:,0]),10*STEP*np.sin(np.arange(257)*np.pi/128))
    for node in sectors:
        pos = doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']
        v = read(pos).reshape(-1,3)+node['matrix'][12:15]
        assert abs(abs(v[:,0].mean())-1.6)<1e-6
        for (x,_,_,w),(_,h,d) in zip(spin,move):
            y,z = v[:,1:].T
            floor = h+(1-2*x*x)*y-2*x*w*z
            i = floor.argmin()
            assert floor[i]==pytest.approx(1,abs=1e-6)
            # No slip: active vertex stays fixed on its chord station.
            station = round(np.arcsin(z[i]/R)/STEP)
            assert d+2*x*w*y[i]+(1-2*x*x)*z[i]==pytest.approx(station*2*R*np.sin(STEP/2),abs=1e-6)
