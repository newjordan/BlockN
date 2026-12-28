from collections import defaultdict
import numpy as np
import pytest

from core.architecture.yumedono import members, frame


def test_hidden_frame_damage():
    stock = defaultdict(list)
    for role,m in frame():
        stock[role].append(m.bounds)
    for load,seat,n in [('hashira','shoe',1),('ring','capital hijiki',2),
                        ('eaveplate','hijiki',2),('chord','ring',2),('strut','chord',1),
                        ('brace','chord',1),('purlin','strut',2),('hammer','purlin',1),
                        ('lantern','hammer',2),('outrigger','eaveplate',1)]:
        def supported(parts):
            return all(sum(abs(a[1]-d[1])<1e-7 and
                           np.all((np.minimum(b,d)-np.maximum(a,c))[::2]>.02)
                           for c,d in parts)>=n for a,b in stock[load])
        bases = [m for key in seat.split() for m in stock[key]]
        assert supported(bases),load
        assert any(not supported(bases[:i]+bases[i+1:]) for i in range(len(bases))),seat


@pytest.fixture(scope='module')
def shell():
    stock = defaultdict(list)
    for role,m in members():
        stock[role].append(m)
    return stock


def test_octagon_closure(shell):
    assert len(shell['hashira'])==32 and len(shell['kusabi'])==64
    for role,count in [('ring',2),('purlin',3),('eaveplate',1),('lantern',1)]:
        for i in range(count):
            pieces = shell[role][i::count]
            def closed(parts):
                vertices = np.vstack([m.vertices for m in parts]).round(6)
                return np.all(np.unique(vertices,axis=0,return_counts=True)[1]==2)
            assert len(pieces)==8 and closed(pieces)
            assert not closed(pieces[1:])


def test_tile_coverage(shell):
    # Integrate the actual projected top triangles of the eight roof fans.
    def area(parts):
        tris = np.concatenate([m.triangles for m in parts])
        normals = np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
        return normals[:,1].clip(min=0).sum()/2
    expected = 8*np.tan(np.pi/8)*(14**2-1)
    tiles = shell['kawara']
    assert len(tiles)==6688 and area(tiles)==pytest.approx(expected)
    assert area(tiles[1:])<expected-.01
