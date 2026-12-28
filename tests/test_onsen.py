import numpy as np
from core.architecture.onsen import bath, conduit, block, members, BAYS


def test_gravity_bed():
    leaves = [m for r,m in conduit() if r=='bed' and m.centroid[0]>0]
    def continuous():
        end = [-16,5.12]
        for m in leaves:
            v = m.vertices
            a,b = m.bounds[:,2]
            if not np.allclose(end,[a,v[v[:,2]==a,1].max()]):
                return False
            nxt = v[v[:,2]==b,1].max()
            if nxt>=end[1]:
                return False
            end = [b,nxt]
        return end[0]==16
    assert continuous()
    leaves.pop(1)
    assert not continuous()


def test_drop_paths_and_slot_damage():
    stock = [(r,m.bounds) for r,m in members()]
    def open_drops():
        lo,hi = np.array([b for _,b in stock]).transpose(1,0,2)
        for x in (-6.65,6.65):
            for z in BAYS:
                mask = (lo[:,0]<x+.079)&(hi[:,0]>x-.079)&(lo[:,2]<z+.099)&(hi[:,2]>z-.099)
                if np.any(mask & (hi[:,1]>1.071)&(lo[:,1]<4.6-.04*z)):
                    return False
                if not np.any(mask & np.isclose(hi[:,1],1.07)):
                    return False
        return True
    assert open_drops()
    stock.append(('plug',block(6.57,6.73,3.9,4,11.9,12.1).bounds))
    assert not open_drops()


def test_submerged_entry():
    steps = [m.bounds for r,m in bath() if r=='tread']
    def walkable():
        heights = [1.2]+[b[1] for a,b in steps]+[.16]
        return np.allclose(np.diff(heights),-.26)
    assert walkable()
    steps.pop(1)
    assert not walkable()


def test_bevel_bearings():
    stock = list(conduit())
    seats = [m for r,m in stock if r=='packer']
    def supported():
        for r,m in stock:
            if r!='saddle':
                continue
            z = m.centroid[2]
            pads = [p for p in seats if abs(p.centroid[2]-z)<.1]
            if len(pads)!=2:
                return False
            for p in pads:
                v = p.vertices
                assert np.isclose(v[:,1]+.04*v[:,2],4.2).sum()==4
        return True
    assert supported()
    seats.pop(4)
    assert not supported()
