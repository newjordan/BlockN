import numpy as np
from core.architecture import osaka
from core.architecture.timber_monuments import builder


def test_grillage():
    assert builder('osaka') is osaka.members
    parts = list(osaka.grillage())
    beds = [m for r,m in parts if r=='bed']
    ties = [m for r,m in parts if r=='cross']

    def fits():
        for bed in beds:
            for tie in ties:
                corners = [(x,6.7,z) for x in tie.bounds[:,0] for z in bed.bounds[:,2]]
                for m in (bed,tie):
                    if not all(np.any(np.linalg.norm(m.vertices-p,axis=1)<1e-7) for p in corners):
                        return False
        return len(ties)==len(beds)==9
    assert fits()
    ties[2].apply_translation([.03,0,0])
    assert not fits()
    ties.pop(2)
    assert not fits()


def test_watch_bearings():
    parts = list(osaka.watch(3))
    boards = [m.bounds for r,m in parts if r=='board' and m.bounds[1,1]==7]
    ties = [m.bounds for r,m in parts if r=='cross']

    def carried():
        return all(sum(np.isclose(t[1,1],b[0,1]) and t[0,2]<=b[0,2]<b[1,2]<=t[1,2]
                       for t in ties)==9 for b in boards)
    assert len(boards)==40 and carried()
    ties.pop()
    assert not carried()


def test_tiger_mounts():
    cats = [m for r,m in osaka.frieze() if r=='tiger']

    def mounted():
        return all(np.isclose(np.max(abs(m.vertices[:,::2])-[5,4],axis=1).min(),.22)
                   and 25.26<m.bounds[0,1]<m.bounds[1,1]<26.52 for m in cats)
    assert len(cats)==8 and mounted()
    cats[0].apply_translation([0,0,-.1])
    assert not mounted()
