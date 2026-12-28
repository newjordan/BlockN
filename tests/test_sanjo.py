import numpy as np
import pytest
from core.architecture.sanjo import crossing, screen, members


def overlap(a,b):
    return np.minimum(a[1],b[1])-np.maximum(a[0],b[0])


def locked(parts):
    pins = [m.bounds for r,m in parts if r=='peg']
    if len(pins)!=1:
        return False
    for role in ('warp','weft'):
        contacts = [overlap(pins[0],m.bounds) for r,m in parts if r==role]
        if len(contacts)!=4 or any(not np.isclose(v.min(),0) or v.max()<.069 for v in contacts):
            return False
    return True


def test_trenail():
    p = list(crossing())
    assert locked(p) and not locked(p[:-1]) and not locked(p[1:])
    p[-1][1].apply_translation([.015,0,0])
    assert not locked(p)


def tracked(parts):
    guides = [m.bounds for r,m in parts if r=='guide']
    runners = [m.bounds for r,m in parts if r=='runner']
    def guided(b):
        gaps = [overlap(g,b)[2] for g in guides if overlap(g,b)[1]>0]
        return max(gaps)<0 and np.isclose(gaps,-.001).sum()==2
    return len(runners)==8 and all(map(guided,runners))


def test_bypass():
    for t in (0,.25,.5,.75,1):
        p = list(screen(t))
        assert tracked(p)
        feet = [m.bounds for r,m in p if r=='runner' and m.bounds[0,1]<1]
        assert np.isclose(min(abs(b[:,0]).min() for b in feet),t)
        assert all(overlap(a,b).min()<1e-8 for i,a in enumerate(feet) for b in feet[:i])
    dict(p)['runner'].apply_translation([0,0,.02])
    assert not tracked(p)
    with pytest.raises(ValueError):
        list(screen(1.1))


def clear(deck,obstacles):
    return (len(deck)==144 and all(np.allclose(a.vertices[[3,7]],b.vertices[[2,6]])
            for a,b in zip(deck,deck[1:])) and not any(np.all(overlap(b,[[ -2,.9,-44],[2,3.9,-8]])>1e-7)
            for b in obstacles))


def test_procession():
    deck,obstacles = [],[]
    pins = 0
    for r,m in members():
        pins += r=='peg'
        if r=='deck':
            deck.append(m)
        elif r in ('nuki','hashira','king'):
            obstacles.append(m.bounds.copy())
    assert pins==240 and clear(deck,obstacles) and not clear(deck[1:],obstacles)
    deck[55].apply_translation([0,.12,0])
    assert not clear(deck,obstacles)
    deck[55].apply_translation([0,-.12,0])
    obstacles[-1][:,1] -= 2
    assert not clear(deck,obstacles)
