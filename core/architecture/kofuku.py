"""Paired octagonal worship halls with folded, pinned hip rafters. Y up, metres."""
from math import pi
import trimesh
from .garan import gallery, place
from .kasuga import lantern
from .kigumi import block, _W
from .nanendo import truss
from .yumedono import sector, drum

COURSES = ((1,15.9,15.6),(4,13.35,13.25),(7,11,10.9),(10,9.5,9.4),
           (11.8,8.97,8.67),(14,8.82,None))


def pitch(h,k):
    """Soffit ordinate at the two ends of a stock length in this pitch."""
    return h+(k-h)*(1-_W)


def hip():
    """One cheek of the folded hip. A vertical oak key pierces both tables."""
    def cut(a,b,lo,hi,u=.94,v=1):
        m = sector(a,b,lo,hi,u,v)
        m.vertices[:,1] += 11+(m.vertices[:,2]+7)*.5
        return m
    for name,a,b in [('head',7,7.9),('tail',9.1,10)]:
        yield name,cut(a,b,0,.22)
    for name,y in [('upper',.11),('lower',0)]:
        for a,b in [(7.9,8.42),(8.58,9.1)]:
            yield name,cut(a,b,y,y+.11)
        for u,v in [(.94,.957),(.983,1)]:
            yield name,cut(8.42,8.58,y,y+.11,u,v)
    yield 'peg',cut(8.42,8.58,-.17,.22,.957,.983)


def roof():
    for (a,h,base),(b,k,_) in zip(COURSES,COURSES[1:]):
        m = sector(a,a+.15,base,h)
        m.vertices[:,1] += (m.vertices[:,1]>base)*(k-h)*.15*(1-_W)/(b-a)
        yield 'seat',m
        for i in range(40):
            u = i/20-1
            if 1<i<38:
                m = sector(a,b,0,.22,u+.012,u+.038)
                m.vertices[:,1] += pitch(h,k)
                yield 'taruki',m
            for j in range(4):
                m = sector(a+(b-a)*j/4,a+(b-a)*(j+1)/4,.22,.36,u,u+.05)
                m.vertices[:,1] += h+(k-h)*(j+1-_W)/4
                yield 'kawara',m
        for side in (-1,1):
            if a==7:
                for role,m in hip():
                    if side<0:
                        m.apply_scale([-1,1,1])
                    yield role,m
            else:
                m = sector(a,b,0,.22,*sorted((side*.94,side)))
                m.vertices[:,1] += pitch(h,k)
                yield 'sumi',m
            m = sector(a,b,.36,.62,*sorted((side*.965,side)))
            m.vertices[:,1] += pitch(h,k)
            yield 'ridge',m
    yield 'fascia',sector(14,14.16,8.61,9.18)


def screen():
    for h in (1.5,2.1,4.6,5):
        yield 'gold',sector(2.2,2.4,h,h+.1)
    for a,b in ((1.6,2.1),(2.2,4.6),(4.7,5)):
        yield 'lacquer',sector(2.2,2.28,a,b)
        for j in range(-8,9):
            yield 'gold' if j%4==0 else 'renji',sector(2.28,2.39,a,b,j/9-.025,j/9+.025)


def bay(i,door):
    yield from truss()
    yield from roof()
    yield 'ishi',sector(.5,12.5,0,.6)
    for j in range(48):
        yield 'board',sector(.5+j*.25,.75+j*.25,.6,.7)
    if i not in (0,door):
        yield from screen()
        yield 'paper',block(-2.4,2.4,.7,5.35,-10,-9.94)
        for j in range(-11,12):
            yield 'renji',block(j*.2-.03,j*.2+.03,.7,5.35,-10.1,-10)
        for j in range(12):
            yield 'rail',block(-2.4,2.4,.8+j*.4,.87+j*.4,-10.16,-10.1)
    for s in (-1,1):
        yield 'plaster',block(*sorted((s*2.8,s*4.04)),.7,5.35,-10,-9.86)


def hall(door):
    for i in range(8):
        rot = trimesh.transformations.rotation_matrix(i*pi/4,[0,1,0])
        for role,m in bay(i,door):
            yield role,m.apply_transform(rot)
    for j in range(5):
        yield 'step',block(-2.4,2.4,0,.7-.14*j,-12.95-.45*j,-12.5-.45*j)
    yield 'core',drum(.5,0,.7)
    yield 'altar',drum(2.5,.7,1.5)
    for j in range(8):
        yield 'gold',drum(1.43-j*.14,1.5+j*.19,1.69+j*.19)
    yield 'crown',drum(1,15.6,16.52)
    for j in range(9):
        y = 16.52+j*.44
        yield 'gold',drum(1.12-.11*j,y,y+.2)
        yield 'spire',drum(.18,y+.2,y+.44)
    yield 'gold',trimesh.creation.icosphere(2,.54).apply_translation([0,21.02,0])


def members():
    for x,door in [(-28.5,6),(28.5,2)]:
        yield from place(hall(door),x,0)
    yield 'ishi',block(-16,16,0,.26,-2,2)
    for role,m in gallery(-16,16):
        if role not in ('plaster','sill'):
            yield role,m.apply_translation([0,.48,0])
    for x in range(-14,16,4):
        for z in (-.96,.96):
            for role,m in place(lantern(),x,z):
                yield role,m.apply_translation([0,.48,0])
