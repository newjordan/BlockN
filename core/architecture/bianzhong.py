"""Nine music terraces. Y up, metres; approach from negative Z."""
import trimesh
from core.architectural_geometry import extrude_profile
from .bonsho import crown, rod
from .garan import place
from .kigumi import block
from .taiko import drum
from .xuankong import gallery


def chime(i):
    """Closed crown, open flared mouth, lenticular plan. Strap bears on girder."""
    r = .37-.018*i
    h = 1.96-.114*i
    profile = [(0,h),(.64*r,h),(.75*r,.86*h),(.92*r,.12*h),(r,0),
               (r-.038,0),(.92*r-.038,.12*h),(.75*r-.038,.86*h),
               (.64*r-.038,h-.055),(0,h-.055)]
    bell = trimesh.creation.revolve(profile[::-1], sections=24)
    bell.vertices[:] = bell.vertices[:,[0,2,1]]*[1,1,-.72]+[0,3.18-h,0]
    yield 'bronze',bell
    yield 'neck',block(-.08,.08,3.18,3.33,-.08,.08)
    yield 'yoke',block(-.07,.07,3.33,3.4,-.21,.21)
    for a in (-.21,.144):
        yield 'strap',block(-.07,.07,3.4,3.96,a,a+.066)
    yield 'capstrap',block(-.07,.07,3.96,4.03,-.21,.21)


def rank():
    yield from place(crown(),0,0,scale=.36)
    for turn in (0,2):
        head = extrude_profile([(4.14,3.60),(4.48,3.48),(4.93,3.52),(4.86,3.62),
                                (4.57,3.65),(4.99,3.75),(4.92,3.96),(4.66,3.96),
                                (4.49,4.16),(4.2,4.42),(4.29,4.11),(4.14,3.96)],.288)
        yield from place([('dragon',head),('eye',rod([4.39,3.93,-.17],[4.39,3.93,-.144],.06))],0,0,turn)
    for i in range(9):
        yield from place(chime(i),.74*(i-4),0)


def pavilion():
    for role,m in gallery():
        if role in ('altar','stupa','panel','lattice','silk','rail','baluster'):
            continue
        yield role,m
    yield from place(drum(),0,-5)
    for s in (-1,1):
        yield from place(rank(),5.6*s,-6.9,1-s)
        a,b = sorted((2*s,12*s))
        yield 'rail',block(a,b,1,1.14,-13.84,-13.66)
        for i in range(25):
            x = a+.2+.4*i
            yield 'baluster',block(x-.06,x+.06,0,1,-13.8,-13.7)


def members():
    for row in range(3):
        h,z = 5*(row+1),22*row
        for a in range(-39,39,3):
            yield 'bank',block(a,a+3,0,h-.4,z-14,z)
        for x in (-27,0,27):
            for role,m in pavilion():
                yield role,m.apply_translation([x,h,z])
            for j in range(25):
                a = z-22+.32*j
                yield 'tread',block(x-2,x+2,0,h-5+.2*(j+1),a,a+.32)
        for x in (-13.5,13.5):
            yield 'landing',block(x-1.5,x+1.5,h-.4,h,z-14,z)
