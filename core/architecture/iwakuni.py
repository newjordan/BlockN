"""Iwakuni ceremonial crossing study: hooked arch bundles and twin toll gates."""
import numpy as np
from core.architectural_geometry import extrude_profile
from . import kintai, sanmon
from .garan import place
from .kigumi import block


def bundle(rise):
    """Break joints halfway between transoms, directly inside the iron bands."""
    grid = np.arange(-18,19,1.5)
    levels = rise*np.maximum(0,1-(grid/16.5)**2)
    for j in range(4):
        bottom = -1.5+.22*j
        seams = [-18,*np.arange(-12.75+j*1.5,13,9),18]

        def end(u):
            # Bottom to top; a return step resists longitudinal pull-out.
            if abs(u)==18:
                return [(u,bottom),(u,bottom+.22)]
            return [(u+x,bottom+y) for x,y in [(.5,0),(.5,.14),(0,.14),
                                               (0,.08),(-.5,.08),(-.5,.22)]]

        for i,(a,b) in enumerate(zip(seams,seams[1:])):
            stations = grid[(grid>a)&(grid<b)]
            outline = ([(x,bottom) for x in stations]+end(b)+
                       [(x,bottom+.22) for x in stations[::-1]]+end(a)[::-1])
            solid = extrude_profile([(x,y+np.interp(x,grid,levels)) for x,y in outline],.36)
            for z in kintai.RIBS:
                yield ('hook' if i%2 else 'heel'),solid.copy().apply_translation([0,0,z])


def lodge():
    yield from sanmon.members()
    for side in (-1,1):
        c = side*10
        for i in range(20):
            u = c-2+i*.2
            yield 'floor',block(u,u+.2,0,.2,-4.6,4.6)
        # Side partitions, leaving a central door towards the processional aisle.
        for face in (-1,1):
            x = c+face*1.95
            for i in range(46):
                z = -4.6+i*.2
                if face==-side and 18<=i<28:
                    continue
                yield 'panel',block(x-.05,x+.05,.2,2.1,z,z+.2)
                yield 'slat',block(x-.04,x+.04,2.1,5.1,z+.06,z+.14)
            yield 'header',block(x-.1,x+.1,5.1,5.36,-4.6,4.6)
        for z in (-3,3):
            yield 'counter',block(c-1.9,c+1.9,1,1.14,z-.45,z+.45)
            for dx in (-1.6,1.6):
                yield 'leg',block(c+dx-.1,c+dx+.1,.2,1,z-.36,z+.36)


def members():
    for role,m in kintai.members():
        if role not in ('leaf','lamina'):
            yield role,m
    for x in range(-72,73,36):
        yield from place(bundle(1.5 if abs(x)==72 else 4.6),x,0)
    for sign in (-1,1):
        x = sign*103
        yield from place(lodge(),x,0,1,1.2)
        # Timber landings span from the end pier to the bank.
        for j in range(-9,10):
            yield 'bank',block(x-11,x+11,-7,-.32,j*2-1,j*2+1)
        for z in range(-18,19,2):
            yield "bearer",block(sign*91-1,sign*91+1,-.78,-.32,z-.16,z+.16)
        for j in range(104):
            u = sign*(90.125+j*.25)
            yield 'landing',block(u-.125,u+.125,-.32,0,-19,19)
