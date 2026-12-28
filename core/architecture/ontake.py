"""Ontake pilgrimage stair, Kiso. Six roofed traverses to a summit kondō, metres Y up."""
from core.architectural_geometry import extrude_profile
from . import kondo
from .garan import place, slope as inclined
from .kigumi import block


def slope(role,a,b,c,d,grade,offset,depth):
    return inclined(role,a,b,c,d,lambda x,z: grade(x,z)+offset,depth)


def seat():
    """Drive one long butterfly spline laterally through both saws and tread."""
    neck = [(-.035,0),(-.06,-.08),(.06,-.08),(.035,0)]
    for z in (-1.35,1.35):
        tooth = [(-.18,0),*neck,(.18,0),(.18,-.24),(-.18,-.42)]
        yield 'tooth',extrude_profile(tooth,.26).apply_translation([0,0,z])
    yield 'step',extrude_profile([(-.18,0),(-.035,0),(-.055,.064),(.055,.064),
                                  (.035,0),(.18,0),(.18,.12),(-.18,.12)],3.6)
    yield 'spline',extrude_profile([*neck,(.055,.064),(-.055,.064)],3.6)


def flight():
    unit = list(seat())
    for i in range(60):
        for role,m in unit:
            yield role,m.copy().apply_translation([.36*i-10.62,.18*i+.06,0])
    def grade(x,z):
        return 5.4+.5*x
    for s in (-1,1):
        z = s*1.35
        yield slope('saw',-10.8,10.8,z-.13,z+.13,grade,-.68,.41)
        z = s*1.71
        for h in (.52,1.07):
            yield slope('rail',-10.8,10.8,z-.06,z+.06,grade,h,.1)
        for i in range(60):
            x = .36*i-10.62
            h = .18*(i+1)
            yield 'picket',block(x-.034,x+.034,h,h+1,z-.034,z+.034)
    for i in range(7):
        x = -10.8+3.6*i
        h = grade(x,0)
        yield slope('capbeam',x-.18,x+.18,-2.14,2.14,grade,-1.04,.36)
        for s in (-1,1):
            z = 1.91*s
            yield 'pad',block(x-.42,x+.42,-9,-8.6,z-.42,z+.42)
            yield 'pile',block(x-.16,x+.16,-8.6,h-1.04,z-.16,z+.16)
            yield 'post',block(x-.11,x+.11,h-.68,h+3.15,z-.11,z+.11)
            if i<6:
                for j in range(3):
                    m = block(x+.16,x+3.44,-8+j*2.8,-7.8+j*2.8,z-.1,z+.1)
                    m.vertices[:,1] += (m.vertices[:,0]-x-.16)*.73
                    yield 'brace',m
        yield 'tie',block(x-.14,x+.14,h+3.15,h+3.39,-2.2,2.2)
        yield 'king',block(x-.12,x+.12,h+3.39,h+4.4,-.12,.12)
    def roof(x,z):
        return grade(x,z)+4.4-.47*abs(z)
    for i in range(96):
        x = -10.8+.225*i
        for s in (-1,1):
            yield slope('rafter',x+.06,x+.165,min(0,s*2.4),max(0,s*2.4),roof,0,.14)
            for j in range(10):
                a,b = sorted((s*.24*j,s*.24*(j+1)))
                yield slope('kawara',x,x+.225,a,b,roof,.14,.09)
    yield slope('ridge',-10.8,10.8,-.12,.12,grade,4.63,.21)


def turntable(y):
    yield "ishi",block(10.8,15,-21,y-20,-2,7)
    for i in range(36):
        z = -2+i*.25
        yield 'landing',block(10.8,15,y-.14,y,z,z+.25)
    for x in (11.4,13,14.6):
        yield 'joist',block(x-.15,x+.15,y-.48,y-.14,-2,7)
        for z in (-1.6,2.5,6.6):
            yield 'pier',block(x-.15,x+.15,y-20,y-.48,z-.15,z+.15)
    for i in range(31):
        z = -2+i*.3
        yield 'newel',block(14.81,14.95,y,y+1,z-.06,z+.06)
    yield 'rail',block(14.78,14.98,y+1,y+1.14,-2.1,7.1)


def members():
    for k in range(6):
        for role,m in place(flight(),0,5*k,2*(k%2)):
            yield role,m.apply_translation([0,10.8*k,0])
        for j in range(12):
            x = -10.8+j*1.8
            yield 'ishi',block(x,x+1.8,-21,10.8*k-9,5*k-2.5,5*k+2.5)
    for k in range(7):
        # On the west side rotate the crossing about its midpoint.
        z = (k-1)*5
        yield from place(turntable(10.8*k),0,z+(5 if k%2==0 else 0),2 if k%2==0 else 0)
    yield 'threshold',block(-15,-10.8,64.55,64.8,32,32.5)
    yield 'ishi',block(-29,4,-21,63.6,32.5,58.1)
    for role,m in kondo.members():
        if role!='approach':
            yield role,m.apply_translation([-12.9,63.6,45.3])
