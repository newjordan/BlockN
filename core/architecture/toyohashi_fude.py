"""Toyohashi Fude — imagined brush guild around a suspended-heart pagoda.
Two comb houses. Meshing tines are axially staggered; motion prescribed.
Metres, Y up. Not a reconstruction of historical brush machinery.
"""
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place
from .gojunoto import members as pagoda
from .kigumi import block, sori, tokyo, wedged_bent
from .mino import sleeve

H = 1.65
WINGS = (-28,28)


def stock(web=.05):
    """Split hinoki pillow with two sliding I-section hardwood dogs."""
    def across(profile,width):
        m = extrude_profile(profile,width)
        m.vertices[:] = m.vertices[:,[2,0,1]]
        return m
    bore = [(.205*np.sin(t),.205*np.cos(t)) for t in np.linspace(0,np.pi,25)]
    notch = [(0,-web),(.13,-web),(.13,-.13),(.22,-.13),
             (.22,.13),(.13,.13),(.13,web),(0,web)]
    edge = [(a,b+.45) for a,b in notch]+[(0,.69),(.36,.69)]
    for s,name in ((1,'bonnet'),(-1,'pillow')):
        profile = bore+[(y,-z) for y,z in edge]+edge[::-1]
        yield name,across([(s*y,z) for y,z in profile],.5)
        key = notch[1:-1]+[(-y,z) for y,z in notch[-2:0:-1]]
        yield 'dog',across([(y,z+s*.45) for y,z in key],.78)


def rotor(sign):
    yield 'arbor',block(-1.63,1.63,-.11,.11,-.11,.11)
    for s in (-1,1):
        yield 'journal',sleeve(.56,.11,.2,True).apply_translation([1.3*s,0,0])
    yield 'barrel',sleeve(1.96,.11,.58,True)
    # Match the 48-gon flats exactly; opposite ranks offset by half a pitch.
    for k in range(12):
        t = (4*k+.5)*np.pi/24
        c,s = np.cos(t),np.sin(t)
        for j in range(12):
            x = (j-5.5)*.16+sign*.04
            tooth = block(x-.024,x+.024,.58*np.cos(np.pi/48),.90,-.032,.032)
            tooth.vertices[:,1:] = tooth.vertices[:,1:]@[[c,s],[-s,c]]
            yield 'tine' if k else 'gilt',tooth


def pivots():
    for wing in WINGS:
        for dx in range(-10,11,4):
            for row in (-3,3):
                for sign in (-1,1):
                    yield sign,np.array([wing+dx,H,row+sign*.78]),np.array([sign,0,0])


def stroke(time,index):
    return 2*np.pi*(time/2+.064*np.sin(np.pi*time+index//2*np.pi/6))


def moving():
    for sign,p,_ in pivots():
        for r,m in rotor(sign):
            yield r,m.apply_translation(p)


def hall():
    for j in range(100):
        yield 'board',block(-15+.3*j,-14.7+.3*j,-.24,0,-9,9)
    for x in range(-14,15,4):
        yield from place(wedged_bent(7,0,0,9),x,0,1)
        for s in (-1,1):
            yield from tokyo(x,9,7*s,s)
            yield 'queen',block(x-.16,x+.16,8.61,14,3*s-.16,3*s+.16)
        yield 'collar',block(x-.17,x+.17,14,14.32,-4,4)
    for s in (-1,1):
        for y,z in ((9.64,7),(14.32,3)):
            yield 'plate',block(-14.25,14.25,y,y+.3,z*s-.18,z*s+.18)
        for x in range(-12,13,4):
            for j in range(15):
                a = x+(j-7)*.23
                yield 'bamboo',block(a-.08,a+.08,5,8.5,s*7-.08,s*7+.08)
                tip = block(a-.08,a+.08,4+.014*(j-7)**2,5,s*7-.08,s*7+.08)
                # Leave a fine flat at the writing end.
                mask = tip.vertices[:,1]<5
                tip.vertices[mask,0] = a+.12*(tip.vertices[mask,0]-a)
                yield 'ink' if j%3 else 'ivory',tip
        for y in (4.94,8.5):
            yield 'gilt',block(-14,14,y,y+.14,s*7-.1,s*7+.1)
        for j in range(100):
            x = -.14*50+j*.14
            yield 'renji',block(s*14-.06,s*14+.06,3,8.35,x,x+.06)
    yield from sori(16,9,6,3.9,9.48,12)
    yield from sori(16,5,4.96,4.6,14.2,12)
    yield 'ridge',block(-11.1,11.1,18.8,19.35,-.25,.25)


def members():
    yield 'court',block(-46,46,-.9,-.24,-14,14)
    for r,m in pagoda():
        yield r,m.apply_translation([0,-.24,0])
    for x in WINGS:
        yield from place(hall(),x,0)
    for _,p,_ in pivots():
        for s in (-1,1):
            q = p+[s*1.3,0,0]
            for r,m in stock():
                yield r,m.apply_translation(q)
            yield 'stile',block(-.25,.25,-H,-.36,-.69,.69).apply_translation(q)
    yield from moving()
