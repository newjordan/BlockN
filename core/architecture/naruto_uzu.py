"""Naruto Uzu — imagined tidal signal observatory, metres Y up."""
from math import pi, cos, sin
from trimesh.transformations import rotation_matrix
from core.architectural_geometry import extrude_profile
from .kigumi import block, sori, wedged_bent, tokyo
from .woolhall import cut_stock
from .mino import sleeve
from .bonsho import rod

SITES = range(-40,41,8)


def cheeks():
    arc = [(.35*cos(i*pi/24),.35*sin(i*pi/24)) for i in range(25)]
    for s in (-1,1):
        m = extrude_profile([*arc,(-.8,0),(-.8,.85),(.8,.85),(.8,0)],.8)
        m.vertices[:] = m.vertices[:,[1,2,0]]
        yield ('east' if s==1 else 'west'),m.apply_transform(rotation_matrix((1-s)*pi/2,[0,1,0]))


def spindle():
    yield 'axle',cut_stock([-.2,.2],[-6.2,-.4,.4,.66,.84,3],[-.2,-.09,.09,.2],
                           lambda i,j,k:not(j==3 and k==1))
    for role,h,w,r in [('bush',0,.8,.344),('thrust',.53,.26,.62)]:
        m = sleeve(w,.2,r,True)
        m.vertices[:] = m.vertices[:,[2,0,1]]
        yield role,m.apply_translation([0,h,0])
    yield 'lock',cut_stock([-.61,-.2,.2,.61],[.66,.84],[-.09,.09],lambda *p:True)


def motion():
    for x in SITES:
        for role,m in spindle():
            yield role,m.apply_translation([x,5.6,-8])
        for i in range(4):
            turn = rotation_matrix(i*pi/2,[0,1,0])
            for h in (-.6,2):
                yield 'sweep',block(.2,3,h,h+.2,-.1,.1).apply_transform(turn).apply_translation([x,0,-8])
            for j in range(8):
                a = 1.4+j*.2
                yield 'paddle',block(a,a+.198,-.4,2,-.075,.21).apply_transform(turn).apply_translation([x,0,-8])
        yield 'arrow',block(.2,2.35,7.6,7.8,-.09,.09).apply_translation([x,0,-8])
        for j in range(10):
            a = -.2-j*.18
            yield 'silk',block(a-.18,a,7.43-.04*j,7.97+.04*j,-.055,.055).apply_translation([x,0,-8])
        yield 'gold',rod((x,8.6,-8),(x,8.99,-8),.33)


def beacon(levels):
    for i in range(levels):
        r = levels+3-i
        foot = 6+6*i
        head = foot+5
        for z in range(-r,r+1,2):
            yield from wedged_bent(r,z,foot,head)
            for s in (-1,1):
                x = r*s
                yield from tokyo(x,head,z,1 if z>=0 else -1)
                if z<r:
                    for j in range(8):
                        a = z+.2+j*.2
                        yield 'renji',block(x-.05,x+.05,foot+.16,head-.94,a,a+.06)
        for s in (-1,1):
            x = r*s
            yield 'keta',block(x-.21,x+.21,head+.64,head+.82,-r-1,r+1)
            z = s*r
            for j in range(-3*r,3*r+1):
                if i or abs(j)>4:
                    yield 'rail',block(j/3-.05,j/3+.05,foot,foot+1.14,z-.09,z+.09)
            for j in range(1-r,r,2):
                yield 'lamp',rod((j,head-1.71,z),(j,head-.65,z),.31)
            for side in (-1,1):
                a,b = sorted([side*(0 if i else 1.5),side*r])
                yield 'rail',block(a,b,foot+1.14,foot+1.28,z-.12,z+.12)
        top = i==levels-1
        yield from sori(r+2,r+2,r+1.86 if top else 3,4 if top else 1.2,head+.2,14)
        if not top:
            for j in range(-4*r,4*r):
                yield 'board',block(j/4,j/4+.25,head+.82,head+1,-r,r)
    yield 'spire',rod((0,head,0),(0,head+9,0),.23)
    for j in range(9):
        yield 'gold',rod((0,head+4.5+j*.42,0),(0,head+4.64+j*.42,0),.98-.08*j)


def members():
    yield 'sea',block(-54,54,-1,0,-42,25)
    for j in range(8):
        for i in range(108):
            a = j*pi/4+i*.06
            r = 2+.13*i
            yield 'foam',rod((r*cos(a),.06,-25+r*sin(a)),((r+.13)*cos(a+.06),.06,-25+(r+.13)*sin(a+.06)),.072)
    for x in range(-44,45,4):
        for z in range(-4,21,4):
            yield 'pile',block(x-.3,x+.3,0,5.2,z-.3,z+.3)
        yield 'joist',block(x-.3,x+.3,5.2,5.8,-4.5,20.5)
    for j in range(-180,180):
        yield 'board',block(j/4,j/4+.25,5.8,6,-4.5,20.5)
    for x in SITES:
        for role,m in cheeks():
            yield role,m.apply_translation([x,5.6,-8])
        for s in (-1,1):
            a = x+s*.64
            yield 'arm',block(a-.21,a+.21,4.8,5.2,-9,1)
            yield 'brace',rod((a,4.8,-5),(x,2,-4),.17)
    # Tide dial, reading desks and paired kneeling mats.
    yield 'dial',rod((0,6,9),(0,6.7,9),3)
    for j in range(48):
        t = rotation_matrix(j*pi/24,[0,1,0])
        yield 'gold',block(2 if j%4==0 else 2.6,2.92,6.7,6.76,-.06,.06).apply_transform(t).apply_translation([0,0,9])
    yield 'arrow',block(-.1,.1,6.76,6.9,8,11.7)
    for s in (-1,1):
        for z in range(3,16,3):
            x = s*5
            yield 'desk',block(x-.6,x+.6,6.54,6.7,z-1.32,z+1.32)
            for d in (-1,1):
                yield 'rail',block(x-.5,x+.5,6,6.54,z+d-.1,z+d+.1)
                yield 'mat',block(s*6.6-.76,s*6.6+.76,6,6.1,z+d*.68-.62,z+d*.68+.62)
                yield 'paper',block(x-.4,x+.4,6.7,6.72,z+d*.6-.45,z+d*.6+.45)
    for x in (-31,0,31):
        for role,m in beacon(3 if x else 6):
            yield role,m.apply_translation([x,0,9])
    yield from motion()
