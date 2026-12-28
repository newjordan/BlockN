"""Mountain fire watch. Twin balanced signal booms, pivot centres local origin."""
import math
import trimesh
from . import renritsu as fort
from .kigumi import block, sori
from .uto import bored


def bed():
    yield 'pin', trimesh.creation.cylinder(radius=.25,height=1.4,sections=64)
    for z in (-1,1):
        a,b = z-.3,z+.3
        yield 'socket',block(-.88,.88,-5,-.25,a,b)
        yield 'heel',block(-.25,.25,-.25,.25,a,b)
        yield 'bonnet',block(-.25,.25,.25,.65,a,b)
        for x in (-.565,.565):
            horn = bored(-.15,.15,-.49,.18,x-.315,x+.315,0)
            horn.vertices[:] = horn.vertices[:,[2,1,0]]*[1,2,-2]+[0,.73,z]
            yield 'horn',horn
            yield 'lock',block(x-.49,x+.49,.65,.81,z-.08,z+.08)


def boom():
    # Flat chord seats on opposite faces of the revolving collar.
    collar = trimesh.creation.annulus(.25,.56,.64,sections=64)
    collar.vertices[:,1] = collar.vertices[:,1].clip(-.5,.5)
    yield 'collar',collar
    yield 'spar',block(-.21,.21,.5,10,-.22,.22)
    yield 'tail',block(-.21,.21,-3,-.5,-.22,.22)
    for y in (7,9.7):
        yield 'yard',block(-2,2,y,y+.14,-.38,-.22)
    for i in range(17):
        x = (i-8)*.22
        for j in range(12):
            y = 7.14+j*2.56/12
            sun = x*x+(y+.1067-8.42)**2 < .91**2
            yield 'sun' if sun else 'silk',block(x-.11,x+.11,y,y+2.56/12,-.32,-.30)


def rotor():
    stock = list(boom())
    moment = sum(m.volume*m.center_mass[1] for _,m in stock)
    # Stone four times as dense as the idealized timber and banner stock.
    half = moment/(2*4*1.3*.9*3.45)
    yield from stock
    # Solve thickness for zero first moment in the plane of swing.
    yield 'ballast',block(-.65,.65,-3.9,-3,-half,half)


def signal(angle):
    if not -60 <= angle <= 60:
        raise ValueError('Outside signal arc')
    yield from bed()
    turn = trimesh.transformations.rotation_matrix(math.radians(angle),[0,0,1])
    for role,m in rotor():
        yield role,m.apply_transform(turn)


def lookout(side,levels,angle):
    top = 7+4*levels
    for role,m in fort.turret(side,side<0,levels):
        if role=='kawara':
            break
        if role=='joist' and m.bounds[1,1]>top-.13 and abs(m.centroid[0]-side*3.5)<1.5:
            continue
        if m.bounds[1,1] <= top-.119:
            yield role,m
    for i in range(40):
        z = -6.2+.31*i
        spans = [(-6.2,6.2)]
        if 12<=i<28:
            spans = [(-6.2,side*3.5-1.5),(side*3.5+1.5,6.2)]
        for a,b in spans:
            yield 'board',block(a,b,top-.12,top,z,z+.31)
    yield from fort.placed(fort.dai.stair(top-4,(-1)**(levels-1)),side*3.5,0)
    for s in (-1,1):
        c = s*6
        for i in range(-19,20):
            u = i*.3
            yield 'pale',block(u-.06,u+.06,top,top+1,c-.06,c+.06)
            yield 'pale',block(c-.06,c+.06,top,top+1,u-.06,u+.06)
        yield 'guard',block(-6.12,6.12,top+1,top+1.18,c-.12,c+.12)
        yield 'guard',block(c-.12,c+.12,top+1,top+1.18,-5.88,5.88)
        for x in (-5,5):
            yield 'post',block(x-.2,x+.2,top,top+3.4,c-.2,c+.2)
        yield 'lintel',block(-6,6,top+3.4,top+3.7,c-.2,c+.2)
        for role,m in sori(6.8,1.46,1.42,1.15,top+3.7,6):
            yield role,m.apply_translation([0,0,c])
    for role,m in signal(angle):
        yield role,m.apply_translation([0,top+5,0])


def members():
    yield from fort.main_keep()
    yield from fort.placed(lookout(1,5,-36),42,0)
    yield from fort.placed(lookout(-1,4,18),0,38)
    yield from fort.placed(fort.watari(25.6,2),10.2,0)
    yield from fort.placed(fort.watari(23.6,2),0,8.2,True)
    for i in range(16):
        w = 13+.52*i
        y = -1.15*(i+1)
        yield 'spur',block(-w,42+w,y,y+1.15,-w,w)
        yield 'spur',block(-w,w,y,y+1.15,w,38+w)
