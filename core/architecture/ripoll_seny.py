"""Ripoll Seny — imagined Catalan bell casting rotunda. Metres, Y up."""
from math import pi, tan
import numpy as np
import trimesh
from .woolhall import block, cut_stock
from .huanghe import turn

T = tan(pi/24)


def sling(draft=.09):
    """Twin pendants under a king post, locked against the tie soffit.

    Opposite insertion directions; both keys have a level bearing face.
    Coordinates relative to the underside of the tie at midspan.
    """
    if not .04 <= draft <= .16:
        raise ValueError('cotter draft')
    x = [-.46,-.21,.21,.46]
    z = [-.76,-.63,-.52,-.32,-.21,.21,.32,.52,.63,.76]
    yield 'tie',cut_stock(x,[0,.88],[ -13,*z,13],lambda i,j,k:not(i==1 and k in (2,3,4,6,7,8)))
    king = cut_stock(x,[-.61,-.28,0,.88,10],z,
                     lambda i,j,k:j==3 or (i==1 and k in (1,2,3,5,6,7)
                                            and not(j==1 and k in (2,6))))
    for m in [king,*(cut_stock([-.74,*x,.74],[-.28,0],[a,a+.2],lambda *_:True)
                     for a in (-.52,.32))]:
        u,v,w = m.vertices.T
        mask = v==-.28
        v[mask] += np.sign(w[mask])*draft*u[mask]
        yield ('king' if m is king else 'cotter'),m


def strip(role,a,b,y,h,r,R,pitch=0):
    m = block(a,b,y,y+h,r,R)
    x,v,z = m.vertices.T
    x *= T*z
    v += pitch*(z-r)
    return role,m


def bell(scale):
    # Closed bronze section: return along the inside of the sound bow.
    section = [(0,2.4),(.64,2.31),(.83,2),(.92,1.25),(1.17,.47),
               (1.46,.16),(1.46,0),(1.19,0),(.98,.4),(.76,1.25),(.64,2),(.47,2.12),(0,2.16)]
    m = trimesh.creation.revolve(np.array(section[::-1])*scale,sections=36)
    m.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    yield 'bronze',m.apply_translation((0,10-2.4*scale,27))
    yield 'rod',block(-.08,.08,10-2.6*scale,10-2.16*scale,26.92,27.08)
    yield 'clapper',trimesh.creation.icosphere(subdivisions=1,radius=.22*scale).apply_translation((0,10-2.6*scale,27))
    yield strip('yoke',-1,1,10,.54,26.66,27.34)
    for s in (-1,1):
        yield strip('hanger',min(s,s*.92),max(s,s*.92),10.54,1.46,26.81,27.19)


def frame():
    for role,m in sling():
        yield role,m.apply_translation((0,12,21))
    for s in (-1,1):
        r = 21+12*s
        yield 'pad',block(-.61,.61,0,.9,r-.61,r+.61)
        yield 'oak',block(-.39,.39,.9,12,r-.39,r+.39)
        for y,Y,start,end in [(7,12,11.4,7),(13.55,17.44,.95,6)]:
            m = block(-.2,.2,y,Y,-.21,.21)
            m.vertices[:,2] += 21+s*(start+(end-start)*(m.vertices[:,1]-y)/(Y-y))
            yield 'brace',m
        a,b = sorted((21+s*.76,21+s*13))
        m = block(-.29,.29,22,22.44,a,b)
        m.vertices[:,1] -= abs(m.vertices[:,2]-21)*.7
        yield 'rafter',m
    yield 'head',block(-.46,.46,22,22.44,20.24,21.76)


def roof(r,n,y,pitch,width):
    for j in range(n):
        a = r+j*.5
        b = a+.5
        h = y+j*.5*pitch
        yield strip('purlin',-1,1,h,.16,a,b,pitch)
        for i in range(width):
            u = 2*i/width-1
            yield strip(('clay','rust','clay','ochre')[(i*3+j)%4],u,u+2/width,h+.16,.1,a,b,pitch)


def bay(i):
    yield strip('yard',-1,1,-.65, .65, .1,38)
    yield from roof(9,24,14.04,.7,14)
    yield from roof(21,28,22.44,-.7,22)
    yield strip('ridge',-1,1,22.7,.25,20.8,21.2)
    # Open louvred smoke drum and two-stage cowl above the casting pit.
    yield 'spine',block(-.24,.24,12.88,31,8.52,9)
    for y in (16,21,26,30.6):
        yield strip('belt',-1,1,y,.4,8.04,8.52)
    for j in range(24):
        yield strip('louvre',-1,1,16.6+j*.55,.14,8.65,9.28,-.48)
    yield from roof(3,14,37,-1,6)
    yield 'spire',block(-.13,.13,37,40,2.7,3)
    yield from roof(.25,7,44.125,-1.5,3)
    if i%4:
        yield from bell(1+(i%4)*.23)
        for j in range(30):
            u = j/15-1
            yield strip('board' if j%3 else 'oak',u,u+1/15,0,6,33.4,33.56)
            yield strip('glass',u,u+.055,6,4,33.4,33.48)
            yield strip('oak',u+.055,u+1/15,6,4,33.4,33.58)
        for y in (5.7,10):
            yield strip('belt',-1,1,y,.3,33.38,33.74)
    for s in (-1,1):
        x = s*4.2
        yield "jamb",block(x-.16,x+.16,0,12.2,33.56,33.94)
    yield strip("lintel",-1,1,12.2,.42,33.4,34)
    for j in range(5):
        yield strip('shade',-1,1,10.44+j*.39,.12,33.4,34,-.41)
    for j in range(12):
        yield strip('brick',-1,1,j*.44,.43,5,6.4-j*.07)
    yield strip('melt',-1,1,4.9,.1,.1,5)


def members():
    for i in range(24):
        yield from turn(frame(),i*pi/12)
        yield from turn(bay(i),(i+.5)*pi/12)
