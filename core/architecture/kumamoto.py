"""Kumamoto-inspired black keeps with sliding shutters over the battered scarp."""
from core.architectural_geometry import extrude_profile
from . import renritsu, tenshukaku as dai
from .kigumi import block, sori


def pair(x):
    # Outward distance, height. Two dovetailed teeth resist vertical separation;
    # slide the upper arm across the width before fitting the cheeks.
    seam = [(8.2,7.39)]
    for d in (9, 10.65):
        seam.extend([(d,7.39),(d-.08,7.49),(d+.4,7.49),(d+.32,7.39)])
    seam.append((12,7.39))
    for role, path in [('bed',[(8.2,7.2),(12,7.2),*reversed(seam)]),
                       ('lance',[*seam,(12,7.31),(15.6,7.31),(15.6,7.6),(8.2,7.6)])]:
        m = extrude_profile(path,.32)
        m.vertices[:] = m.vertices[:,[2,1,0]]*[1,1,-1]+[x,0,0]
        yield role,m


def bay(x, travel):
    for s in dai.SIDES:
        c = x+s*.98
        yield from pair(c)
        # Rebated cheeks: captive sliding leaf bears on the lance tops.
        yield 'runner',block(c+s*.05-.11,c+s*.05+.11,7.6,7.72,-15.6,-8.2)
        for i in range(37):
            z = -15.6+i*.2
            yield 'char',block(c-.16,c+.16,7.72,8.62,z,z+.2)
            yield 'pale',block(c-.06,c+.06,8.62,9.6,z,z+.09)
        plate = block(c-.16,c+.16,9.6,9.8,-15.6,-8.2)
        top = plate.vertices[:,1]>9.7
        plate.vertices[top,1] += .065*(plate.vertices[top,2]+15.6)
        yield 'plate',plate
        yield 'ledger',block(x+s*.76-.06,x+s*.76+.06,7.36,7.5,-14,-8.2)
    for i in range(29):
        z = -14+i*.2
        yield 'walk',block(x-.82,x+.82,7.5,7.6,z,z+.2)
    for i in range(7):
        z = -15.4+i*.2+travel
        yield 'leaf',block(x-.91,x+.91,7.6,7.7,z,z+.2)
    for s in dai.SIDES:
        c = x+s*.66
        yield 'strap',block(c-.05,c+.05,7.7,7.76,-15.4+travel,-14+travel)
    yield 'apron',block(x-.82,x+.82,7.31,9.8,-15.6,-15.4)
    for i in range(12):
        u = x-1.32+i*.22
        for j in range(16):
            z = -16+j*.5
            tile = block(u,u+.22,9.8,9.96,z,z+.5)
            tile.vertices[:,1] += .065*(tile.vertices[:,2]+15.6)
            yield 'kawara',tile


def clad(stock):
    # Replace infill, preserving window and portal openings. Bevel each board.
    for role,m in stock:
        lo,hi = m.bounds
        if role!='plaster' or lo[1]>=19:
            yield role,m
            continue
        axis = 0 if hi[0]-lo[0]<.19 else 2
        sign = 1 if hi[axis]>0 else -1
        n = max(1,round((hi[1]-lo[1])/.21))
        for i in range(n):
            plank = m.copy()
            p = plank.vertices
            bottom = p[:,1]<hi[1]-.001
            p[:,1] = lo[1]+(i+(~bottom).astype(float))*(hi[1]-lo[1])/n
            p[bottom & (sign*p[:,axis]>sign*m.centroid[axis]),axis] += sign*.038
            yield ('soot' if i%3 else 'char'),plank


def towers():
    # Cut the east skirt and stone crest only where the covered link lands.
    for role,m in dai.members():
        if role in ('outrigger','cheek','dropboard','apron','hood'):
            continue
        lo,hi = m.bounds
        if m.centroid[0]>9.8-1.25*int(lo[1]>=11) and hi[1]<15 and role in ('plaster','renji','sill') and hi[2]<=7.81 and lo[2]>=-7.81:
            continue
        if hi[0]>8.95 and lo[2]<2.2 and hi[2]>-2.2:
            if role=='ishi':
                m.vertices[:,1] = m.vertices[:,1].clip(max=6.88)
            elif role in ('kawara','taruki','fascia') and hi[1]<14:
                continue
        yield role,m
    for k in range(2):
        for role,m in dai.walls(10-1.25*k,8-k,7+4*k,k,(1,)):
            if m.centroid[0]>9.8-1.25*k:
                yield role,m
    yield 'bridge',block(8.95,10.2,10.88,11,-2,2)
    yield from renritsu.placed(renritsu.watari(15.6,2),10.2,0)
    yield from renritsu.placed(renritsu.turret(1,False,4),32,0)
    for y in (7,11):
        yield 'plaster',block(31,33,y,y+2.4,5.92,6.08)
    for y in (10.97,14.97,18.97):
        for role,m in renritsu.placed(sori(8,8,1.75,.8,y),32,0):
            lo,hi = m.bounds
            if y<16 and hi[0]<26 and lo[2]<2.25 and hi[2]>-2.25:
                continue
            yield role,m


def members(travel=1.4):
    if not 0<=travel<=1.4:
        raise ValueError('shutter outside stroke')
    yield from clad(towers())
    for x in (-5.6,5.6):
        yield from bay(x,travel)
