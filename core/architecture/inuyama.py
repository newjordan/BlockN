"""Inuyama-inspired river keep. Rear fighting decks over the precipitous bank."""
from core.architectural_geometry import extrude_profile
from . import tenshukaku as keep
from .kigumi import block


def knee(x):
    # Profiles in outward distance / elevation. Drive the taper landward
    # into a re-entrant seat under the projecting floor rib.
    def side(profile, width):
        m = extrude_profile(profile, width)
        m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[x,0,0]
        return m
    shoe = block(x-.32,x+.32,3.6,4.2,11,12.2)
    for p in shoe.vertices:
        if p[2]<12:
            p[2] = 10+keep.batter(round(p[1]/.6))
    yield 'corbel', shoe
    yield 'raker', side([(11.33,4.2),(11.93,4.2),(14.48,7.04),(13.88,6.94)],.32)
    yield 'taper', side([(13.88,6.94),(14.48,7.04),(14.48,7.16),(13.88,7.16)],.46)
    yield 'rib', side([(8.2,7.2),(10,7.2),(10,7),(13.88,7),(13.88,7.16),
                       (14.48,7.16),(14.48,7),(15,7),(15,7.48),(8.2,7.48)],.36)


def galleries():
    for i in range(4):
        yield 'rise', block(-1,1,7,7+.2*min(i+1,3),7+.3*i,7.3+.3*i)
    for x in range(-9,10,2):
        yield from knee(x)
    for i in range(34):
        z = 8.2+.2*i
        yield 'walk', block(-9.6,9.6,7.48,7.6,z,z+.2)
    # A rank of arrow slits, narrow shuttered sides and a common pent roof.
    for x in range(-9,10,2):
        yield 'standard', block(x-.12,x+.12,7.6,10.1,14.56,14.8)
    yield 'plate', block(-9.6,9.6,10.1,10.3,14.56,14.8)
    for i in range(96):
        x = -9.6+.2*i
        for lo,hi in [(7.6,8.55),(9.38,10.1)]:
            yield 'skirt', block(x,x+.2,lo,hi,14.8,15)
        if i%5:
            yield 'screen', block(x,x+.2,8.55,9.38,14.8,15)
    for s in (-1,1):
        for i in range(33):
            z = 8.2+.2*i
            yield 'skirt', block(s*9.5-.1,s*9.5+.1,7.6,8.6,z,z+.2)
            yield 'pale', block(s*9.5-.045,s*9.5+.045,8.6,10.3,z,z+.08)
        # Raised firing benches, leaving a central cross passage.
        for x in (2,5,8):
            yield 'stool', block(s*x-.09,s*x+.09,7.6,7.86,13.5,14.5)
        for i in range(5):
            z = 13.5+.2*i
            yield 'bench', block(s*5-3.6,s*5+3.6,7.86,7.96,z,z+.2)
    for x in range(-9,10,2):
        yield "upright", block(x-.1,x+.1,7.6,10.58,8.2,8.4)
    yield "wallplate", block(-9.6,9.6,10.58,10.8024,8.2,8.4)
    for i in range(80):
        x = -10+i*.25
        for j in range(14):
            z = 8.6+.5*j
            tile = block(x,x+.25,10.46,10.59,z,z+.5)
            tile.vertices[:,1] += .08*(14.68-tile.vertices[:,2])
            yield 'kawara', tile
        if i%2==0:
            beam = block(x,x+.12,10.3,10.46,8.2,15.6)
            beam.vertices[:,1] += .08*(14.68-beam.vertices[:,2])
            yield 'rafter', beam


def members():
    for role,m in keep.members():
        # Raise both mortises with the through-tie over the stepped portal.
        if role in ("hashira","nuki","kusabi") and m.bounds[0,2]>7.7 and m.bounds[1,1]<10.5:
            h = m.vertices[:,1]
            m.vertices[(h>9) & (h<10),1] += .30
        if role=='cellar':
            yield 'cellar', block(-3.5,11,0,3,-9,9)
            yield 'vault', block(-11,-3.5,0,1.4,-9,9)
            for i in range(8):
                x = -5.9+.3*i
                yield 'descent', block(x,x+.3,1.4,1.6+.2*i,-1,1)
        elif role=='cellarpost' and m.bounds[1,0]<-3.5:
            m.vertices[m.vertices[:,1]<4,1] = 1.4
            yield role,m
        elif role in ('plaster','renji','sill') and m.bounds[0,2]>7.8 and m.bounds[1,1]<10.6:
            continue
        else:
            yield role,m
    for role,m in keep.walls(10,8,7,0,(2,)):
        if m.bounds[0,2]>7.8:
            if role=="lintel" or (role=="plaster" and abs(m.bounds.mean(0)[0])<1.5 and m.bounds[0,1]>9.5):
                m.vertices[m.vertices[:,1]<10,1] += .46
            yield role,m
    yield from galleries()
    for i in range(12):
        y = -12+i
        for j in range(12):
            x = -18+3*j
            end = 14.3+.6*(11-i)+.28*((j*7+i)%4)
            yield 'bluff'+str((i+j*3)%4), block(x,x+3,y,y+1,-17-.4*(11-i),end)
    yield 'river', block(-32,32,-12.2,-12,10,42)
