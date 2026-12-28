"""Daibutsuyō south gate study, Y up in metres. Three open processional bays."""
import numpy as np
import trimesh
from .butai import pierced
from .kigumi import block, sori
from .sanmon import AXES, irimoya


ROWS = (-5, 0, 5)
TIERS = (7, 15)


def skeleton():
    # Alternate transverse and longitudinal tunnels in the same unbroken stem.
    slots = [(base+.8*j,0) for base in TIERS for j in range(6)]
    levels = (6.4, 12, 14.4, 19.2)
    slots.extend((y,1) for y in levels)
    for z in ROWS:
        for x in AXES:
            yield 'soseki', trimesh.creation.cylinder(1, sections=16, segment=[[x,0,z],[x,.55,z]])
            post = pierced(0,0,.55,19.8,sorted(slots))
            post.vertices[:] = post.vertices*[2,1,2]+[x,0,z]
            yield 'hashira', post
        for y in levels:
            yield 'nuki', block(-13.65,13.65,y,y+.4,z-.2,z+.2)
    for x in AXES:
        for base in TIERS:
            for j in range(6):
                y = base+.8*j
                reach = 6+.65*j
                yield 'sashihijiki', block(x-.2,x+.2,y,y+.4,-reach-.25,reach+.25)
                for sign in (-1,1):
                    for k in range(j+1):
                        z = sign*(6+.65*k)
                        yield 'masu', block(x-.32,x+.32,y+.4,y+.6,z-.24,z+.24)
                        yield 'makito', block(x-.86,x+.86,y+.6,y+.8,z-.18,z+.18)
    for base in TIERS:
        for sign in (-1,1):
            z = sign*9.25
            y = base+4.8
            # Rafter soffit at the outer line of bearing, away from hip lift.
            run,rise = (3.6,2.2) if base==7 else (6.8,3.8)
            t = .55/run
            h = rise*(.48*t+.52*t*t)
            yield 'keta', block(-15,15,y,y+h,z-.16,z+.16)


def guardian(x, s):
    """Faceted Niō, mirrored raised fists and gilded sashes behind timber bars."""
    yield 'dais', block(x-1.85,x+1.85,0,.55,-4.1,-.7)
    def limb(a,b,r,role='nio'):
        ends = np.array([a,b])*[s,1,1]+[x,0,-2.4]
        return role,trimesh.creation.cylinder(r,sections=10,segment=ends)
    for d in (-1,1):
        yield limb((.77*d,.55,0),(.82*d,1.65,-.19),.29)
        yield limb((.82*d,1.65,-.19),(.35*d,2.5,0),.38,'skirt')
        elbow = (1.26*d,3.85+.45*d,0)
        yield limb((.56*d,3.85,0),elbow,.31)
        yield limb(elbow,(d,3.85+1.17*d,-.55),.24)
    for b,t,r,role in [(2.3,3.4,.58,'nio'),(3.35,4.13,.79,'nio'),(2.53,2.74,.63,'gold'),
                       (4,4.48,.3,'nio'),(4.35,5.25,.48,'nio'),(5.2,5.46,.54,'hair'),(5.45,5.76,.23,'hair')]:
        yield limb((0,b,0),(0,t,0),r,role)
    for d in (-1,1):
        yield limb((.07*d,4.92,-.47),(.35*d,5,-.36),.055,'gold')
    yield limb((-.2,4.62,-.46),(.2,4.62,-.46),.055 if s==1 else .12,'hair')
    for side in (-1,1):
        for y in (0,6.1):
            yield 'sill', block(x-2,x+2,y,y+.3,side*5-.14,side*5+.14)
        for u in np.linspace(-1.85,1.85,15):
            yield 'bar', block(x+u-.043,x+u+.043,.3,6.1,side*5-.06,side*5+.06)
        for z in np.linspace(-4.4,4.4,35):
            if abs(z)>.6:
                yield 'bar', block(x+side*2.5-.06,x+side*2.5+.06,0,6.4,z-.055,z+.055)


def members():
    for x in range(-16,16):
        for z in range(-8,8):
            yield 'ishi', block(x,x+1,-.32,0,z,z+1)
    yield from skeleton()
    for s in (-1,1):
        yield from guardian(s*10,s)
        for x in np.linspace(-12,12,97):
            if min(abs(x-a) for a in AXES)>.6:
                yield 'renji', block(x-.063,x+.063,12.4,14.4,5*s-.1,5*s+.1)
    yield from sori(16.8,9.8,3.6,2.2,11.98,rows=18)
    for role,m in irimoya():
        yield role,m.apply_translation([0,1.6,0])
