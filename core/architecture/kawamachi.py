"""River castle: twin windlass sluices beneath a five-storey bridge keep (Y up)."""
import numpy as np
import trimesh
from . import jokamachi as town, tenshukaku
from .garan import place
from .kigumi import block
from .timberwright import through_bent


def guide():
    """Local Z tie; each tenon slopes down towards its exposed end under a driven key."""
    a,b,tie = through_bent(.82,0,0,8,7.2,post_width=.6,depth=.6,rise=.55,tongue=.32)
    # Retriangulate the cap along both shoulder lines before introducing slopes.
    # through_bent extrudes a twelve-corner plan, lower ring then upper.
    cap = []
    for i,j,k,l in [(12,13,22,23),(13,14,15,16),(16,17,18,19),
                    (19,20,21,22),(13,16,19,22)]:
        cap.extend([(i,j,k),(i,k,l)])
    tie.faces = np.vstack((tie.faces[tie.face_normals[:,1]<.5],cap))
    top = tie.vertices[:,1] > 7.5
    tie.vertices[top,1] -= .06+.2*(abs(tie.vertices[top,0])-.22)
    yield from place([('guide',a),('guide',b),('crosshead',tie)],0,0,1)
    for s in (-1,1):
        key = block(-.16,.16,7.69,7.75,s*.55-.33,s*.55+.33)
        low = key.vertices[:,1]<7.7
        key.vertices[low,1] -= .2*(abs(key.vertices[low,2])-.22)
        yield 'drawkey',key


def sluice(lift):
    if not 0 <= lift <= 2.4:
        raise ValueError('sluice travel 0–2.4 m')
    for i in range(12):
        y = lift+i*.3
        yield 'leaf',block(-4.12,4.12,y,y+.3,-.2,.2)
    for x in (-4.1,4.1):
        yield from place(guide(),x,0)
        u,v = sorted([np.sign(x)*4.15,np.sign(x)*4.4])
        yield 'rebate',block(u,v,0,7.2,-.22,.22)
    # Windlass rests on two saddles outside the moving battens.
    for s in (-1,1):
        x = s*3.56
        yield 'saddle',block(x-.15,x+.15,0,6.28,.22,.94)
        for x in (s*1.2,s*3):
            yield 'batten',block(x-.1,x+.1,lift,lift+3.6,-.34,-.2)
        x = s*3
        yield 'rope',block(x-.04,x+.04,lift+3.6,6.6,-.31,-.23)
    for role,r,length,z in [('axle',.32,7.56,.37),('barrel',.6,6.6,.37)]:
        # End journals only; do not bury a second cylinder in the drum.
        for s in ((-1,1) if role=='axle' else (0,)):
            m = trimesh.creation.cylinder(radius=r,height=.48 if s else length,sections=32)
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
            yield role,m.apply_translation([s*3.54,6.6,z])


def bridge_keep():
    for z in (-6,-2,2,6):
        spans = [(-10,-9.7),(-.9,.9),(9.7,10)] if z==-6 else [(-10,-8.8),(-.6,.6),(8.8,10)]
        for a,b in spans:
            yield 'pier',block(a,b,0,8,z-.85,z+.85)
        yield 'summer',block(-10.2,10.2,8,8.7,z-.85,z+.85)
    for x in np.linspace(-9.8,9.8,15):
        yield 'bearer',block(x-.26,x+.26,8.7,9.2,-8.2,8.2)
    for role,m in tenshukaku.members():
        if role=='shinbashira':
            m.vertices[m.vertices[:,1]<4,1] = 6.52
        elif (role=='tread' and m.bounds[0,1]<7) or m.bounds[0,1]<6.519 or role in ('ishi','sangi'):
            continue
        yield role,m.apply_translation([0,2.68,0])
    yield 'hatch',block(-1.5,1.5,9.56,9.68,-2.4,2.4)


def members(*, west=0, east=2.4):
    yield 'riverbed',block(-10,10,-.6,0,-43,43)
    for z0,z1 in [(-43,-6.83),(-5.17,43)]:
        yield 'water',block(-10,10,0,.42,z0,z1)
    patterns = {}
    for s,lift in [(-1,west),(1,east)]:
        yield from place(sluice(lift),s*5.3,-6)
        yield 'quay',block(s*26-16,s*26+16,-.6,1.5,-43,43)
        for i in range(10):
            seed = i+5*(s+1)
            depth = 18+seed%2*3
            front = 16+seed%3
            if i%4==0:
                depth = 9
                shop = town.stock(town.kura,0,(6.6,6.5,depth),**{'sliding-doors':'open'})
            else:
                shop = town.stock(town.machiya,seed%2,(6.6,6,depth),loft=True,variation=.8)
            if depth not in patterns:
                patterns[depth] = list(shop)
            parts = ((role,m.copy()) for role,m in patterns[depth])
            for role,m in place(parts,s*(front+depth/2),8*i-36,2+s):
                yield role,m.apply_translation([0,1.5,0])
    yield from bridge_keep()
