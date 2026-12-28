"""Mikoshi-gura: fifteen festival shrines, one hanging in the rigging bay."""
from trimesh.creation import cylinder
from .daigakuryo import hall
from .kigumi import block, sori
from .woolhall import cut_stock


def litter():
    """Withdraw four vertical keys before sliding the two poles out along Z."""
    xs = [-1.52,-1,-.9,-.8,.8,.9,1,1.52]
    ys = [-.2,-.1,.1,.2]
    for z in (-1.1,1.1):
        yield 'bearer',cut_stock(xs,ys,[z-.16,z+.16],
                                 lambda i,j,k: j!=1 or i not in (1,2,4,5))
    for x in (-.9,.9):
        zs = [-3.45,-1.38,-1.26,1.26,1.38,3.45]
        pole = cut_stock([x-.1,x-.04,x+.04,x+.1],[-.1,.1],zs,
                         lambda i,j,k: i!=1 or k not in (1,3))
        # Taper both keyways and keys from 60 mm at the sole to 100 at the head.
        for role,m in [('pole',pole)]+[('lock',block(x-.04,x+.04,-.22,.22,z-.06,z+.06))
                                      for z in (-1.32,1.32)]:
            u,h,_ = m.vertices.T
            mask = abs(u-x)<.05
            u[mask] += (u[mask]-x)*2.5*h[mask]
            yield role,m


def shrine():
    yield from litter()
    yield 'lacquer',block(-1.54,1.54,.2,.38,-1.54,1.54)
    yield 'gold',block(-1.57,1.57,.38,.45,-1.57,1.57)
    for turn in range(4):
        def face(role,a,b,c,d,e,f):
            m = block(a,b,c,d,e,f)
            for _ in range(turn):
                m.vertices = m.vertices[:,[2,1,0]]*[-1,1,1]
            return role,m
        yield face('lacquer',-.98,-.78,.45,2.35,-.98,-.78)
        yield face('black',-.78,.78,.45,2.35,-.86,-.79)
        for i in range(-6,7):
            x = i*.12
            yield face('gold',x-.022,x+.022,.45,2.35,-.91,-.86)
            yield face('baluster',x-.032,x+.032,.45,.86,-1.44,-1.37)
        yield face('lacquer',-1.45,1.36,.86,.95,-1.45,-1.36)
        for h in (.61,1.19,2.11):
            yield face('lacquer',-.78,.78,h,h+.09,-.97,-.91)
        yield face('gold',-1.17,.85,2.35,2.52,-1.17,-.85)
        yield face('cord',-1.68,-1.61,1.32,2.71,-1.68,-1.61)
        yield face('tassel',-1.74,-1.55,.85,1.32,-1.74,-1.55)
    for role,m in sori(1.75,1.75,1.64,1.04,2.52,rows=7):
        yield ('black' if role=='kawara' else 'gold'),m
    yield 'gold',cylinder(.19,.75,segment=[[0,3.47,0],[0,4.22,0]])
    for s in (-1,1):
        for i in range(9):
            x = s*(.23+.08*i)
            yield 'feather',cylinder(.056,1,sections=8,segment=[[0,4,0],[x,4.64-i*.04,i*.08]])


def rig(h):
    for z in (-2.65,2.65):
        for s in (-1,1):
            x = s*2.35
            yield 'pad',block(x-.44,x+.44,0,.28,z-.44,z+.44)
            yield 'upright',block(x-.19,x+.19,.28,8,z-.19,z+.19)
            x = s*.9
            yield 'drum',cylinder(.31,.68,segment=[[x-.34,7.69,z],[x+.34,7.69,z]])
            yield 'sling',block(x-.28,x+.28,h-.21,h-.1,z-.14,z+.14)
            for a in (x-.21,x+.21):
                yield 'rope',cylinder(.045,1,sections=10,segment=[[a,h-.1,z],[a,7.69,z]])
        yield 'lintel',block(-2.8,2.8,8,8.42,z-.26,z+.26)


def members(lift=1.35):
    if not 0<=lift<=2.3:
        raise ValueError('lift outside rig travel')
    yield from hall(12,9)
    for s in (-1,1):
        for z in range(-20,20,4):
            x = s*12
            yield 'plaster',block(x-.1,x+.1,0,8.58,z+.4,z+3.6)
            for j in range(20):
                a = z+.4+.16*j
                yield 'skirt',block(x-.15,x+.15,0,3,a,a+.145)
    yield 'plaster',block(-11.6,11.6,0,9,19.9,20.1)
    for x in (-7,0,7):
        for z in range(-16,17,8):
            active = (x,z)==(0,-16)
            h = 1+lift if active else 1
            for role,m in shrine():
                yield role,m.apply_translation((x,h,z))
            if active:
                for role,m in rig(h):
                    yield role,m.apply_translation((x,0,z))
            else:
                for a in (z-1.1,z+1.1):
                    yield 'stand',block(x-1.42,x+1.42,0,.8,a-.15,a+.15)
