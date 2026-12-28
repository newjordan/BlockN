"""Imagined Nikkō mountain sanctuary: twin five-tier reliquaries. Y up, metres."""
import trimesh
from .akita import rod
from .garan import place
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock
from .yomeimon import members as precinct, chrysanthemum


def grillage(r):
    """Crossed keta: unequal lap depths, vertical square komisen through both."""
    axis = [-r-1, -r-.3, -r-.08, -r+.08, -r+.3,
            r-.3, r-.08, r+.08, r+.3, r+1]
    for s in (-1,1):
        c = r*s
        width = [c-.3,c-.08,c+.08,c+.3]
        def keep(i,j,k,upper):
            if i in (0,4,8):
                return True
            return j==upper and not (i in (2,6) and k==1)
        yield 'bed',cut_stock(axis,[0,.36,.8],width,lambda i,j,k:keep(i,j,k,0))
        yield 'cross',cut_stock(width,[0,.36,.8],axis,lambda i,j,k:keep(k,j,i,1))
        for x in (-r,r):
            yield 'pin',block(x-.08,x+.08,0,.94,c-.08,c+.08)


def reliquary():
    yield 'pad',block(-6,6,0,.5,-6,6)
    yield 'shinbashira',block(-.48,.48,.5,33,-.48,.48)
    for level in range(5):
        y = .5+level*6
        r = 5-level*.6
        for z in (-r,-r/3,r/3,r):
            yield from wedged_bent(r,z,y,y+3.4)
            for x in (-r,r):
                yield from mitesaki(x,y+3.4,z,1 if z>0 else -1)
        for turn in range(4):
            yield from place(screen(r,y),0,0,turn)
        for role,m in grillage(r):
            yield role,m.apply_translation([0,y+5.2,0])
        if level<4:
            # Inset the next post line on a broad sill spanning the lap nodes.
            for s in (-1,1):
                x = s*(r-.6)
                yield "lintel",block(-r+.83,r-.83,y+5.6,y+6,x-.23,x+.23)
                yield 'sill',block(x-.23,x+.23,y+5.4,y+6,-r+.3,r-.3)
                for z in (-r/3,r/3):
                    yield 'corbel',block(x-.3,x+.3,y+4.96,y+5.4,z-.16,z+.16)
        eave = r+3.2
        yield from sori(eave,eave,eave-(.52 if level==4 else r+.33),
                        4.5 if level==4 else 1.9,y+4.15,16)
    yield 'spire',rod((0,33,0),(0,41,0),.18)
    for i in range(9):
        h = 34+i*.7
        yield 'halo',trimesh.creation.annulus(.18,1.35-i*.1,segment=[(0,h,0),(0,h+.16,0)])
    yield 'jewel',rod((0,41,0),(0,42,0),.41)


def screen(r,y):
    for s in (-1,1):
        x = s*r*.62
        yield 'lacquer',block(x-.84,x+.84,y,y+2.35,-r-.3,-r-.2)
        yield from chrysanthemum(x,y+1.55,-r-.3)
    for i in range(-15,16):
        x = i*(r-.25)/15
        if abs(x)>1 or y>1:
            yield 'lattice',block(x-.035,x+.035,y,y+2.1,-r-.38,-r-.3)
    yield 'gold',block(-r,r,y+2.1,y+2.23,-r-.4,-r-.3)


def members():
    yield from precinct()
    for s in (-1,1):
        x = 35*s
        yield 'court',block(x-7,x+7,-4.8,0,0,39)
        for i in range(30):
            z = 6+.4*i
            yield 'approach',block(x-4,x+4,0,.2*(i+1),z,z+.4)
            for a in (x-4.3,x+4.3):
                yield 'cheek',block(a-.3,a+.3,0,.2*i+.6,z,z+.4)
        yield 'terrace',block(x-7,x+7,0,6,18,36)
        for role,m in reliquary():
            yield role,m.apply_translation([x,6,27])
