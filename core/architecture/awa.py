"""Awa procession hall study. Three lantern mountains under a raised nave, Y up."""
from .dashi import wheel
from .garan import place
from .hakama_shoro import rod
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock


def bearing():
    """Split octagonal journal. Two horns rise from the pan through the lid."""
    x = [-.42,-.16,.16,.42]
    z = [-.88,-.8,-.74,-.52,-.46,-.22,.22,.46,.52,.74,.8,.88]
    pan = cut_stock(x,[-.52,-.22,-.1,0,.26,.38,.52],z,
                    lambda i,j,k: (j<3 and (j==0 or k!=5)) or
                    (i==1 and k in (1,2,3,7,8,9) and (j!=4 or k not in (2,8))))
    lid = cut_stock(x,[0,.1,.22,.26,.38,.52],z,
                    lambda i,j,k: not ((j<2 and k==5) or
                                       (k in (1,2,3,7,8,9) and i==1) or
                                       (k in (2,8) and j==3)))
    for role,m in [('pan',pan),('lid',lid)]:
        for v in m.vertices:
            if abs(v[1])==.22 and abs(v[2])==.22:
                v[2] *= .1/.22
        yield role,m
    for z in (-.74,.52):
        yield 'cotter',cut_stock([-.56,-.42,.56],[.21,.26,.38,.43],[z,z+.22],
                                  lambda i,j,k: i==0 or j==1)


def mountain(level):
    for z in (-3,3):
        yield 'journal',rod([-3.64,2,z],[3.64,2,z],.22)
        for turn,s in [(0,1),(2,-1)]:
            yield from place(wheel(),0,z,turn)
            yield 'stub',block(4*s-.36,4*s+.36,1.78,2.22,z-.22,z+.22)
            for role,m in place(bearing(),2.7*s,z):
                yield role,m.apply_translation([0,2,0])
    top = 10+2*level
    for x in (-2.7,2.7):
        yield 'runner',block(x-.36,x+.36,2.52,3,-5,5)
        for z in (-4,0,4):
            yield 'pillar',block(x-.19,x+.19,3.2,top-.6,z-.19,z+.19)
            yield 'arm',block(x-1,x+1,top-.6,top-.26,z-.16,z+.16)
        yield 'plate',block(x-.2,x+.2,top-.26,top+.4,-5,5)
    for i in range(40):
        z = i/4-5
        yield 'deck',block(-3.5,3.5,3,3.2,z,z+.25)
    for turn in range(4):
        width,depth = (3,4.4) if turn%2==0 else (4.4,3)
        for y in range(4,top):
            yield from place([('rail',block(-width,width,y,y+.12,depth,depth+.14))],0,0,turn)
            for i in range(int(width*3)):
                x = (2*i+1)*width/int(width*3)-width
                dye = ('scarlet','paper','amber')[(level+(i+y)%2)%3]
                yield from place([(dye,rod([x,y+.12,depth],[x,y+.83,depth],.28)),
                                  ('gold',rod([x,y+.83,depth],[x,y+1,depth],.1))],0,0,turn)
    yield from sori(4,5.5,3.8,2.6,top,7)
    yield 'gold',block(-.22,.22,top+2.6,top+3,-1.9,1.9)
    yield 'spire',rod([0,top+3,0],[0,22,0],.17)
    for i in range(7):
        y = 20+i*.3
        yield 'gold',rod([0,y,0],[0,y+.14,0],.8-.09*i)


def bridge(y):
    for s in (-1,1):
        z = s*1.5
        yield 'chord',block(-8,8,y-.64,y-.18,z-.16,z+.16)
        yield 'rail',block(-8,8,y+1.2,y+1.4,z-.1,z+.1)
        for i in range(-31,32):
            x = i*.25
            yield 'picket',block(x-.05,x+.05,y,y+1.2,z-.05,z+.05)
        for x in range(-8,8,2):
            yield 'web',rod([x,y-.4,z],[x+1,y+1.3,z],.09)
            yield 'web',rod([x+1,y+1.3,z],[x+2,y-.4,z],.09)
    for i in range(-32,32):
        yield 'board',block(i/4,i/4+.25,y-.18,y,-1.8,1.8)


def members():
    yield 'court',block(-20,20,-.5,0,-29,29)
    for level,z in enumerate((-18,0,18)):
        yield from place(mountain(level),0,z)
    for y in (6,12,18):
        for z in (-9,9):
            yield from place(bridge(y),0,z)
    for s in (-1,1):
        for r,h in [(8,27),(16,19)]:
            x = s*r
            for z in range(-27,28,3):
                yield 'ishi',block(x-.72,x+.72,0,.6,z-.72,z+.72)
                yield 'column',block(x-.4,x+.4,.6,h-1.8,z-.4,z+.4)
                yield from place(mitesaki(0,h-1.8,0,1),x,z,3 if s>0 else 1)
                if z<27 and r==16:
                    for y in (1,7,13):
                        yield 'plaster',block(x-.1,x+.1,y,y+2,z+.4,z+2.6)
                        for j in range(11):
                            u = z+.45+j*.2
                            yield 'renji',block(x-.07,x+.07,y+2,y+4,u,u+.09)
            yield 'plate',block(x+s*1.2-.24,x+s*1.2+.24,h,h+.64,-28,28)
        for y in (6,12,18):
            for z in range(-27,28,3):
                yield 'tie',block(s*12-4,s*12+4,y-.64,y-.18,z-.22,z+.22)
            for i in range(-108,108):
                yield 'board',block(s*12-4,s*12+4,y-.18,y,i/4,i/4+.25)
        for i in range(-90,90):
            z = i/3
            for j in range(10):
                x = s*(8.5+j)
                for role,thick in [('kawara',.16),('taruki',-.22)]:
                    m = block(min(x,x+s),max(x,x+s),min(0,thick),max(0,thick),z,z+(1/3 if thick>0 else .12))
                    m.vertices[:,1] += 19.34+.4*(18.5-abs(m.vertices[:,0]))
                    yield role,m
    for z in range(-27,28,3):
        yield 'tie',block(-8,8,25,25.5,z-.24,z+.24)
        t = min(1,(31-abs(z))/10.75)
        yield 'king',block(-.3,.3,25.5,27+8.5*(.48*t+.52*t*t),z-.3,z+.3)
        for s in (-1,1):
            yield 'brace',rod([s*8,21,z],[s*3,25,z],.28)
    yield from sori(11,31,10.75,8.5,27,16)
    yield 'ridge',block(-.32,.32,35.5,36.2,-21,21)
