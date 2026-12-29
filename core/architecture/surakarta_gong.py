"""Surakarta ceremonial gamelan court. Speculative teak pendopo, Y up, metres."""
from itertools import product
import trimesh
from .akita import rod
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def rack():
    """Drop the housed rail between cheeks, then drive transverse square dogs.

    The dogs pass through both horns and sink 80 mm into the rail crown.
    Bottom housings register both uprights before the dogs go in.
    """
    xs = [-2.6]
    for x in (-2,2):
        xs.extend([x-.24,x-.09,x+.09,x+.24])
        yield 'fork',cut_stock(xs[-4:],[0,3.1,3.42,3.6,3.78],[-.32,-.14,.14,.32],
                              lambda i,j,k: j==0 or (k!=1 and not (i==1 and j==2)))
        yield 'dog',block(x-.09,x+.09,3.42,3.6,-.48,.48)
        yield 'foot',block(x-.36,x+.36,-.15,0,-1,1)
    yield 'yoke',cut_stock(xs+[2.6],[3,3.1,3.42,3.5],[-.14,.14],lambda i,j,k:
                           not (j==0 and i in (1,2,3,5,6,7) or j==2 and i in (2,6)))
    # Revolve a returned lip, shallow bronze dish and integral striking boss.
    profile = [(0,-.43),(.17,-.41),(.26,-.2),(.91,-.14),(1.06,-.08),(1,.24),
               (.96,.24),(1.01,-.06),(.91,-.1),(.24,-.16),(.14,-.37),(0,-.39)]
    yield 'gong',trimesh.creation.revolve(profile,sections=48).apply_translation([0,1.55,0])
    for s in (-1,1):
        yield 'cord',rod((s*.68,3,0),(s*.49,2.46,0),.042)


def stack(base):
    """Nine expanding tumpang sari courses with complementary half-depth corner laps."""
    for i in range(9):
        a,b = 6+.17*i,4+.17*i
        y = base+.4*i
        for s in (-1,1):
            yield 'long',cut_stock([-a-.65,-a-.3,-a+.3,a-.3,a+.3,a+.65],
                [y,y+.2,y+.4],[s*b-.3,s*b+.3],lambda u,v,w: v==0 or u not in (1,3))
            yield 'short',cut_stock([s*a-.3,s*a+.3],[y,y+.2,y+.4],
                [-b-.65,-b-.3,-b+.3,b-.3,b+.3,b+.65],lambda u,v,w: v==1 or w not in (1,3))


def roof(a,b,h,c,d,k,side):
    def at(u,t):
        return u*(a+(c-a)*t),h+(k-h)*t,-b+(b-d)*t
    n = int(4*a)
    for i in range(-n,n):
        u = i/n
        yield 'rafter',rod(at(u,0),at(u,1),.115)
        for j in range(14):
            m = block(u,u+1/n,.11,.22,j/14,(j+1)/14)
            for p in m.vertices:
                x,y,z = at(p[0],p[2])
                p[:] = x,y+p[1],z
            yield ('ochre' if j in (0,13) or i%16==0 else ('clay','ember','clay')[(i+j)%3]),m
    for j in range(7):
        yield 'purlin',rod(at(-1,j/7),at(1,j/7),.23)
    yield 'hip',rod(at(-1,0),at(-1,1),.36)
    if not side:
        for x in range(-16,17):
            yield 'pendant',block(x-.22,x+.22,h-.75-.22*(x%2),h,-b-.08,-b+.08)


def hall(h,rise):
    for i in range(128):
        yield 'board',block(-18,18,-.4,-.15,i/4-16,i/4-15.75)
    for x,z in product((-6,6),(-4,4)):
        yield 'saka',block(x-.46,x+.46,-.15,h,z-.46,z+.46)
        for y in (.4,h-1,h-.45):
            yield 'band',block(x-.52,x+.52,y,y+.18,z-.52,z+.52)
        yield 'strut',rod((x,h+3.6,z),(x*.6,h+3.6+rise,0),.32)
    yield from stack(h)
    for turn in range(4):
        side = turn%2
        a,b = (16,18) if side else (18,16)
        c,d = (5.36,7.36) if side else (7.36,5.36)
        yield from place(roof(a,b,h-4,c,d,h+3.6,side),0,0,turn)
        yield from place(roof(c,d,h+3.6,.19 if side else 4,4 if side else .19,h+3.6+rise,True),0,0,turn)
        r = a-2
        for i in range(6):
            x = -r+i*r/3
            y = h-4+15.2/(b-d)
            yield from place([('post',block(x-.24,x+.24,-.15,y,-b+1.76,-b+2.24)),
                              ('brace',rod((x,y-2,2-b),(x+2,y,2-b),.16)),
                              ('plate',block(x,x+r/3,y-.32,y,1.8-b,2.2-b))],0,0,turn)
    top = h+3.6+rise
    yield 'ridge',block(-4.5,4.5,top-.16,top+.5,-.3,.3)
    for s in (-1,1):
        for j in range(6):
            yield 'crest',rod((s*(4+j*.32),top+.34+.08*j*j,0),(s*(4.32+j*.32),top+.34+.08*(j+1)**2,0),.22)
    for z in (-8,8):
        for x in range(-12,13,6):
            yield from place(rack(),x,z)
    # Paired rows of seven-key saron metallophones.
    for z in (-3,0,3):
        for x in range(-12,13,3):
            yield 'case',block(x-1,x+1,-.15,.52,z-.36,z+.36)
            for i in range(7):
                a = x-.95+.28*i
                yield 'brass',block(a,a+.22,.52,.63,z-.48+.03*i,z+.48-.03*i)


def members():
    yield 'court',block(-64,64,-1,-.4,-58,58)
    for x,z,h,rise in [(0,0,14,14),(-42,0,11,10),(42,0,11,10),(0,-38,9,7),(0,38,9,7)]:
        yield from place(hall(h,rise),x,z)
    for s in (-1,1):
        yield 'walk',block(21*s-3,21*s+3,-.4,-.15,-5,5)
        yield 'walk',block(-5,5,-.4,-.15,19*s-3,19*s+3)
