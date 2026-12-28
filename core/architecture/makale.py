"""Makale-inspired buffalo court. Paired raised galleries and a great saddle.
Invented comb-tenon racks on the front tulak somba; metres, Y up.
"""
from .garan import place
from .kigumi import block
from .toraja import house, canopy, height
from .woolhall import cut_stock, brace


LEVELS = tuple(2+1.35*i for i in range(10))
X = [-.5,-.09,.09,.5]
Z = [-.5,-.3,-.1,.1,.3,.5]


def rack(levels=LEVELS):
    # Continuous cheeks; a transverse pin passes through all three fingers.
    ys = [.4,*[y+d for y in levels for d in (-.29,-.09,.09,.29)],height(.25,12)-.8]
    yield 'trunk',cut_stock(X,ys,Z,lambda i,j,k: j%4==0 or
                            (k in (0,4) and not (i==1 and j%4==2)))
    for y in levels:
        for left in (True,False):
            xs = [-1,*X] if left else [*X,1]
            yield ('fork' if left else 'tongue'),cut_stock(xs,[y-.29,y-.09,y+.09,y+.29],Z,
                lambda i,j,k: i==(0 if left else 3) or
                (k in ((1,3) if left else (2,)) and not (j==1 and i==1+left)))
        yield 'bolt',block(-.09,.09,y-.09,y+.09,-.7,.7)


def roof():
    for role,m in canopy():
        if role not in ('horn','mast') or m.vertices[0,2]>0:
            yield role,m
    yield from place(rack(),0,-12)
    for y in LEVELS:
        for side in (-1,1):
            for j in range(8):
                m = block(j*.22,(j+1)*.22,-.27,.27,-.24,.24)
                x,h,z = m.vertices.T
                h[:] = y+h*(1-.54*x)+.35*x*x
                z[:] = -12+z*(1-.54*x)-.16*x*x
                x[:] += 1
                if side<0:
                    m.apply_scale([-1,1,1])
                yield 'ivory' if j<2 else 'tip',m


def gallery():
    for x in (-6,-4,0,4,6):
        for z in range(-12,13,4):
            yield 'ishi',block(x-.55,x+.55,0,.36,z-.55,z+.55)
            yield 'stilt',block(x-.28,x+.28,.36,3,z-.28,z+.28)
            if abs(x)==6 and z<12:
                yield 'rake',brace(0,.6,0,4,2.4).apply_transform(
                    [[0,0,-1,x],[0,1,0,0],[1,0,0,z],[0,0,0,1]])
        yield 'runner',block(x-.24,x+.24,3,3.5,-15,14)
    for z in range(-15,14):
        yield 'sleeper',block(-7,7,3.5,3.82,z+.32,z+.68)
    for i in range(56):
        yield 'deck',block(-7+i/4,-6.75+i/4,3.82,4,-15,14)
    for i in range(20):
        z = -21+.3*i
        yield 'step',block(1,3,0,.2*(i+1),z,z+.3)
    for role,m in house(roof):
        yield role,m.apply_translation([0,4,0])


def members():
    yield 'court',block(-49,49,-.8,0,-41,80)
    stock = list(gallery())
    def copy():
        return ((r,m.copy()) for r,m in stock)
    for z in range(-32,33,16):
        for s in (-1,1):
            yield from place(copy(),32*s,z,2+s)
    yield from place(stock,0,56,scale=1.5)
