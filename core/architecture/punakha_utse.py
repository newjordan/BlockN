"""Bhutanese river monastery study. Eight-floor painted utse, metres Y up."""
from .dzong import tower, rabsel
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def console():
    """Stepped teeth resist outward slip; transverse double flares bind the lifts."""
    heights = [0,.23,.33,.43,.56,.66,.76,.99]
    for n,role in enumerate(('root','elbow','beak','butterfly')):
        # At each seam the lower lift stands proud across the outer tooth.
        def keep(i,j,k):
            if k==3 and j in (1,2,4,5):
                return n==3
            return n==(j>=2+(k==1))+(j>=5+(k==1))
        m = cut_stock([-.24,.24],heights,[-1.2-.54*n,-.84,-.48,.24,.4,1.56],keep)
        _,y,z = m.vertices.T
        for h in (.33,.66):
            ends = abs(abs(y-h)-.1)<1e-8
            z[ends & (abs(z-.24)<1e-8)] -= .055
            z[ends & (abs(z-.4)<1e-8)] += .055
        if n==3:
            for key in m.split():
                yield role,key
        else:
            yield role,m


def bay():
    for x in (-1,1):
        yield from place(console(),x,0)
    for j in range(12):
        yield 'board',block(-2,2,.99,1.23,-2.28+j*.19,-2.09+j*.19)
    for role,m in rabsel():
        if role not in ('heel','middle','nose','pin','sill','panel'):
            yield role,m.apply_translation([0,.09,-.6])
    yield 'red',block(-2,2,4.09,5,-.12,.44)
    for i in range(9):
        x = (i-4)*.44
        yield 'jade',block(x-.16,x+.16,4.25,4.84,-.18,-.12)
        yield 'gold',block(x-.08,x+.08,4.36,4.73,-.22,-.18)


def face(level):
    for x in range(-10,11,4):
        if level in (3,6,7) or level in (2,5) and abs(x)<4:
            yield from place(bay(),x,0)
            yield 'board',block(x-2,x+2,.99,1.23,0,.44)
        else:
            for s in (-1,1):
                u = x+s*1.16
                yield 'plaster',block(u-.84,u+.84,0,5,0,.44)
            yield 'plaster',block(x-.32,x+.32,0,1.74,0,.44)
            yield 'plaster',block(x-.32,x+.32,3.44,5,0,.44)
            yield 'red',block(x-.52,x+.52,1.56,1.74,-.2,0)


def utse():
    yield 'ishi',block(-13,13,-2,0,-13,13)
    for n in range(8):
        y = 5*n
        for i in range(4):
            for role,m in place(face(n),0,-12):
                yield from place([(role,m.apply_translation([0,y,0]))],0,0,i)
        for i in range(52):
            x = -10.4+.4*i
            yield 'board',block(x,x+.4,y+.99,y+1.23,-10.4,10.4)
        for x in range(-9,10,2):
            yield 'tie',block(x-.24,x+.24,y+.49,y+.99,-10.44,10.44)
        for z in range(-9,10,6):
            yield 'girder',block(-10.4,10.4,y,y+.49,z-.32,z+.32)
            for x in range(-9,10,6):
                yield 'mast',block(x-.31,x+.31,y+1.23,y+4.36,z-.31,z+.31)
                for j,w in enumerate((.45,.76,1.12,1.52)):
                    yield ('gold' if j==1 else 'red'),block(x-w,x+w,y+4.36+.16*j,y+4.52+.16*j,z-.32,z+.32)
        # Extend the deck to the inner face of each gallery.
        for i in range(4):
            if n:
                ledger = block(-10.44,10.44,y-.38,y,-10.98,-10.44)
                yield from place([('ledger',ledger)],0,0,i)
                for x in (-9,9):
                    arm = block(x-.22,x+.22,y-.64,y-.38,-10.98,-9.32)
                    yield from place([('arm',arm)],0,0,i)
            for j in range(8):
                m = block(-10.4,10.4,y+.99,y+1.23,-11.56+.145*j,-11.415+.145*j)
                yield from place([('board',m)],0,0,i)
    for role,m in tower(12,12,0):
        if role!='ishi' and m.bounds[0,1]<5.8:
            yield role,m.apply_translation([0,40,0])
    yield 'gold',block(-1.5,1.5,45.8,46.22,-1.5,1.5)
    for x in range(-4,4):
        yield 'red',block(x,x+1,46.22,46.62,-4,4)
    for role,m in tower(4,4,1):
        if role!='ishi':
            yield role,m.apply_translation([0,46.62,0])


def members():
    yield 'river',block(-69,69,-4,-3,-60,60)
    yield 'approach',block(-49,49,-3,-2,-40,40)
    yield from utse()
    for s in (-1,1):
        yield from place(tower(8,34,3),37*s,0)
        yield from place(tower(18,6,2 if s<0 else 4),0,30*s)
