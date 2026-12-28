"""Speculative Vestfjord stockfish port. Twin monumental hjell and loft quays, metres Y up."""
from .kigumi import block
from .kelantan import slope
from .woolhall import cut_stock, brace


def saddle():
    """Flush crossed rebates, butterfly drift dropped through both remaining webs."""
    for role,a,b,h in [('head',1.2,.4,0),('spine',.4,2,1),('butterfly',.18,.21,2)]:
        if h==2:
            m = cut_stock([-a,a],[-.58,.58],[-b,0,b],lambda *p:True)
        else:
            xs = [-.4,-.18,.18,.4]
            zs = [-.4,-.21,0,.21,.4]
            if h==0:
                xs = [-a,*xs,a]
            else:
                zs = [-b,*zs,b]
            def keep(i,j,k):
                if (i in (0,4) if h==0 else k in (0,5)):
                    return True
                return j==h and not (i==2-h and k in (1+h,2+h))
            m = cut_stock(xs,[-.4,0,.4],zs,keep)
        x,_,z = m.vertices.T
        x[(abs(x)==.18)&(z==0)] *= .5
        yield role,m


def rack():
    for z in range(-20,21,4):
        for role,m in saddle():
            yield role,m.apply_translation([0,24,z])
        for s in (-1,1):
            yield 'foot',block(8*s-.6,8*s+.6,0,2,z-.6,z+.6)
            yield 'rake',brace(8*s,2,z,-7.2*s,21.6)
            for y in (6,12,18):
                w = (26-y)/3
                if s==1:
                    yield 'collar',block(-w,w,y,y+.24,z+.12,z+.4)
                yield 'knee',brace((w-2)*s,y+.24,z+.12,s,2.76)
    for s in (-1,1):
        for level in range(14):
            y = 3+level*1.5
            x = s*((26-y)/3+.24)
            yield 'pole',block(x-.13,x+.13,y-.12,y+.12,-21,21)
            for bay in range(10):
                for j in range(9):
                    z = -19.6+4*bay+.4*j
                    yield 'cord',block(x-.2,x+.2,y+.12,y+.16,z-.02,z+.02)
                    for side in (-1,1):
                        u = x+side*.18
                        yield 'tail',block(u-.02,u+.02,y-.24,y+.12,z-.02,z+.02)
                        fish = block(u-.06,u+.06,y-1.17+.04*(j%4),y-.24,z-.12,z+.12)
                        v = fish.vertices
                        v[v[:,1]>y-.3,2] = z+(v[v[:,1]>y-.3,2]-z)/5
                        yield 'cod' if (bay+j)%3 else 'haddock',fish


def loft():
    for z in range(-16,17,4):
        for x in (-6,0,6):
            yield 'pile',block(x-.32,x+.32,-2,2.5,z-.32,z+.32)
            for s in (-1,1):
                yield 'knee',brace(x,.5,z,s*.83,2)
        for h in (3,7,11,15,19):
            yield 'tie',block(-7,7,h-.5,h-.14,z-.24,z+.24)
            if h<19:
                for x in (-6,0,6):
                    yield 'post',block(x-.22,x+.22,h,h+3.5,z-.22,z+.22)
                    for s in (-1,1):
                        yield 'knee',brace(x,h+2,z,s*.83,1.5)
        yield 'king',block(-.22,.22,18.86,26.5,z-.22,z+.22)
    for j in range(4):
        h = 3+j*4
        for i in range(108):
            z = -18+i/3
            yield 'board',block(-7,7,h-.14,h,z,z+1/3)
        for s in (-1,1):
            for i in range(96):
                z = -16+i/3
                if j==0 and -2<=z<2:
                    continue
                yield 'ochre',block(s*6.3-.08,s*6.3+.08,h,h+4,z,z+1/3)
            for end in (-16.4,16.4):
                for i in range(16):
                    x = s*(1.5+i*.3+.15)
                    yield 'red',block(x-.15,x+.15,h,h+4,end-.08,end+.08)
                yield 'trim',block(s*1.4-.1,s*1.4+.1,h,h+4,end-.13,end+.13)
                yield 'shutter',block(s*.65-.65,s*.65+.65,h,h+3.4,end-.06,end+.06)
                yield 'diagonal',slope(0,s*1.3,h,h+3.2,end-.14,.08,.2)
            yield 'trim',block(-6.4,6.4,h+3.65,h+3.9,s*16.4-.16,s*16.4+.16)
    for s in (-1,1):
        for i in range(21):
            x = s*(.15+i*.3)
            for z in (-16.4,16.4):
                yield 'red',block(x-.15,x+.15,19,26.5-abs(x),z-.08,z+.08)
        for i in range(90):
            z = -18+i*.4
            if i%2==0:
                yield 'rafter',slope(0,s*8,26.5,18.5,z,.18,.34)
            for j in range(20):
                yield 'kawara',slope(s*j*.4,s*(j+1)*.4,26.84-.4*j,26.44-.4*j,z,.4,.12)
        yield 'trim',slope(0,s*8,26.4,18.4,-18.15,.15,.65)


def members():
    yield 'sea',block(-41,41,-2.4,-2,-28,28)
    yield 'quay',block(-19,19,-2,0,-22,22)
    for s in (-1,1):
        for role,m in rack():
            yield role,m.apply_translation([s*9,0,0])
        for role,m in loft():
            yield role,m.apply_translation([s*29,0,0])
        yield 'stringer',slope(18*s,22*s,-.35,2.65,-4,8,.2)
        for i in range(20):
            x = s*(18.1+i*.2)
            yield 'tread',block(x-.1,x+.1,.15*i,.15*(i+1),-4,4)
