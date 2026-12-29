"""Hamamatsu festival palace study. Seven rising kite sails above bridle grids, Y up."""
from .woolhall import block, cut_stock, brace
from .garan import slope


def hub():
    """Sandwich four stopped tongues; each tusk widens outboard towards its head."""
    grid = [-1,-.75,-.55,-.4,-.24,-.12,.12,.24,.4,.55,.75,1]
    def rake(m):
        for d in (0,2):
            p = m.vertices[:,d]
            mask = abs(abs(p)-.75)<1e-8
            p[mask] *= 1+.1*m.vertices[mask,1]
        return m
    def cheek(i,j,k):
        a,b = sorted((abs(i-5),abs(k-5)))
        return not (a==0 and b==4 or j==1 and a<=1 and b>=3)
    for sign in (-1,1):
        y = [-.6,-.23,0] if sign<0 else [0,.23,.6]
        yield 'lower' if sign<0 else 'upper', rake(cut_stock(grid,y,grid,
            lambda i,j,k: cheek(i,j if sign<0 else 1-j,k)))
    for turn in range(4):
        tongue = cut_stock([.4,.55,.75,1,3],[-.35,-.23,.23,.35],
                           [-.32,-.24,-.12,.12,.24,.32],
                           lambda i,j,k: i==3 or j==1 and 1<=k<=3 and not (i==1 and k==2))
        for role,m in [('tongue',tongue),('tusk',block(.55,.75,-.88,.88,-.12,.12))]:
            rake(m)
            for _ in range(turn):
                m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
            yield role,m


def sail(x,z):
    return 6+8*(x/15)**2+20*(z/33)**2


def wing(h,ink):
    joint = list(hub())
    for x in range(-12,13,6):
        for z in range(-30,31,6):
            for role,m in joint:
                yield role,m.copy().apply_translation((x,h,z))
            if abs(x)==12 or (x==0 and z%12==0):
                yield 'pad',block(x-.86,x+.86,-.2,.5,z-.86,z+.86)
                yield 'mast',block(x-.44,x+.44,.5,h-.6,z-.44,z+.44)
                for s in (-1,1):
                    yield 'knee',brace(x,h-3,z,s*2.4,2.65)
            yield 'stem',block(x-.34,x+.34,h+.6,h+5,z-.34,z+.34)
            for sx in (-1,1):
                for sz in (-1,1):
                    rise = sail(x+3*sx,z+3*sz)-5.64
                    m = brace(x,h+5,z,3*sx,rise)
                    m.vertices[:,2] += 3*sz*(m.vertices[:,1]-h-5)/rise
                    yield 'bridle',m
    for x in range(-15,16,6):
        for z in range(-33,33):
            yield slope('spar',x-.16,x+.16,z,z+1,lambda X,Z:h+sail(x,Z)-.64,.4)
    for z in range(-33,34):
        for x in range(-15,15):
            yield slope('batten',x,x+1,z-.08,z+.08,lambda X,Z:h+sail(X,z)-.24,.24)
            if z==33:
                continue
            # Nested lozenges and a contrasting sun on the festival paper.
            u,v = abs(x+.5),abs(z+.5)
            r = u+v*.48
            dye = ('sun' if u*u+v*v<36 else 'paper' if 10<r<12 else
                   'gold' if 13<r<14 or u>14 or v>32 else ink if r<20 else 'indigo')
            yield slope(dye,x,x+1,z,z+1,lambda X,Z:h+sail(X,Z),.13)
    for z in range(-33,33):
        for k in range(3):
            yield 'board',block(-15,15,-.42,-.2,z+k/3,z+k/3+.33)
        for s in (-1,1):
            for i in range(8):
                x = s*(5+.76*i)
                y = .36*i
                yield 'bench',block(x-.38,x+.38,y,y+.2,z,z+1)
                if z%2==0:
                    yield 'foot',block(x-.14,x+.14,-.2,y,z,z+.22)
            x = s*14.6
            for k in range(4):
                yield 'rail',block(x-.06,x+.06,-.2,1.3,z+k/4,z+k/4+.09)
            yield 'nuki',block(x-.15,x+.15,1.3,1.5,z,z+1)


def members():
    for i in range(-3,4):
        for role,m in wing(26-4*abs(i),'jade' if i%2 else 'vermilion'):
            yield role,m.apply_translation((34*i,0,3*i*i))
