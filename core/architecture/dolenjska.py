"""Dolenjska harvest court. Six imagined monumental toplarji, Y up in metres."""
from .akita import rod
from .kigumi import block, wedged_bent
from .woolhall import cut_stock


def rack(slide=0, locked=True):
    """Eight rails share a pair of comb posts. Index adjoining bays together after pulling pins."""
    if abs(slide)>.14 or locked and slide not in (-.14,0,.14):
        raise ValueError('outside travel or off index')
    levels = [.75+i*.5 for i in range(8)]
    ys = [0,*(y+d for y in levels for d in (-.1,-.04,.04,.1)),4.4]
    for z in (-2.5,2.5):
        yield 'comb',cut_stock([-.25,-.09,.09,.25],ys,[z-.25,z-.04,z+.04,z+.25],
            lambda i,j,k:not (i==1 and j%4 or j%4==2 and k==1))
    holes = [z+d for z in (-2.5,2.5) for d in (-.14,0,.14)]
    zs = [-3,*(z+d for z in holes for d in (-.04,.04)),3]
    for h in levels:
        yield 'rail',cut_stock([-.09,.09],[h-.1,h-.04,h+.04,h+.1],
            [z+slide for z in zs],lambda i,j,k:j!=1 or not k%2)
        if locked:
            for z in (-2.5,2.5):
                yield 'pin',block(-.36,.36,h-.04,h+.04,z-.04,z+.04)


def roof():
    for s in (-1,1):
        def point(r,z):
            return s*r,11-1.4*r,z
        for z in range(-11,12):
            yield 'rafter',rod(point(0,z),point(7.5,z),.14)
        for r in (0,3,6):
            if r or s==1:
                yield 'purlin',rod((s*r,10.72-r*1.4,-12),(s*r,10.72-r*1.4,12),.18)
        for i in range(50):
            for j in range(72):
                z = (j-36)/3
                m = block(.15*i,.15*(i+1),11.25,11.34,z,z+1/3)
                m.vertices[:,1] -= 1.4*m.vertices[:,0]
                if s<0:
                    m.apply_scale([-1,1,1])
                yield ('fir' if (j*7+i)%5 else 'larch'),m
        z = s*9
        for t in (-1,1):
            yield 'barge',rod((0,11.25,s*12),(t*7.6,.61,s*12),.21)
            for j in range(-10,11):
                x = j*.55
                # Clip diagonal fretwork to the sloping verge.
                rise = min((10.6-1.4*t*x)/1.7,(10.6+1.4*t*x)/.3)
                yield 'lace',rod((x,.1,z+t*.12),(x+t*rise/2,.1+rise,z+t*.12),.075)
        yield 'finial',rod((0,10.5,s*11),(0,13,s*11),.17)
        yield 'gold',rod((0,12,s*11),(0,12.55,s*11),.35)
    for z in (-9,-3,3,9):
        for x in range(-6,7,3):
            yield 'king',block(x-.16,x+.16,0,10.6-abs(x)*1.4,z-.16,z+.16)
            if x:
                yield 'strut',rod((x,.1,z),(x/2,10.55-abs(x)*.7,z),.13)


def tower(n):
    for k in range(n):
        h = 5*k
        for z in (-9,-3,3,9):
            yield from wedged_bent(5,z,h+(.15 if k else 0),h+4.4)
            yield 'tie',block(-6.5,6.5,h+4.4,h+4.8,z-.32,z+.32)
            for s in (-1,1):
                yield 'knee',rod((s*5,h+1,z),(s*2,h+4.4,z),.16)
                for r,m in rack():
                    if k and r=="comb":
                        m.vertices[m.vertices[:,1]==0,1] = .15
                    yield r,m.apply_translation([s*6,h,z])
        for x in (-6,-3,0,3,6):
            yield 'runner',block(x-.25,x+.25,h+4.8,h+5,-12,12)
        for j in range(80):
            z = -12+j*.3
            if 34<=j<46 and k<n-1:
                for a,b in ((-6.5,.3),(2.7,6.5)):
                    yield 'board',block(a,b,h+5,h+5.15,z,z+.3)
            else:
                yield 'board',block(-6.5,6.5,h+5,h+5.15,z,z+.3)
        if k<n-1:
            for x in (.5,2.5):
                yield 'ladder',rod((x,h,1.5),(x,h+5.8,-1.5),.08)
            for j in range(1,18):
                z = 1.5-j*.16
                yield 'rung',rod((.5,h+j*.16*5.8/3,z),(2.5,h+j*.16*5.8/3,z),.065)
    for r,m in roof():
        yield r,m.apply_translation([0,5*n+.15,0])


def members():
    for z in (0,32):
        for x in (-22,0,22):
            for r,m in tower(3+(x==0)+(z==32)):
                yield r,m.apply_translation([x,0,z])
            if z:
                for d in (-2,2):
                    yield 'bridge',block(x+d-.16,x+d+.16,4.6,5,11,21)
                for j in range(32):
                    yield 'board',block(x-2.4,x+2.4,5,5.15,12+j/4,12.25+j/4)
            if x:
                c = x/2
                for d in (-6,6):
                    for t in (-1,1):
                        a = z+d+t*1.5
                        yield 'bridge',block(c-5,c+5,4.6,5,a-.16,a+.16)
                    for j in range(36):
                        yield 'board',block(c-4.5+j/4,c-4.25+j/4,5,5.15,z+d-2,z+d+2)
