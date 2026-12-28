"""Shirakawa valley silk farms. Y up, ridge along Z; dimensions in metres."""
from .kigumi import block, wedged_bent


SITES = ((0, 0, 5), (-19, -11, 3), (19, -9, 4), (-19, 14, 4), (19, 16, 3))


def slope(side, a, b, depth, thickness, front, back):
    m = block(*sorted((side*a, side*b)), depth, depth+thickness, front, back)
    m.vertices[:, 1] += 13 - 1.5*abs(m.vertices[:, 0])
    return m


def binding(x, y, z):
    # Three turns wrap the back of the principal and face of the collar.
    for dx in (-.064, 0, .064):
        a = x+dx-.026
        low = y-.32-1.5*dx*(1 if x>0 else -1)
        high = low+.62
        for k in (low-.04, high):
            yield 'rope', block(a,a+.052,k,k+.04,z-.18,z+.42)
        for k in (z-.18,z+.38):
            yield 'rope', block(a,a+.052,low,high,k,k+.04)


def farmhouse(n):
    end = 2.4*n
    for i in range(-n,n+1):
        z = 2.4*i
        yield from wedged_bent(6,z,.32,3.58)
        yield 'summer', block(-6.35,6.35,3.58,4,z-.2,z+.2)
        for s in (-1,1):
            x = 6*s
            yield 'pad', block(x-.4,x+.4,0,.32,z-.4,z+.4)
            # Sloping hardwood shoe closes the triangle under the blade heel.
            shoe = block(*sorted((5.6*s,6*s)),4,4.01,z-.14,z+.14)
            v = shoe.vertices
            mask = v[:,1]>4
            v[mask,1] = 13.01-1.5*abs(v[mask,0])
            yield 'shoe', shoe
            yield 'blade', slope(s,0,6,.01,.54,z-.14,z+.14)
        for r, y in ((4,7.28),(2,10.28)):
            yield 'collar', block(-r-.32,r+.32,y-.16,y+.16,z+.14,z+.38)
            for s in (-1,1):
                yield from binding(s*r,y,z)

    for s in (-1,1):
        for i in range(2*n):
            z = -end+i*2.4+.2
            for j in range(10):
                a = z+j*.2
                yield 'siding', block(6*s-.06,6*s+.06,.32,3.58,a,a+.198)
        for j in range(14):
            x = .5*j
            yield 'batten', slope(s,x,x+.12,.55,.14,-end-1,end+1)
        for k in range(8*n+4):
            z = -end-.9+.6*k
            yield "spar", slope(s,0,7,.69,.18,z-.065,z+.065)
        for j in range(14):
            for k in range(8*n+4):
                z = -end-1.2+.6*k
                role = ('reed','straw','reed','rush')[(j*7+k*13+k//3)%4]
                thickness = .82 if not j else .82+.012*(k%4)
                yield role, slope(s,j*.5,(j+1)*.5,.87,thickness,z,z+.6)
        saddle = slope(s,0,.32,1.69,.34,-end-1.2,end+1.2)
        v = saddle.vertices
        v[v[:,1]+1.5*abs(v[:,0])>14.8,1] = 15.03
        yield "ridge", saddle
        # Ventilated end screens with three bands of recessed mullioned lights.
        z = s*(end+.54)
        for j in range(-24,24):
            a = j*.25
            top = 13-1.5*max(abs(a),abs(a+.25))
            for y in (0,4,7.44,10.44):
                if top<=y or (not y and abs(a+.125)<1):
                    continue
                b = min(top,{0:4,4:7.44,7.44:10.44,10.44:13}[y])
                if b-y>2 and abs(a+.125)<(3 if y<7 else 1.5):
                    yield 'panel', block(a,a+.25,y,y+.65,z-.06,z+.06)
                    yield 'lattice', block(a,a+.065,y+.65,y+1.9,z-.05,z+.05)
                    y += 1.9
                yield 'panel', block(a,a+.25,y,b,z-.06,z+.06)
    for i in range(-n,n+1):
        yield 'cap', block(-.4,.4,15.03,15.17,i*2.4-.12,i*2.4+.12)

    # Aligned ladder wells between successive bents, with clear central aisles.
    for count, y, base in ((23,4,0),(13,7.44,4.1),(5,10.44,7.54)):
        for j in range(-count,count):
            spans = ((-end-.46,.4),(2.2,end+.46)) if -2<=j<2 else ((-end-.46,end+.46),)
            for a,b in spans:
                yield 'board', block(j*.25,(j+1)*.25,y,y+.1,a,b)
        for x in (-.4,.4):
            yield 'ladder', block(x-.045,x+.045,base,y+.1,.45,.54)
        for j in range(1,round((y-base)/.3)+1):
            h = base+j*.29
            yield 'rung', block(-.355,.355,h,h+.05,.46,.53)
        if count>5:
            for s in (-1,1):
                x = s*(count*.25-1.4)
                for j in range(-n,n):
                    z = 2.4*j+1.2
                    for dx in (-.4,.4):
                        for dz in (-.8,.8):
                            yield 'rack', block(x+dx-.04,x+dx+.04,y+.1,y+1.3,z+dz-.04,z+dz+.04)
                    for h in (.35,.78,1.21):
                        yield 'tray', block(x-.36,x+.36,y+h,y+h+.06,z-.93,z+.93)


def members():
    yield 'field', block(-30,30,-.38,0,-24,28)
    for x,z,n in SITES:
        for role,m in farmhouse(n):
            yield role,m.apply_translation((x,0,z))
