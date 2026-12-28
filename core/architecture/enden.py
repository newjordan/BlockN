"""Coastal saltworks study: twin wind racks flanking an open boiling shed."""
from .kigumi import block, wedged_bent
from .tatara import bent, roof


def rack():
    # Catch basin below the bamboo screens. Keep posts outside the liner.
    for i in range(18):
        yield 'board', block(-2.7,2.7,0,.12,2*i-18,2*i-16)
    for s in (-1,1):
        yield 'lining', block(s*2.62-.08,s*2.62+.08,.12,.6,-18,18)
        yield 'lining', block(-2.54,2.54,.12,.6,s*17.92-.08,s*17.92+.08)
    yield 'brine', block(-2.54,2.54,.12,.44,-17.84,17.84)
    for i in range(13):
        z = 3*i-18
        for s in (-1,1):
            x = s*3.2
            yield 'ishi', block(x-.45,x+.45,0,.4,z-.45,z+.45)
        for tier in range(3):
            h = 4.4+4*tier
            yield from wedged_bent(3.2,z,h-4,h-.36)
            yield 'beam', block(-3.7,3.7,h-.36,h,z-.2,z+.2)
            if not i:
                continue
            for s in (-1,1):
                x = s*3.2
                brace = block(x+s*.28-.08,x+s*.28+.08,h-3.92,h-3.66,z-3,z)
                brace.vertices[:,1] += 3*(.5+s*(brace.vertices[:,2]-z+1.5)/3)
                yield 'brace', brace
            for j in range(5):
                x = j-2
                yield 'runner', block(x-.09,x+.09,h,h+.18,z-3,z)
            if tier<2:
                # Stagger courses by half a pitch to intercept falling droplets.
                for j in range(24):
                    u = z-3+(j+.25+.5*tier)/8
                    yield 'bamboo', block(-2.36,2.36,h+.18,h+.25,u-.03,u+.03)
                # Suspended split-cane curtains between transverse frames.
                for j in range(32):
                    x = (j-15.5)*.14
                    for k in (5,12,19):
                        u = z-3+(k+.25+.5*tier)/8
                        yield 'cane', block(x-.04,x+.04,h-3.22,h+.18,u-.024,u+.024)
            else:
                for x in (-1,1):
                    for s in (-1,1):
                        yield 'cheek', block(x+s*.29-.04,x+s*.29+.04,h+.18,h+.72,z-3,z)
                        yield 'sole', block(*sorted((x+s*.035,x+s*.25)),h+.18,h+.26,z-3,z)
                    for j in range(6):
                        u = z-3+j*.5
                        yield 'plug', block(x-.035,x+.035,h+.18,h+.26,u,u+.44)
    for z in (-18.04,18.04):
        for x in (-1,1):
            yield 'stop', block(x-.33,x+.33,12.58,13.12,z-.04,z+.04)


def kiln(z):
    # Open stoking mouth on -Z; two corbel courses narrow the span of the pan.
    yield 'hearth', block(-3,3,0,.2,z-1.8,z+1.8)
    for i in range(6):
        y = .2+i*.2
        inset = max(0,i-3)*.16
        for s in (-1,1):
            for j in range(5):
                u = z-1.8+j*.6
                yield 'clay', block(*sorted((s*(2.35-inset),s*3)),y,y+.2,u,u+.6)
        for j in range(10):
            yield 'clay', block(-3+j*.6,-2.4+j*.6,y,y+.2,z+1.2,z+1.8)
    for j in range(15):
        x = (j-7)*.28
        yield 'fuel', block(x-.12,x+.12,.2,.4,z-2.2,z+.8)
    yield 'pan', block(-2.9,2.9,1.4,1.48,z-1.8,z+1.7)
    for s in (-1,1):
        yield 'iron', block(s*2.86-.04,s*2.86+.04,1.48,1.85,z-1.8,z+1.7)
        yield 'iron', block(-2.82,2.82,1.48,1.85,z-.05+s*1.71-.04,z-.05+s*1.71+.04)
    yield 'salt', block(-2.82,2.82,1.48,1.74,z-1.72,z+1.62)


def members():
    yield 'sand', block(-23,23,-.4,0,-21,21)
    for x in (-17,17):
        for role,m in rack():
            yield role,m.apply_translation([x,0,0])
    for z in range(-12,13,3):
        yield from bent(z)
    yield from roof(2,12,13.72,13)
    yield from roof(0,4,16.62,14)
    yield 'ridge', block(-.18,.18,17.14,17.46,-14,14)
    for z in range(-9,10,6):
        yield from kiln(z)
