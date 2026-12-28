"""Canal market below a yagura-mon. Metres, Y up; castle road runs north (+Z)."""
from . import kura, machiya, yatsuhashi
from .garan import place, slope, taikobashi
from .kigumi import block, wedged_bent
from .schema import BuildRequest


def stock(form, seed, dimensions, **parameters):
    from . import build
    w, h, d = dimensions
    result = build(BuildRequest(product=form.PRODUCT, seed=seed, width=w, height=h,
                                depth=d, variant=form.VARIANTS[seed % 2], parameters=parameters))
    roles = {p.id: p.role for p in result.document.placements}
    for part in result.scene.blocks:
        yield roles[part.parameters['primitive_id']], part.mesh.copy()


def plots():
    # Four merchant blocks; narrow fire lanes and short warehouse plots at the ends.
    for bank in (-1, 1):
        for side in (-1, 1):
            for i in range(4):
                seed = 4*(bank+1)+2*(side+1)+i
                if i == 3:
                    depth = 9
                    parts = stock(kura, seed, (6.6, 6.5, depth),
                                  **{'sliding-doors': 'open', 'skirt': 'high-skirt'})
                else:
                    depth = 18 + seed % 5
                    parts = stock(machiya, seed, (6.6, 6, depth), loft=True, variation=.75,
                                  shutters='closed' if seed % 3 == 1 else 'open')
                yield from place(parts, side*(10+i*7), bank*(14+depth/2), 1-bank)


def canal():
    yield 'bed', block(-37, 37, -2.2, -1.5, -7.4, 7.4)
    yield 'water', block(-37, 37, -.82, -.8, -7.4, 7.4)
    for s in (-1, 1):
        a, b = sorted((s*8.6, s*38))
        yield 'road', block(-37, 37, -2.2, 0, a, b)
        a, b = sorted((s*7.4, s*8.6))
        # Leave six metres for the arch abutment; break bond every course.
        for i in range(5):
            cuts = [3] + [4+i%2+j*2 for j in range(16)] + [37]
            for u, v in zip(cuts, cuts[1:]):
                for x, y in ((u, v), (-v, -u)):
                    yield 'ishi', block(x, y, -2+.4*i, -1.6+.4*i, a, b)
    yield from taikobashi()
    for x in (-24, 24):
        parts = stock(yatsuhashi, int(x+25), (4, 1.5, 14.8), crossing='five-flight')
        for role, mesh in place(parts, x, 0):
            yield role, mesh.apply_translation([0, -1.5, 0])


def yaguramon():
    """Three wedged portal frames carry a projecting shuttered watch room."""
    for z in (-2, 0, 2):
        for x in (-3, 3):
            yield 'pad', block(x-.42, x+.42, 0, .3, z-.42, z+.42)
        yield from wedged_bent(3, z, .3, 4.8)
    for x in (-3, 3):
        yield 'girder', block(x-.21, x+.21, 4.8, 5.16, -3, 3)
    for i in range(11):
        z = (i-5)*.57
        yield 'joist', block(-5, 5, 5.16, 5.44, z-.11, z+.11)
    for i in range(40):
        x = -5+i*.25
        yield 'deck', block(x, x+.25, 5.44, 5.54, -3, 3)
    for z in (-2.6, 2.6):
        for x in range(-4, 5, 2):
            yield 'post', block(x-.14, x+.14, 5.54, 8.54, z-.14, z+.14)
            if x == 4 or (z > 0 and x == 2):
                continue  # rear ladder door
            for a, b in ((5.54, 6.55), (7.65, 8.54)):
                yield 'plaster', block(x+.14, x+1.86, a, b, z-.08, z+.08)
            for j in range(9):
                u = x+.24+j*.19
                yield 'renji', block(u, u+.07, 6.55, 7.65, z-.06, z+.06)
        yield 'plate', block(-5.5, 5.5, 8.54, 8.84, z-.16, z+.16)
    for x in (-4, 4):
        yield 'plaster', block(x-.09, x+.09, 5.54, 8.84, -2.46, 2.46)
    for x in range(-4, 5, 2):
        yield 'beam', block(x-.14, x+.14, 8.84, 9.14, -2.6, 2.6)
        yield 'king', block(x-.13, x+.13, 9.14, 10.16, -.13, .13)
    yield 'ridge', block(-5.5, 5.5, 10.16, 10.365, -.15, .15)
    for s in (-1, 1):
        def pitch(x, z):
            return 10.44-.5*abs(z)
        a, b = sorted((0, s*4))
        for i in range(23):
            x = -5.5+i*.5
            yield slope('rafter', x-.07, x+.07, a, b, pitch, .16)
        for i in range(44):
            x = -5.5+i*.25
            for j in range(10):
                z = a+j*.4
                yield slope('kawara', x, x+.25, z, z+.4, lambda u,v: pitch(u,v)+.16, .13)
    for x in (2.55, 3.45):
        yield 'stile', block(x-.06, x+.06, 0, 6.3, 3, 3.12)
    for i in range(1, 19):
        y = i*5.54/18
        yield 'rung', block(2.61, 3.39, y-.08, y, 3, 3.12)


def members():
    yield from canal()
    yield from place(yaguramon(), 0, 18)
    yield from plots()
