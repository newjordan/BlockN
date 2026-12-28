"""Y-up joinery stock in metres. Each yielded (role, mesh) is removable."""
import numpy as np
import trimesh

from .timberwright import through_bent

_UNIT = trimesh.creation.box()
_U, _V, _W = (_UNIT.vertices + .5).T


def solid(vertices):
    return trimesh.Trimesh(vertices, _UNIT.faces.copy(), process=False)


def block(x0, x1, y0, y1, z0, z1):
    if min(x1-x0, y1-y0, z1-z0) <= 0:
        raise ValueError('empty stock')
    return solid(np.column_stack((x0+(x1-x0)*_U, y0+(y1-y0)*_V, z0+(z1-z0)*_W)))


def wedged_bent(radius, z, foot, head):
    """Shouldered hozo; a pair of opposed tapers fills the mortise above each tongue."""
    seat = head-.65
    left, right, tie = through_bent(radius+.2, z, foot, head, seat,
                                   post_width=.4, depth=.4, rise=.36, tongue=.2)
    yield 'hashira', left
    yield 'hashira', right
    tie.vertices[tie.vertices[:, 1] > seat+.18, 1] = seat+.26
    yield 'nuki', tie
    for sign in (-1, 1):
        for top in (False, True):
            key = block(sign*radius-.2, sign*radius+.2, seat+.26, seat+.36, z-.1, z+.1)
            mask = _V == int(not top)
            key.vertices[mask, 1] = seat+.31+sign*(_U[mask]-.5)*.06
            yield 'kusabi', key


def tokyo(x, y, z, side):
    """Two steps of increasing projection, local eave parallel to X."""
    for i in range(2):
        c = z+side*i*.32
        yield 'masu', block(x-.16, x+.16, y, y+.14, c-.16, c+.16)
        yield 'hijiki', block(x-.11, x+.11, y+.14, y+.32, c-.52, c+.52)
        y += .32


def sori(a, b, run, rise, y, rows=6):
    """Fan-laid hip courses. Equal corner lift and shared hip lines on all four faces."""
    for turn in range(4):
        half, depth = (a, b) if turn%2 == 0 else (b, a)
        count = round(half*4.5)
        for i in range(count):
            u = 2*(i+_U)/count-1
            for j in range(rows):
                t = (j+_W)/rows
                x = u*(half-run*t)
                z = -depth+run*t
                h = y+rise*(.48*t+.52*t*t)+.55*u**8*(1-t)**2
                for _ in range(turn):
                    x, z = -z, x
                yield 'kawara', solid(np.column_stack((x, h+.16*_V, z)))
                if j == 0:
                    yield 'fascia', solid(np.column_stack((x, h-.28+.1*_V, z)))
                if i%2 == 0:
                    # Narrow strip on the same ruled surface as the tile soffit.
                    v = (u-(2*i+1)/count+1)*.27+(2*i+1)/count-1
                    h = y+rise*(.48*t+.52*t*t)+.55*v**8*(1-t)**2
                    xx, zz = v*(half-run*t), -depth+run*t
                    for _ in range(turn):
                        xx, zz = -zz, xx
                    yield 'taruki', solid(np.column_stack((xx, h-.18+.18*_V, zz)))


def mitesaki(x, y, z, side):
    """Three .6 m throws. Each arm carries both an axial and an outboard seat."""
    for step in range(3):
        outer = z+side*.6*step
        for j in range(step+1):
            c = z+side*.6*j
            yield 'masu', block(x-.26, x+.26, y, y+.18, c-.25, c+.25)
            w = .65+.24*step
            yield 'makito', block(x-w, x+w, y+.18, y+.36, c-.19, c+.19)
        yield 'hijiki', block(x-.18, x+.18, y+.36, y+.6,
                              min(z, outer+side*.6)-.28, max(z, outer+side*.6)+.28)
        y += .6


def splice(span, y, z, *, dovetail=False):
    """Two 400 mm square girder halves; vertical ari or keyed stepped kanawa cut."""
    from core.architectural_geometry import extrude_profile
    if dovetail:
        seam = [(-.25,-.2), (-.25,-.07), (.25,-.15), (.25,.15), (-.25,.07), (-.25,.2)]
    else:
        seam = [(.65,-.2), (.65,-.13), (.48,-.13), (.48,0), (-.48,0),
                (-.48,.13), (-.65,.13), (-.65,.2)]
    for s in (-1, 1):
        cut = seam if dovetail else seam[:4]+[(s*.05,0), (s*.05,.08), (-.48,.08)]+seam[5:]
        # A transverse key occupies the jog between the two lap faces.
        m = extrude_profile([(s*span,-.2), *cut, (s*span,.2)], .4)
        if dovetail:
            m.vertices[:] = m.vertices[:, [0, 2, 1]]*[1, 1, -1]
        yield 'ari' if dovetail else 'kanawa', m.apply_translation([0, y+.2, z])
    if not dovetail:
        yield 'komisen', block(-.05, .05, y+.2, y+.28, z-.26, z+.26)
