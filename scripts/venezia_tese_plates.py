"""python -m scripts.venezia_tese_plates [--reload]"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from core.architecture import projection
from core.architecture.venezia_tese import members
from .castle_plates import view
from .tenshukaku_plates import COLORS, OUT, export, reload


NAME = 'venezia_tese'
SIZE = (1200, 1200)
PALETTE = dict(
    lagoon='388e98', pile='533029', stringer='864128', bearer='a16236', walk='d4985b',
    heart='c3814d', mast='98401f', plate='673422', knee='df893a', gutter='355259',
    tie='be6532', principal='dc8d47', strut='f4b966', monaco='be5325', stirrup='233741',
    bolt='f8bf65', cotter='d97d24', purlin='804324', rafter='a14f25', sarking='f0c285',
    laterizio='c75832', cotto='df6734', coppo='ac3923', roll='ef955b', ridge='9d3426',
    ivory='fff0ca', oro='ffcb40', rosso='bd171c', staff='5c3229', post='693123',
    keel='622b1d', way='925424', bed='ac5123', port='e7a459', starboard='ffbc62', drift='24a69a',
    futtock='edaa56', floor='ab4521', keelson='bc552e', trenail='e99024',
    garboard='331f1c', strake='ad572c', wale='263d49',
    gunwale='ed9f29', stem='96381f', bank='df9f56', outrigger='9e1816', thole='fed581',
    corsia='bb5f30', spur='ffb828')


def exterior(tri, rgb, roles):
    # The second pass is a reflection of the actual yard about the waterline.
    def project(faces):
        return projection.perspective(faces, [-33, 31, -73], [3, -4.5, -10], *SIZE, hfov=58)[1]

    ids = project(tri)
    pixels = rgb[ids].copy()
    pixels[ids < 0] = (236, 231, 217)
    water = (ids >= 0) & (roles[ids] == 'lagoon')
    solids = roles != 'lagoon'
    reflected = tri[solids]
    reflected[:, :, 1] = 2*tri[~solids, :, 1].max() - reflected[:, :, 1]
    reflection = project(reflected)
    y, x = np.nonzero(water)
    ripple = (3*np.sin(.36*y + .035*x) + 4*np.sin(1.62*y)).astype(int)
    mirror = reflection[(y+ripple).clip(0, SIZE[1]-1), x]
    tint = rgb[solids][mirror]
    tint[mirror < 0] = (206, 227, 224)
    pixels[water] = .65*pixels[water] + .35*tint
    return Image.fromarray(pixels.clip(0, 255).astype('uint8'))


def interior(tri, rgb):
    # Look in over the bow with a real near cut through the rowing frame.
    depth, ids = projection.perspective(tri, [1.8, 7.3, -20], [0, 7.55, -2], *SIZE,
                                         hfov=86, near=4.5)
    haze = .37 * np.minimum(depth/40, 1)[:, :, None]
    pixels = rgb[ids] * (1-haze) + [252, 222, 180] * haze
    pixels[ids < 0] = (236, 231, 217)
    return Image.fromarray(pixels.clip(0, 255).astype('uint8'))


def section(tri, rgb):
    # Cut through an actual frame. The first face beyond the section is an
    # exit (positive Z normal) wherever the cut plane passes through stock.
    faces, src = projection._clip_near(tri, -.50)
    screen = (faces - [0, 7.35, 0]) * [60, -60, -1] + [600, 600, 0]
    with np.errstate(invalid='ignore'):
        depth, ids = projection.raster(screen, *SIZE)
    _, _, nz = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]).T
    cut = nz[ids] > 0
    pixels = rgb[src[ids]].copy()
    pixels[cut] = pixels[cut] * .86 + [52, 27, 8]
    pixels[(ids < 0) | (~cut & (depth < -1))] = (236, 231, 217)
    return Image.fromarray(pixels.clip(0, 255).astype('uint8'))


def joinery(tri, rgb, roles):
    # Explode one cradle and the adjacent frame above it. Shorten the two
    # longitudinal timbers only at existing mesh seams either side of the rib.
    x, _, z = tri.mean(axis=1).T
    cradle = (abs(z) < .5) & np.isin(roles, ['bed', 'port', 'starboard', 'drift'])
    rib = (abs(z-.5) < .12) & np.isin(roles, ['floor', 'futtock', 'trenail'])
    spine = (abs(z-.5) < 1.12) & np.isin(roles, ['keel', 'keelson'])
    keep = (abs(x) < 4) & (cradle | rib | spine)
    parts, names = tri[keep], roles[keep]
    parts[names == 'drift'] += [0, .14, -1.16]
    parts[np.isin(names, ['port', 'starboard'])] += [0, .76, 0]
    parts[~cradle[keep], :, 1] += 2.08
    parts[names == 'keelson', :, 1] += .43
    parts[names == 'trenail', :, 1] += 1.26
    arms = names == 'futtock'
    parts[arms, :, 0] += .43*np.sign(x[keep][arms, None])
    parts[arms, :, 1] += .27
    return view(parts, rgb[keep], [.42, .57, -1], [.04, 4.42, .41], 8.15, SIZE)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{NAME}.glb'
    if '--reload' not in sys.argv:
        COLORS.update(PALETTE)
        export(path, members)
    tri, rgb, roles = reload(path)
    sheet = Image.new('RGB', (1200, 1260), '#222b36')
    for i, (label, render) in enumerate([
        ('exterior', lambda: exterior(tri, rgb, roles)),
        ('interior', lambda: interior(tri, rgb)),
        ('section', lambda: section(tri, rgb)),
        ('joinery', lambda: joinery(tri, rgb, roles)),
    ]):
        image = render()
        image.save(OUT / f'{NAME}-{label}.png')
        x, y = i % 2 * 600, i // 2 * 630
        sheet.paste(image.resize((600, 600), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+15, y+604), f'0{i+1}    /    VENEZIA TESE     {label.upper()}',
                                   font_size=16)
    sheet.save(OUT / f'{NAME}.png')


if __name__ == '__main__':
    main()
