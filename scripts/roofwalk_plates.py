from types import SimpleNamespace
from core.architecture.gameplay import walk
from core.architecture.voxels import voxelize_parts
from scripts.newel_plates import REQUEST, OUT, trimesh, np


def grid_for(path):
    scene = trimesh.load_scene(path, process=False)
    parts = [SimpleNamespace(mesh=m) for m in scene.dump()]
    return voxelize_parts(parts, parts, player='giant')


def patrol(grid):
    # Start inside the first-floor chamber, not on a convenient roof cell.
    seed = np.floor(([3, 5.6, -1] - np.array(grid.origin))/grid.pitch).astype(int)
    route = walk(grid, 'giant', seeds=[seed], jumps=False)
    points = grid.origin + (route.nodes[route.reached]+[.5, 0, .5])*grid.pitch
    counts = []
    for y in (5.29, 10.94, 17.7):
        for x in (-3, 3):
            counts.append(np.sum((abs(points-[x, y, -1]) < [.6, grid.pitch, .6]).all(1)))
    assert min(counts), f'chamber disconnected: {counts}'
    roof = points[abs(points[:, 1]-24.04) < .1]
    for x, z in ((7, 3), (-7, 3), (0, -3.5), (0, 9.5)):
        counts.append(np.sum((abs(roof[:, [0, 2]]-[x, z]) < .6).all(1)))
    assert min(counts), f'parapet disconnected: {counts}'
    return len(roof)


if __name__ == '__main__':
    from scripts.newel_plates import (sys, build, BuildRequest, export_mesh_artifact,
                                     Image, ImageDraw, geometry, view)
    path = OUT/'roofwalk.glb'
    if '--reload' not in sys.argv:
        result = build(BuildRequest(**REQUEST))
        assert not result.quality.counts['fail']
        print([c.message for c in result.quality.checks if c.status != 'pass'])
        export_mesh_artifact(result.scene, path)
    print(patrol(grid_for(path)), 'reachable wall-head cells')
    sheet = Image.new('RGB', (1400, 1380), '#23272a')
    for col, name in enumerate(('newel', 'roofwalk')):
        tri, rgb, bounds = geometry(OUT/f'{name}.glb')
        print(name, len(bounds), len(tri))
        for row, (label, eye, center, span, cut) in enumerate([
            ('exterior', [-.68, .89, -1], [0, 21, 3], 39, None),
            ('interior', [-.35, .22, -1], [3, 24, 3], 16, (2, 2.96)),
            ('section', [-1, 0, 0], [3, 22, 3], 25, (0, 3.45)),
        ]):
            im = view(tri, rgb, eye, center, span, (1400, 850), cut)
            im.save(OUT/f'{name}-patrol-{label}.png')
            sheet.paste(im.resize((700, 425), Image.Resampling.LANCZOS), (700*col, 460*row))
            ImageDraw.Draw(sheet).text((700*col+15, 460*row+430), f'{name} / {label}', font_size=18)
    sheet.save(OUT/'roofwalk.png')
