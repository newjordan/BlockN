import pytest

from core.architecture.voxels import voxelize_parts
from scripts.newel_plates import REQUEST, BuildRequest, build, np
from scripts.roofwalk_plates import patrol


@pytest.fixture(scope='module')
def keep():
    result = build(BuildRequest(**REQUEST))
    assert not result.quality.counts['fail']
    return result


def test_hood_bearings(keep):
    def boxes(role):
        return [b.mesh.bounds.copy() for p, b in zip(keep.document.placements, keep.scene.blocks)
                if p.role == role]

    post, = boxes('hood_post')
    tree, = boxes('hood_tree')
    braces = boxes('hood_brace')

    def check():
        assert len(braces) == 2, 'missing knee'
        assert post[1, 1] == pytest.approx(tree[0, 1]), 'unseated tree'
        for brace in braces:
            assert brace[1, 1] == pytest.approx(tree[0, 1]), 'unseated knee'
            assert min(abs(brace[:, 2]-3)) == pytest.approx(.18)

    check()
    tree[:, 1] += .3
    with pytest.raises(AssertionError, match='unseated tree'):
        check()
    tree[:, 1] -= .3
    braces.pop()
    with pytest.raises(AssertionError, match='missing knee'):
        check()


def test_patrol_lost_when_upper_flight_sealed(keep):
    grid = voxelize_parts(keep.scene.blocks, keep.document.placements, player='giant')
    assert patrol(grid) > 0
    lo, hi = np.floor((np.array([[.45, 19, .25], [6, 19.5, 5.8]])-grid.origin)/grid.pitch).astype(int)
    grid.labels[tuple(slice(a, b) for a, b in zip(lo, hi))] = 1
    with pytest.raises(AssertionError, match='parapet disconnected'):
        patrol(grid)
