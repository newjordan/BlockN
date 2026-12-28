import numpy as np
import pytest

from core.architecture.renritsu import members


@pytest.fixture(scope='module')
def stock():
    return [(role, m.bounds) for role, m in members()]


def patrol(boxes, y):
    # Sweep a metre-wide, two-metre-high body; union the supporting intervals
    # on three parallel lines so even short gaps in thresholds break the walk.
    for start, end, axis in (([4, 0], [40, 0], 0), ([40, 0], [40, 36], 2),
                             ([0, 36], [40, 36], 0), ([0, 4], [0, 36], 2),
                             ([4, 0], [4, 4], 2), ([0, 4], [4, 4], 0)):
        a, b = np.insert(start, 1, y).astype(float), np.insert(end, 1, y+2).astype(float)
        a[2-axis] -= .5
        b[2-axis] += .5
        lo, hi = boxes.transpose(1, 0, 2)
        if ((np.minimum(hi, b)-np.maximum(lo, a))>1e-6).all(1).any():
            return False
        for cross in np.linspace(a[2-axis], b[2-axis], 3):
            under = (abs(hi[:, 1]-y)<1e-6) & (lo[:, 2-axis]<=cross) & (hi[:, 2-axis]>=cross)
            edge = a[axis]
            for left, right in sorted(boxes[under, :, axis].tolist()):
                if left <= edge+1e-6:
                    edge = max(edge, right)
            if edge < b[axis]-1e-6:
                return False
    return True


@pytest.mark.parametrize('y', [7, 11])
def test_two_patrol_loops_and_breach(stock, y):
    boxes = np.array([box for _, box in stock])
    assert patrol(boxes, y)
    damaged = np.array([box for role, box in stock if not
                        (role == 'board' and box[0, 0] < 22 < box[1, 0] and
                         box[0, 2] < 0 < box[1, 2] and np.isclose(box[1, 1], y))])
    assert not patrol(damaged, y)
    assert not patrol(np.vstack((boxes, [[[9, y, -1], [11, y+2, 1]]])), y)
