from collections import Counter
from itertools import product

import numpy as np
import pytest

from core.architecture import mannheim_multihalle as hall
from core.architecture.timber_monuments import builder


def test_double_net_preserves_both_pitches_through_the_waist():
    net = hall.Net()
    assert net.inside.sum() == 7675
    for axis, n in [(0, 109), (1, 151)]:
        visited = np.zeros(net.inside.shape, dtype=int)
        for i, j in net.runs(axis):
            visited[i, j+35] += 1
        assert len(list(net.runs(axis))) == n
        np.testing.assert_array_equal(visited, net.inside)
        np.testing.assert_allclose(np.linalg.norm(np.diff(net.p, axis=axis), axis=2), .5, atol=1e-12)
    angle = np.degrees(np.arccos((net.u @ net.v.T)[net.inside]))
    assert 57 < angle.min() < 58 and 122 < angle.max() < 123
    assert net.p[42, 35, 1] > 14 and net.p[119, 35, 1] > 12 and net.p[85, 35, 1] < 6


def developed(mesh):
    """Distances from punch centre to punch centre along bent stock, not chords."""
    v = mesh.vertices.reshape(-1, 2, 12, 3).mean(axis=1)
    left = v[:, [0, 3]].mean(axis=1)
    right = v[:, [1, 2]].mean(axis=1)
    punch = v[:, 4:].mean(axis=1)
    spans = np.stack((right[:-1]-punch[:-1], left[1:]-right[:-1], punch[1:]-left[1:]))
    return np.linalg.norm(spans, axis=2).sum(axis=0)


@pytest.mark.parametrize('axis,station', [(0, 20), (0, 79), (0, 101), (1, 42), (1, 85)])
def test_six_punch_gauge(axis, station):
    net = hall.Net()
    frames = net.frames(station, np.arange(-6, 6), 1) if axis else net.frames(np.arange(12)+station, 2)
    (_, low), (_, high), *blocks = hall.strip(frames, axis, 0)
    for m in (low, high):
        assert m.is_volume and m.body_count == 1 and m.euler_number == 2-24
    assert len(blocks) == 3
    # Only the interval across the re-indexing boundary may differ.
    error = developed(low)-developed(high)
    assert abs(error[5]) > .005
    np.testing.assert_allclose(np.delete(error, 5), 0, atol=1e-12)
    slot = high if axis else low
    stock = slot.vertices.reshape(-1, 2, 12, 3)
    # Centre the punches on the studs instead: still clear, no longer on gauge.
    stock[:, :, 4:] += (frames[:, 0]-stock[:, :, 4:].mean(axis=(1, 2)))[:, None, None]
    assert abs(developed(low)-developed(high)).max() > .002


def specimen():
    net = hall.Net()
    x = net.frames(np.arange(80, 82), 4)
    z = net.frames(80, np.arange(4, 6), 1)
    parts = dict(hall.strip(x, 0, 0))
    parts['blockX'] = parts.pop('cleat')
    parts.update(hall.strip(z, 1, 0))
    parts['blockZ'] = parts.pop('cleat')
    for name, m in hall.hardware():
        m.vertices = m.vertices @ x[0, 1:]+x[0, 0]
        parts[name] = m
    return parts


def check_joint(parts):
    pin = parts['stud'].vertices.reshape(1, 4, 8, 3)
    nut = parts['nut'].vertices.reshape(4, 8, 3)
    axis = (pin[0, 3]-pin[0, 2])/.248
    np.testing.assert_allclose(nut[3], pin[0, 2]+.220*axis, atol=1e-10)
    np.testing.assert_allclose(nut[2], pin[0, 3]-.008*axis, atol=1e-10)
    for i, role in enumerate(hall.LAYERS):
        t = parts[role].vertices[:24].reshape(1, 2, 12, 3)
        for side in (0, 1):
            centre = t[0, side, :4].mean(axis=0)
            np.testing.assert_allclose(centre, (pin[0, 2]+.055*(i+side)*axis).mean(axis=0), atol=1e-10)
        plus, minus, clearance = hall.slot_limits(t, pin)[0]
        assert clearance > .001 and min(plus, minus) > (.010 if i in (0, 3) else .001)
    for block, low, high in [('blockX', 'soffit', 'warp'), ('blockZ', 'weft', 'crown')]:
        faces = parts[block].triangles[[3, 2, 7, 6]]
        beds = np.vstack((parts[low].triangles[-10:-8], parts[high].triangles[-12:-10]))
        assert hall.contact_error(faces, beds).max() < 1e-10


def test_crossing_with_both_shear_blocks():
    joint = specimen()
    check_joint(joint)
    assert all(m.is_volume and m.body_count == 1 for m in joint.values())
    assert joint['stud'].euler_number == 2 and joint['nut'].euler_number == 0


@pytest.mark.parametrize('role,axis', list(product([*hall.LAYERS, 'blockX', 'blockZ', 'stud', 'nut'], range(3))))
def test_slipped_member(role, axis):
    joint = specimen()
    joint[role].apply_translation(.004*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check_joint(joint)


def test_travel_limits_are_tight_and_directional():
    joint = specimen()
    pin = joint['stud'].vertices.reshape(1, 4, 8, 3)
    for name in ('soffit', 'crown'):
        t = joint[name].vertices[:24].reshape(1, 2, 12, 3)
        grain = (t[0, 0, 1]-t[0, 0, 0])/.25
        plus, minus, _ = hall.slot_limits(t, pin)[0]
        assert abs(plus-minus) > .003
        for s, limit in [(1, plus), (-1, minus)]:
            at_wall = pin+s*limit*grain
            assert abs(hall.slot_limits(t, at_wall)[0, 2]) < 1e-12
            assert hall.slot_limits(t, at_wall+s*.0001*grain)[0, 2] < 0


def test_clipped_end_still_accepts_pin_but_loses_travel():
    joint = specimen()
    t = joint['soffit'].vertices[:24].reshape(1, 2, 12, 3)
    grain = (t[0, 0, 1]-t[0, 0, 0])/.25
    pin = joint['stud'].vertices.reshape(1, 4, 8, 3)
    plus, minus, _ = hall.slot_limits(t, pin)[0]
    t[:, :, 6:10] -= grain*(plus-.002)
    after = hall.slot_limits(t, pin)[0]
    np.testing.assert_allclose(after[:2], [.002, minus], atol=1e-10)
    assert after[2] > .001
    with pytest.raises(AssertionError):
        check_joint(joint)


def test_wrong_diagonal_on_twisted_contact_keeps_all_corners():
    joint = specimen()
    block = joint['blockX']
    v = block.vertices.copy()
    block.faces[2:4] = [[0, 4, 1], [4, 5, 1]]
    assert block.is_volume
    np.testing.assert_array_equal(v, block.vertices)
    a, b, c, d = v[[0, 4, 5, 1]]
    assert abs(np.dot(b-a, np.cross(c-a, d-a))) > 1e-8
    with pytest.raises(AssertionError):
        check_joint(joint)


def test_instancing_consumer_may_move_stock_before_next_yield():
    f = hall.Net().frames(np.arange(41, 43), 3)
    stream = hall.strip(f, 0, 0)
    for _ in range(2):
        _, m = next(stream)
        m.apply_translation(-m.vertices[0])
    _, cleat = next(stream)
    np.testing.assert_allclose(cleat.vertices, dict(hall.strip(f, 0, 0))['cleat'].vertices)


def test_closed_glulam_and_shoe_bearings():
    net = hall.Net()
    edge = list(hall.edge(net))
    assert all(m.is_volume and m.body_count == 1 for _, m in edge)
    web = [m for role, m in edge if role == 'web']
    for a, b in zip(web, web[1:]+web[:1]):
        np.testing.assert_allclose(a.vertices[-4:], b.vertices[:4])
    shoes = [m for role, m in edge if role == 'shoe']
    assert len(shoes) == 330
    for m, (p, _, n, _) in zip(shoes, net.rim()):
        heights = (m.vertices-p) @ n
        assert np.count_nonzero(abs(heights+.126) < 1e-9) == 4
        assert heights.max() < -.12599


def test_registered_assembly():
    assert builder('mannheim_multihalle') is hall.members
    counts = Counter(role for role, _ in hall.members())
    assert counts['soffit'] == counts['warp'] == 109
    assert counts['weft'] == counts['crown'] == 151
    assert counts['nut'] == counts['stud'] == 7675
    assert counts['cleat'] == 3774 and counts['diagonal'] == 40
    assert counts['welt']+counts['linen'] == 65 and counts['fork'] == 42
