import pytest
import trimesh

from scripts.drawbridge_plates import export, inspect, reload_parts


@pytest.fixture(scope='module')
def gate(tmp_path_factory):
    path = tmp_path_factory.mktemp('gate') / 'gate.glb'
    export(path)
    parts = reload_parts(path)
    inspect(parts)
    return parts


@pytest.mark.parametrize('role,problem', [('bridge_pin', 'bridge_pin'), ('bridge', 'deck gap'),
                                          ('bridge_socket', 'bridge_socket')])
def test_missing_member(gate, role, problem):
    lost = next(k for k in gate if f'.{role}.' in k)
    with pytest.raises(AssertionError, match=problem):
        inspect({k: m for k, m in gate.items() if k != lost})


def test_unseated_pin_and_obstruction(gate):
    pin = next(k for k in gate if '.bridge_pin.' in k)
    with pytest.raises(AssertionError, match='journal mismatch'):
        inspect({**gate, pin: gate[pin].copy().apply_translation([0, .15, 0])})
    with pytest.raises(AssertionError, match='blocked gate'):
        inspect(dict(gate, plug=trimesh.creation.box()))
