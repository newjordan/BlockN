import pytest
import trimesh

from scripts.barbican_plates import export, inspect, reload_parts


@pytest.fixture(scope='module')
def gate(tmp_path_factory):
    path = tmp_path_factory.mktemp('barbican') / 'gate.glb'
    export(path)
    parts = reload_parts(path)
    inspect(parts)
    return parts


def test_blocked_turn(gate):
    plug = trimesh.creation.box().apply_translation([-4, 1, -12])
    with pytest.raises(AssertionError, match='blocked passage'):
        inspect(dict(gate, obstruction=plug))


def test_lost_stair(gate):
    top = max((k for k in gate if '.stair.' in k), key=lambda k: gate[k].centroid[1])
    with pytest.raises(AssertionError, match='flight'):
        inspect({k: m for k, m in gate.items() if k != top})


def test_shifted_key(gate):
    key = max((k for k in gate if '.gate_arch.' in k and gate[k].centroid[0] < -4),
              key=lambda k: gate[k].centroid[1])
    with pytest.raises(AssertionError, match='open joint'):
        inspect({**gate, key: gate[key].copy().apply_translation([0, .15, 0])})
