"""Exercise four programmes and deliberately break their shared joints."""
from copy import deepcopy
from math import dist

import pytest

from core.architecture import BuildDocument, BuildRequest, build, describe_product, roll_request
from core.architecture.construction import construction_report
from core.architecture.rainkeep import PRODUCT as KEEP
from core.architecture.rainquay import PRODUCT as HARBOUR
from core.architecture.rainwright import CROSSING, FORMS, PALACE, Rainwright, rule_checks
from core.architecture.service import author_document


@pytest.fixture(scope='module', params=[(CROSSING, 'firelily'), (PALACE, 'kingfisher'),
                                        (HARBOUR, 'kingfisher'), (KEEP, 'firelily')])
def example(request):
    product, variant = request.param
    return build(dict(product=product, variant=variant, detail='concept', seed=12))


def test_walkable_collectors_compile_and_replay(example):
    d = example.document
    assert example.quality.status == 'pass', [c.code for c in example.quality.checks if c.status == 'fail']
    assert d.request.style == 'fantasy'
    assert BuildDocument.from_dict(d.to_dict()).fingerprint() == d.fingerprint()
    report = construction_report(d, example.quality)
    assert 'rainbell-catchments' in report['traditions']
    assert {'rainwright.roof_fall', 'rainwright.pipe_fit', 'rainwright.procession',
            'rainwright.spillway', 'rainwright.rib_seating', 'rainwright.collector_seats'} <= {
        c['code'] for c in report['checks'] if c['status'] == 'pass'}
    assert all(b.mesh.is_watertight and b.mesh.is_winding_consistent and b.mesh.volume > 0
               for b in example.scene.blocks)
    assert d.metadata['rainwright_rules']['block_count']['total'] == len(d.placements)
    if d.request.product == KEEP:
        assert {'potters', 'glaziers', 'roofers', 'joiners', 'metalworkers'} <= report['castle_trades'].keys()
        assert sum(report['castle_trades'].values()) == len(d.placements)
    # Every outer chord of a tile is a full bed for the next one. Measure
    # compiled mesh vertices, not the author's polar table or rule report.
    panels = {(p.parameters['bell'], p.parameters['course'], p.parameters['strip']): b.mesh.vertices
              for p, b in zip(d.placements, example.scene.blocks) if p.role in ('funnel', 'scale', 'glint')}
    report_area = sum(c['projected_m2'] for c in report['catchments'])
    assert sum(c['tiles'] for c in report['catchments']) == len(panels)
    # The two flattened triangles keep all four boundary lengths AND the
    # shared diagonal of every compiled piece assigned to the same mould.
    kiln = report['kiln']
    assert not kiln['unmeasured'] and 0 < len(kiln['templates']) < len(panels)
    assigned = set()
    for row in kiln['templates']:
        flat = row['flat_mm']
        for course, strip, pid in row['placements']:
            assert pid not in assigned
            assigned.add(pid)
            cut = panels[row['collector'], course, strip][4:]
            for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]:
                assert abs(dist(cut[a], cut[b]) * 1000 - dist(flat[a], flat[b])) < .002
    assert assigned == {p.id for p in d.placements if p.role in ('funnel', 'scale', 'glint')}
    rim_area = 0.
    for bell in d.metadata['rainwright_rules']['collectors']:
        # Independent shoelace measurement of the two boundary polygons.
        for k, corner, sign in ((bell['bands'] - 1, 7, 1), (0, 4, -1)):
            ring = [panels[bell['name'], k, j][corner] for j in range(bell['strips'])]
            rim_area += sign * sum(u[0] * v[2] - v[0] * u[2] for u, v in zip(ring, ring[1:] + ring[:1])) / 2
        for j in range(bell['strips']):
            strip = [panels[bell['name'], k, j] for k in range(bell['bands'])]
            for a, b in zip(strip, strip[1:]):
                assert dist(a[7], b[4]) < 1e-5
                assert dist(a[6], b[5]) < 1e-5
                assert b[7, 1] > a[7, 1]
    assert report_area == pytest.approx(rim_area, abs=.0005)


def test_damage_is_detected_without_document_metadata(example):
    doc = deepcopy(example.document)
    doc.metadata.clear()
    faults = [('boot', 'collector_seats'), ('glint', 'roof_fall'), ('leader', 'pipe_fit'), ('stair', 'procession'),
              ('keel', 'rib_seating'), ('fork', 'rib_seating'), ('spout', 'spillway'), ('curb', 'spillway')]
    if doc.request.product == CROSSING:
        faults.extend((('bow', 'bow_joints'), ('plank', 'procession')))
    if doc.request.product == KEEP:
        faults.extend((('wheel_step', 'spiral'), ('wall_walk', 'spiral'),
                       ('helical_string', 'stair_beds'), ('wheel_seat', 'stair_beds'),
                       ('chamber_board', 'chamber_floor')))
    if doc.request.product == HARBOUR:
        faults.extend((('loft_step', 'loft_access'), ('trimmer', 'loft_access'),
                       ('threshold', 'market_access'), ('quay', 'procession'), ('plank', 'canal_links')))
    for role, diagnosis in faults:
        p = next(p for p in doc.placements if p.role == role)
        x, y, z = p.position
        p.position = (x + .09, y, z) if role == 'threshold' else (x, y + .09, z)
        assert diagnosis in {k for k, ok, *_ in rule_checks(doc, FORMS[doc.request.product]) if not ok}
        p.position = x, y, z
    # Plug the nominally hollow pipe with a foreign block. Neither changing
    # metadata nor just counting the leader courses should make it pass.
    plug = deepcopy(next(p for p in doc.placements if p.role == 'stair'))
    plug.id = 'stray_block'
    x, y, z = next(p.position for p in doc.placements if p.parameters.get('construction') == 'sump centre')
    plug.position, plug.dimensions = (x, y + 2, z), (.22, .22, .22)
    doc.placements.append(plug)
    failed = {k: ids for k, ok, _, _, ids in rule_checks(doc, FORMS[doc.request.product]) if not ok}
    assert plug.id in failed['spillway']


def test_crossing_adds_complete_spans_and_zero_variation_is_canonical():
    def request(width, seed):
        return BuildRequest(product=CROSSING, width=width, seed=seed, parameters={'variation': 0})

    small = author_document(request(38, 1))
    assert small.placements == author_document(request(38, 5)).placements
    wide = author_document(request(62, 1))
    for doc, n in ((small, 3), (wide, 7)):
        rules = doc.metadata['rainwright_rules']
        assert rules['spans'] == n and len(rules['collectors']) == n + 1
        assert rules['pitch'] <= 9
        assert sum(p.role == 'landing' for p in doc.placements) == n + 1
        assert all(ok for _, ok, *_ in rule_checks(doc, FORMS[CROSSING]))


def test_rolls_are_explicit_and_bad_orders_fail():
    for product in FORMS:
        assert describe_product(product)['architect_id'] == 'rainwright'
        assert roll_request(product, 54) == roll_request(product, 54)
        assert roll_request(product, 54).parameters != roll_request(product, 55).parameters
    for params in ({'petals': 7}, {'twist': -.4}, {'twist': True}, {'wind': 'east'}):
        with pytest.raises(ValueError):
            Rainwright(BuildRequest(product=PALACE, parameters=params)).compose()


def test_harbour_partitions_whole_lots_and_places_each_crossing():
    for depth, bridges, plots in ((32., 1, 6), (52., 3, 12)):
        d = author_document(dict(product=HARBOUR, depth=depth, seed=23, parameters={'bridges': bridges}))
        plan = d.metadata['rainwright_rules']
        assert len(plan['plots']) == plots
        assert len(plan['bridge_stations']) == bridges
        assert sum(p.role == 'threshold' for p in d.placements) == plots - 2
        assert {p['facing'] for p in plan['plots']} == {'west', 'east'}
        assert all(ok for _, ok, *_ in rule_checks(d, FORMS[HARBOUR]))


@pytest.mark.parametrize('width, hand, direction', [(36, 'east', 1), (46, 'west', -1)])
def test_spiral_tracks_radius_and_unwinds_to_the_open_gallery(width, hand, direction):
    d = author_document(dict(product=KEEP, width=width, depth=width + 1, seed=11,
                             parameters={'hand': hand, 'variation': 0}))
    rules = d.metadata['rainwright_rules']
    treads = [p for p in d.placements if p.role == 'wheel_step']
    assert rules['facets'] == (16 if width == 36 else 20)
    assert len(treads) == (rules['flights'] + 1) * rules['steps_per_flight']
    assert direction * treads[0].position[0] > 0 > direction * treads[-1].position[0]
    d.metadata.clear()
    assert all(ok for _, ok, *_ in rule_checks(d, FORMS[KEEP]))
    obstruction = deepcopy(next(p for p in d.placements if p.role == 'stair'))
    p = treads[len(treads) // 2]
    obstruction.id = 'fallen_stone'
    obstruction.dimensions = (.42, .35, .5)
    obstruction.position = p.position[0], p.position[1] + .27, p.position[2]
    d.placements.append(obstruction)
    assert obstruction.id in {k: ids for k, _, _, _, ids in rule_checks(d, FORMS[KEEP])}['spiral']


@pytest.mark.parametrize('seed', [327, 333])
def test_mitred_spandrels_fit_the_masons_stretcher(seed):
    from core.architecture.masonry import ashlar_checks

    doc = author_document(roll_request(KEEP, seed, detail='concept'))
    checks = {c.code: c for c in ashlar_checks(doc)}
    assert checks['craft.human_scale_blocks'].status == 'pass'
