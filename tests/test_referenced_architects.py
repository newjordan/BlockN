from dataclasses import replace
import math
import unittest

from core.architecture import BuildDocument, BuildRequest, build, describe_product
from core.architecture.service import compile_document
from core.architecture.historic import roll_request


def parts(result, role):
    return [p for p in result.document.placements if p.role == role]


def broken(result, *, remove=None, move=None):
    placements = [p for p in result.document.placements if p.id != remove]
    if move:
        placements = [replace(p, position=tuple(a + b for a, b in zip(p.position, move[1])))
                      if p.id == move[0] else p for p in placements]
    # Rules must read the geometry, not the emitted claims about it.
    report = compile_document(replace(result.document, placements=placements, metadata={})).quality
    return {c.code for c in report.checks if c.status == "fail"}


class ReferencedArchitectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orkney = build(BuildRequest(product="orkney-stone-house", detail="concept"))
        cls.cluster = build(BuildRequest(product="orkney-stone-house", variant="passage-cluster", detail="concept"))
        cls.brasilia = build(BuildRequest(product="brasilia-cathedral", detail="concept"))

    def test_orkney_reference_scales_one_room_without_claiming_a_survey(self):
        self.assertEqual(self.orkney.quality.status, "pass")
        self.assertEqual(len(parts(self.orkney, "room_floor")), 1)
        self.assertEqual(len(parts(self.orkney, "hearth")), 1)
        self.assertEqual(len(parts(self.orkney, "bed_slab")), 6)
        meta = self.orkney.document.metadata["reference_study"]
        self.assertEqual(meta["source_data"]["approximate_floor_area_m2"], 40)
        self.assertAlmostEqual(meta["model_data"]["clear_room_area_m2"], 40, delta=0.25)
        self.assertFalse(meta["survey_reconstruction"])

    def test_cluster_has_floors_and_continuous_passage_cover(self):
        self.assertEqual(self.cluster.quality.status, "pass")
        self.assertEqual(len(parts(self.cluster, "room_floor")), 3)
        self.assertEqual(len(parts(self.cluster, "threshold")), 3)
        cover = sorted(parts(self.cluster, "passage_cover"), key=lambda p: p.position[0])
        self.assertGreater(len(cover), 3)
        for a, b in zip(cover, cover[1:]):
            self.assertAlmostEqual(a.position[0] + a.dimensions[0]/2, b.position[0] - b.dimensions[0]/2)
        self.assertIn("orkney.covered_passage", broken(self.cluster, remove=cover[len(cover)//2].id))
        self.assertIn("orkney.clear_entries", broken(self.cluster, move=(cover[0].id, (1, -1.2, .3))))

    def test_brasilia_uses_the_built_structural_dimensions(self):
        self.assertEqual(self.brasilia.quality.status, "pass")
        ribs = parts(self.brasilia, "concrete_rib")
        glass = parts(self.brasilia, "glazed_gore")
        self.assertEqual((len(ribs), len(glass)), (16, 16))
        floor = parts(self.brasilia, "nave_floor")[0]
        self.assertAlmostEqual(floor.dimensions[0], 60)
        self.assertAlmostEqual(ribs[0].position[1] + ribs[0].dimensions[1]/2
                               - (floor.position[1] + floor.dimensions[1]/2), 30.6)
        self.assertEqual(describe_product("brasilia-cathedral")["defaults"]["width"], 60)
        self.assertIn("brasilia.rib_crown", broken(self.brasilia, move=(ribs[3].id, (0, 1.5, 0))))
        self.assertIn("brasilia.light_envelope", broken(self.brasilia, remove=glass[3].id))
        self.assertIn("brasilia.sunken_approach", broken(self.brasilia, remove=parts(self.brasilia, "entry_ramp")[0].id))

    def test_source_metadata_survives_replay_and_serialization(self):
        for product in ("orkney-stone-house", "brasilia-cathedral"):
            with self.subTest(product=product):
                request = roll_request(product, 37, detail="concept")
                self.assertEqual(request.to_dict(), roll_request(product, 37, detail="concept").to_dict())
                result = build(request)
                self.assertEqual(result.quality.status, "pass")
                text = result.document.to_dict()
                replay = BuildDocument.from_dict(text)
                self.assertEqual(replay.metadata["reference_study"], result.document.metadata["reference_study"])
                self.assertTrue(all(ref["url"].startswith("https://") for ref in replay.metadata["reference_study"]["references"]))

    def test_default_brasilia_pool_is_above_the_entry(self):
        ramp, = parts(self.brasilia, "entry_ramp")
        lining = parts(self.brasilia, "basin_lining")
        self.assertEqual(len(lining), 6)
        self.assertTrue(all(math.isclose(p.position[1], lining[0].position[1]) for p in lining))
        self.assertLess(min(p.position[1] for p in parts(self.brasilia, "nave_floor")), lining[0].position[1])
        self.assertIn("brasilia.sunken_approach", broken(self.brasilia, move=(ramp.id, (3, 0, 0))))
