"""Exercise the period grammar through the public build/rebuild paths."""
from copy import deepcopy
import unittest

from core.architecture import BuildDocument, BuildRequest, build, describe_product, rebuild
from core.architecture.construction import construction_report, craft_catalog
from core.architecture.grammar import Bounds
from core.architecture.masonry import MAX_LINTEL
from core.architecture.service import author_document


ORDERS = ("egyptian", "romanesque", "andalusi", "gothic", "victorian")


def parts(doc, role):
    return [p for p in doc.placements if p.role == f"bay.{role}"]


class PeriodBays(unittest.TestCase):
    def test_five_distinct_sections_in_the_same_frontage(self):
        for product in ("arcade", "facade"):
            self.assertTrue(set(ORDERS) <= set(describe_product(product)["variants"]))
        registry = craft_catalog()["traditions"]
        for name in ORDERS:
            with self.subTest(name=name):
                result = build(BuildRequest(product="arcade", variant=name, width=9, height=5.2,
                                            bays=3, seed=3, detail="concept", parameters={"rhythm": "central"}))
                doc = result.document
                self.assertEqual(result.quality.status, "pass")
                self.assertTrue(all(b.mesh.is_watertight and b.mesh.volume > 0 for b in result.scene.blocks))
                self.assertEqual(len(parts(doc, "impost")), 4)
                self.assertTrue(all(p.substance for p in doc.placements))
                self.assertEqual(BuildDocument.from_dict(doc.to_dict()).fingerprint(), doc.fingerprint())
                report = construction_report(doc, result.quality)
                self.assertIn(f"baywork-{name}", registry)
                self.assertIn(f"baywork-{name}", report["traditions"])
                assembled = [key for stage in report["assembly_stages"] for key in stage["primitive_ids"]]
                self.assertCountEqual(assembled, [p.id for p in doc.placements])
                self.assertLess(assembled.index(parts(doc, "impost")[-1].id),
                                assembled.index(parts(doc, "spandrel")[0].id))
                # Measure the centre opening on actual mesh vertices, not rule labels.
                seat = Bounds.of(parts(doc, "impost")[2])
                half, spring = seat.low[0], seat.high[1]
                if name == "egyptian":
                    self.assertEqual(len(parts(doc, "lintel")), 3)
                    self.assertLessEqual(max(p.dimensions[0] for p in parts(doc, "lintel")), MAX_LINTEL)
                    self.assertFalse(parts(doc, "keystone"))
                    continue
                keys = [b.mesh for b in result.scene.blocks if b.parameters["component_role"] == "bay.keystone"
                        and abs(b.position[0]) < 1e-5]
                self.assertEqual(len(keys), 1 if name == "andalusi" else 2)
                rise = min(y for mesh in keys for x, y, z in mesh.vertices if abs(x) < 1e-5) - spring
                lo, hi = {"romanesque": (.999, 1.001), "gothic": (1.38, 1.65),
                          "andalusi": (1.36, 1.58), "victorian": (.4, .56)}[name]
                self.assertTrue(lo < rise / half < hi, rise / half)

    def test_more_frontage_adds_bays_not_larger_stones(self):
        for name in ORDERS:
            with self.subTest(name=name):
                short, long = [author_document(dict(product="arcade", variant=name, width=w, seed=7,
                                                    detail="concept")) for w in (8, 17)]
                self.assertGreater(len(parts(long, "plinth")), len(parts(short, "plinth")))
                self.assertTrue(long.metadata["baywork"]["automatic_bays"])
                for doc, width in ((short, 8), (long, 17)):
                    plan = doc.metadata["baywork"]
                    spans = [b["clear_width"] for b in plan["bays"]]
                    self.assertEqual(spans, spans[::-1])
                    self.assertAlmostEqual(sum(spans) + (len(spans) + 1) * plan["pier_width"], width)

    def test_controls_are_replayable_and_detail_does_not_move_the_grid(self):
        request = dict(product="arcade", variant="gothic", seed=8, width=9, height=5.5, bays=3,
                       detail="concept", parameters={"rhythm": "central"})
        doc = author_document(request)
        self.assertEqual(doc.fingerprint(), author_document(request).fingerprint())
        plan = doc.metadata["baywork"]
        self.assertGreater(plan["bays"][1]["clear_width"], plan["bays"][0]["clear_width"])
        fine = author_document(dict(request, detail="presentation"))
        self.assertEqual(plan, fine.metadata["baywork"])
        self.assertGreater(len(fine.placements), len(doc.placements))
        self.assertNotEqual(doc.placements, author_document(dict(request, seed=13)).placements)
        canonical = dict(request, parameters={"variation": 0})
        self.assertEqual(author_document(canonical).placements, author_document(dict(canonical, seed=13)).placements)

    def test_mixed_front_has_one_real_door_and_two_raised_lights(self):
        result = build(dict(product="facade", variant="andalusi", width=9, height=5.5, profile="human",
                            seed=14, parameters={"bays": 3, "rhythm": "central"}))
        self.assertEqual(result.quality.status, "pass")
        doc = result.document
        self.assertFalse(doc.metadata["baywork"]["automatic_bays"])
        self.assertEqual(len(doc.metadata["ports"]), 1)
        self.assertAlmostEqual(doc.metadata["ports"][0]["position"][0], 0.)
        self.assertTrue(parts(doc, "sill"))
        self.assertTrue(all(abs(p.position[0]) > p.dimensions[0] / 2 for p in parts(doc, "dado")))

    def test_damaged_geometry_fails_without_layout_metadata(self):
        doc = author_document(dict(product="arcade", variant="gothic", width=6, bays=2, detail="concept"))
        doc.metadata.clear()
        self.assertEqual(rebuild(doc).quality.status, "pass")
        for role, check in (("keystone", "heads"), ("shaft", "supports"), ("gable", "openings"),
                            ("spandrel", "cornice")):
            with self.subTest(role=role):
                edited = deepcopy(doc)
                member = parts(edited, role)[-1]
                if role == "gable":
                    member.position = (1.3, 1., 0.)
                elif role == "shaft":
                    member.position = tuple(x + .08 for x in member.position)
                else:
                    edited.placements.remove(member)
                failures = {c.code for c in rebuild(edited).quality.checks if c.status == "fail"}
                self.assertIn(f"craft.bays.{check}", failures)

    def test_infeasible_or_ambiguous_orders_do_not_silently_stretch(self):
        for change in (dict(width=12, bays=2), dict(width=1), dict(depth=2.), dict(height=2.),
                       dict(openings="none"), dict(parameters={"rhythm": "inverted"}),
                       dict(parameters={"variation": True}), dict(parameters={"variation": 1.1}),
                       dict(variant="bayed", parameters={"variation": 1.})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                author_document({"product": "facade", "variant": "egyptian", **change})
