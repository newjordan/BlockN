"""Andalusi architect: the hypostyle mosque in its three plans."""
from copy import deepcopy
import random
import unittest

from core.architecture import BuildDocument, BuildRequest, build, describe_product, rebuild
from core.architecture.andalusi import random_controls
from core.architecture.construction import construction_report, craft_catalog

_BUILDS = {}
PRODUCT = "andalusi-mosque"
PLANS = ("cordoba", "maqsura", "almanzor")


def built(variant="auto", **controls):
    key = (variant, tuple(sorted(controls.items())))
    if key not in _BUILDS:
        _BUILDS[key] = build(BuildRequest(product=PRODUCT, variant=variant, detail="concept", seed=73, **controls))
    return _BUILDS[key]


def failures(report):
    return {c.code for c in report.checks if c.status == "fail"}


def damaged(result, edit):
    document = deepcopy(result.document)
    document.metadata.clear()
    edit(document)
    return failures(rebuild(document).quality)


def members(result, role, **tags):
    return [p for p in result.document.placements
            if p.role == role and all(p.parameters.get(k) == v for k, v in tags.items())]


def hosts(membership):
    return {p.parameters.get("host_id") for p in membership}


def low(p):
    return p.position[1] - p.dimensions[1] / 2


def high(p):
    return p.position[1] + p.dimensions[1] / 2


class CatalogTests(unittest.TestCase):
    def test_product_is_described_with_its_plans_and_substances(self):
        product = describe_product(PRODUCT)
        self.assertEqual(product["architect_id"], "andalusi")
        self.assertEqual(product["variants"], ["auto", "random", *PLANS])
        self.assertEqual(product["rules"]["bays"], [7, 19])
        self.assertEqual(product["rules"]["levels"], [4, 10])
        self.assertIn("al-Andalus", product["rules"]["region"])
        self.assertIn("fired-clay-brick", product["substances"])
        self.assertIn("marble", product["substances"])

    def test_tradition_is_in_the_craft_catalog(self):
        self.assertGreaterEqual(len(craft_catalog()["traditions"]["andalusi-hypostyle-mosque"]["rules"]), 4)
        for variant in PLANS:
            mosque = built(variant)
            self.assertIn("andalusi-hypostyle-mosque", construction_report(mosque.document, mosque.quality)["traditions"])


class PlanTests(unittest.TestCase):
    def test_every_bay_rises_in_two_tiers_of_striped_voussoirs(self):
        mosque = built("cordoba")
        self.assertEqual(mosque.quality.status, "pass", failures(mosque.quality))
        lower = members(mosque, "arcade_arch", tier="lower")
        upper = members(mosque, "arcade_arch", tier="upper")
        self.assertGreater(len(hosts(lower)), 100)
        self.assertGreater(len(hosts(upper)), 100)
        self.assertTrue(members(mosque, "pier", tier="pier"))
        red = {str(p.material[:3]) for p in lower}
        self.assertGreater(len(red), 1)                       # brick and stone alternate in the rings

        def strip_the_piers(document):
            document.placements = [p for p in document.placements if p.parameters.get("tier") != "pier"]
        self.assertIn("andalusi.two_tier_arcades", damaged(mosque, strip_the_piers))

        def paint_arches_solid(document):
            arch_hosts = sorted({p.parameters["host_id"] for p in members(mosque, "arcade_arch")})
            for host in arch_hosts[:15]:
                for p in document.placements:
                    if p.parameters.get("host_id") == host:
                        p.material = (168, 84, 62, 255)
        self.assertIn("andalusi.alternating_voussoirs", damaged(mosque, paint_arches_solid))

    def test_a_column_stands_on_every_nave_line(self):
        for bays in (7, 11, 19):
            with self.subTest(bays=bays):
                mosque = built("cordoba", bays=bays)
                self.assertEqual(mosque.quality.status, "pass", failures(mosque.quality))
                lines = {round(p.position[0], 1) for p in members(mosque, "column_shaft")}
                self.assertEqual(len(lines), bays + 1)

        def take_a_line(document):
            lines = sorted({round(p.position[0], 1) for p in document.placements
                            if p.role == "column_shaft"})
            line = lines[len(lines) // 2]
            document.placements = [p for p in document.placements
                                   if not (p.role in ("column_shaft", "column_base", "capital")
                                           and abs(p.position[0] - line) < .3)]
        self.assertIn("andalusi.forest_of_columns", damaged(built("cordoba"), take_a_line))

    def test_the_widest_nave_leads_to_the_mihrab(self):
        mosque = built("cordoba")
        axis = mosque.document.metadata["andalusi_rules"].get("mihrab_nave_width")
        self.assertGreater(axis, 0)
        mihrabs = members(mosque, "mihrab")
        self.assertTrue(mihrabs)

        def move_the_mihrab(document):
            for p in document.placements:
                if p.role == "mihrab":
                    p.position = (p.position[0] + 2.5, p.position[1], p.position[2])
        self.assertIn("andalusi.mihrab_nave_is_widest", damaged(mosque, move_the_mihrab))

    def test_the_court_lies_open_behind_its_gallery(self):
        mosque = built("cordoba")
        self.assertEqual(mosque.quality.status, "pass", failures(mosque.quality))
        self.assertGreaterEqual(len(members(mosque, "gallery_post")), 12)
        self.assertTrue(members(mosque, "gallery_arch"))

        def wall_the_gallery(document):
            document.placements = [p for p in document.placements
                                   if not p.role.startswith("gallery")]
        self.assertIn("andalusi.court_open_with_its_gallery", damaged(mosque, wall_the_gallery))

    def test_the_hall_is_roofed_in_timber(self):
        mosque = built("cordoba")
        beams = members(mosque, "beam")
        self.assertGreaterEqual(len(beams), 12)
        planks = members(mosque, "plank")
        self.assertGreater(len(hosts(planks)) if False else len(planks), 40)
        self.assertEqual({str(p.substance) for p in beams}, {"oak"})

        def take_the_beams(document):
            document.placements = [p for p in document.placements if p.role != "beam"]
        self.assertIn("andalusi.timber_roof_on_the_hall", damaged(mosque, take_the_beams))

    def test_a_square_minaret_rises_over_the_court(self):
        mosque = built("cordoba")
        shafts = members(mosque, "minaret_wall")
        self.assertGreater(len(shafts), 100)
        xs = [p.position[0] + sign * p.dimensions[0] / 2 for p in shafts for sign in (-1, 1)]
        zs = [p.position[2] + sign * p.dimensions[2] / 2 for p in shafts for sign in (-1, 1)]
        self.assertAlmostEqual(max(xs) - min(xs), max(zs) - min(zs), delta=.6)
        deck = max(high(p) for p in members(mosque, "plank"))
        self.assertGreater(max(high(p) for p in shafts), deck * 2.2)
        finial = members(mosque, "finial")
        self.assertTrue(finial)

        def shorten_the_tower(document):
            for p in document.placements:
                if p.role in ("minaret_wall", "minaret_cap", "minaret_deck", "finial"):
                    p.position = (p.position[0], p.position[1] - 30.0, p.position[2])
        self.assertIn("andalusi.square_minaret_over_the_court", damaged(mosque, shorten_the_tower))

    def test_the_maqsura_domes_carry_eight_ribs_each(self):
        mosque = built("maqsura")
        self.assertEqual(mosque.quality.status, "pass", failures(mosque.quality))
        domes = hosts(members(mosque, "dome"))
        self.assertGreaterEqual(len(domes), 3)
        ribs = [p for p in members(mosque, "dome_rib") if "rib" in p.parameters]
        centres = []
        for dome_host in domes:
            stones = [p for p in members(mosque, "dome") if p.parameters["host_id"] == dome_host]
            centres.append((sum(p.position[0] for p in stones) / len(stones),
                            sum(p.position[2] for p in stones) / len(stones)))
        per_dome = [set() for _ in centres]
        for p in ribs:                                    # each rib belongs to its nearest dome
            k = min(range(len(centres)),
                    key=lambda i: (p.position[0] - centres[i][0]) ** 2 + (p.position[2] - centres[i][1]) ** 2)
            per_dome[k].add(p.parameters["rib"])
        self.assertEqual({len(mine) for mine in per_dome}, {8})
        self.assertTrue(members(mosque, "cupola"))
        self.assertTrue(members(mosque, "chamber"))
        self.assertFalse(members(built("cordoba"), "dome_rib"))

        def strip_the_ribs(document):
            document.placements = [p for p in document.placements if p.role != "dome_rib"]
        self.assertIn("andalusi.maqsura_domes", damaged(mosque, strip_the_ribs))

    def test_almanzor_stretches_the_hall_east_of_the_mihrab(self):
        mosque = built("almanzor")
        self.assertEqual(mosque.quality.status, "pass", failures(mosque.quality))
        lines = sorted({round(p.position[0], 1) for p in members(mosque, "column_shaft")})
        self.assertEqual(len(lines), 20)                      # eleven naves plus the eight of the wing
        axis = sum(p.position[0] for p in members(mosque, "mihrab")) / len(members(mosque, "mihrab"))
        gaps = [b - a for a, b in zip(lines, lines[1:])]
        widest = max(gaps)
        self.assertGreater(max(gaps[:10]), max(gaps[10:]))   # the old axis keeps its wide nave off centre


class VariationTests(unittest.TestCase):
    def test_seed_changes_the_mosque_but_not_its_plot(self):
        plots, prints = [], set()
        for seed in (1, 2, 3, 4):
            mosque = build(BuildRequest(product=PRODUCT, detail="concept", seed=seed))
            self.assertEqual(mosque.quality.status, "pass", failures(mosque.quality))
            plots.append(mosque.quality.metrics["bounds_size"])
            prints.add(mosque.document.fingerprint())
        self.assertEqual(len(prints), 4)
        for plot in plots[1:]:
            for a, b in zip(plot, plots[0]):
                self.assertAlmostEqual(a, b, delta=.01)

    def test_variation_zero_builds_the_canonical_mosque_whatever_the_seed(self):
        still = [build(BuildRequest(product=PRODUCT, detail="concept", seed=seed, parameters={"variation": 0}))
                 for seed in (1, 2)]
        self.assertEqual([p.to_dict()["position"] for p in still[0].document.placements],
                         [p.to_dict()["position"] for p in still[1].document.placements])
        rules = still[0].document.metadata["andalusi_rules"]
        self.assertAlmostEqual(rules["mihrab_nave_width"], rules["nave_width"] * 1.25, delta=.01)

    def test_detail_refines_the_stonework_and_not_the_envelope(self):
        coarse = built("cordoba")
        fine = build(BuildRequest(product=PRODUCT, variant="cordoba", detail="presentation", seed=73))
        self.assertEqual(fine.quality.status, "pass", failures(fine.quality))
        self.assertGreater(len(fine.document.placements), len(coarse.document.placements))
        self.assertEqual(coarse.quality.metrics["bounds_size"], fine.quality.metrics["bounds_size"])

    def test_random_controls_pass_and_replay(self):
        for seed in (11, 12, 13):
            controls = random_controls(PRODUCT, random.Random(seed))
            controls["detail"] = "concept"
            with self.subTest(controls=controls):
                mosque = build(BuildRequest(product=PRODUCT, seed=seed, **controls))
                self.assertEqual(mosque.quality.status, "pass", failures(mosque.quality))
                self.assertEqual(BuildDocument.from_dict(mosque.document.to_dict()).fingerprint(),
                                 mosque.document.fingerprint())
                self.assertEqual(build(mosque.document.request).document.fingerprint(), mosque.document.fingerprint())

    def test_controls_are_validated(self):
        bad = [dict(product=PRODUCT, detail="concept", bays=8),            # the naves are an odd count
               dict(product=PRODUCT, detail="concept", bays=5),
               dict(product=PRODUCT, detail="concept", bays=21),
               dict(product=PRODUCT, detail="concept", levels=3),
               dict(product=PRODUCT, detail="concept", levels=11),
               dict(product=PRODUCT, detail="concept", width=8),
               dict(product=PRODUCT, detail="concept", height=20),
               dict(product=PRODUCT, detail="concept", width=26, height=40, depth=10),
               dict(product=PRODUCT, detail="concept", variant="giralda"),
               dict(product=PRODUCT, detail="concept", openings="mixed")]
        for controls in bad:
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                build(BuildRequest(**controls))


if __name__ == "__main__":
    unittest.main()
