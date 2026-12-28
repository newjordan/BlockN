"""Ottoman architect: the imperial mosque and the quarter mescit."""
from copy import deepcopy
import random
import unittest

from core.architecture import BuildDocument, BuildRequest, build, describe_product, rebuild
from core.architecture.ottoman import random_controls
from core.architecture.construction import construction_report, craft_catalog

_BUILDS = {}
PRODUCT = "ottoman-mosque"
PLANS = ("quarter", "revak", "imperial")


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
        self.assertEqual(product["architect_id"], "ottoman")
        self.assertEqual(product["variants"], ["auto", "random", *PLANS])
        self.assertEqual(product["rules"]["bays"], [8, 24])
        self.assertEqual(product["rules"]["levels"], [1, 3])
        self.assertIn("Anatolia", product["rules"]["region"])
        self.assertIn("lead-sheet", product["substances"])

    def test_tradition_is_in_the_craft_catalog(self):
        self.assertGreaterEqual(len(craft_catalog()["traditions"]["ottoman-imperial-mosque"]["rules"]), 4)
        for variant in PLANS:
            mosque = built(variant)
            self.assertIn("ottoman-imperial-mosque", construction_report(mosque.document, mosque.quality)["traditions"])


class PlanTests(unittest.TestCase):
    def test_four_piers_carry_four_arches_and_the_dome_covers_the_square(self):
        mosque = built("imperial")
        self.assertEqual(mosque.quality.status, "pass", failures(mosque.quality))
        self.assertEqual(len(hosts(members(mosque, "great_arch"))), 4)
        self.assertEqual(len(hosts(members(mosque, "pier"))), 4)
        for step in (1, 2, 3):
            self.assertGreaterEqual(len(members(mosque, "triangles", step=step)), 8)
        domes = members(mosque, "dome")
        centre_x = sum(p.position[0] for p in domes) / len(domes)
        self.assertAlmostEqual(centre_x, 0.0, delta=.3)
        rules = mosque.document.metadata["ottoman_rules"]
        self.assertEqual(rules["drum_lights"], 12)

        def push_the_dome_off_the_square(document):
            for p in document.placements:
                if p.role == "dome":
                    p.position = (p.position[0] + 2.5, p.position[1], p.position[2])
        self.assertIn("ottoman.great_dome_over_the_square", damaged(mosque, push_the_dome_off_the_square))

        def strip_the_triangles(document):
            document.placements = [p for p in document.placements if p.role != "triangles"]
        self.assertIn("ottoman.great_dome_over_the_square", damaged(mosque, strip_the_triangles))

    def test_the_drum_lights_are_evenly_spaced(self):
        mosque = built("quarter", bays=16)
        self.assertEqual(mosque.quality.status, "pass", failures(mosque.quality))
        lights = [p for p in members(mosque, "window_arch")
                  if p.parameters.get("unit") == "voussoir" and str(p.parameters.get("opening_id", "")).startswith("drum.")]
        self.assertEqual(len(hosts(lights)), 16)

        def put_out_a_light(document):
            document.placements = [p for p in document.placements
                                   if p.parameters.get("opening_id") != "drum.0"]
        self.assertIn("ottoman.drum_lights_even", damaged(built("quarter", bays=16), put_out_a_light))

    def test_semi_domes_flank_the_great_one_and_domes_fill_the_corners(self):
        mosque = built("imperial")
        semis = hosts(members(mosque, "semi_dome"))
        self.assertGreaterEqual(len(semis), 2)
        corners = hosts(members(mosque, "porch_dome"))
        self.assertGreaterEqual(len(corners), 4)
        apex = max(high(p) for p in members(mosque, "dome"))
        self.assertTrue(all(high(p) <= apex + .05 for p in members(mosque, "semi_dome")))
        self.assertFalse(members(built("quarter"), "semi_dome"))

        def raise_a_semi_dome(document):
            for p in document.placements:
                if p.role == "semi_dome":
                    p.position = (p.position[0], p.position[1] + 6.0, p.position[2])
        self.assertIn("ottoman.semi_domes_flank_the_square", damaged(mosque, raise_a_semi_dome))

    def test_pencil_minarets_rise_taller_than_the_dome(self):
        for variant, count in (("quarter", 1), ("revak", 2), ("imperial", 4)):
            with self.subTest(variant=variant):
                mosque = built(variant, levels=2)
                shafts = members(mosque, "minaret_wall")
                self.assertEqual(len(hosts(shafts)), count)
                rules = mosque.document.metadata["ottoman_rules"]
                apex = max(high(p) for p in members(mosque, "dome"))
                self.assertGreater(max(high(p) for p in shafts), apex)
                self.assertGreaterEqual(len(hosts(members(mosque, "sherefe"))), count * 2)
                self.assertTrue(members(mosque, "minaret_cap"))
                self.assertTrue(members(mosque, "finial"))

        def take_a_serefe(document):
            document.placements = [p for p in document.placements if p.role != "sherefe"]
        self.assertIn("ottoman.minarets_over_the_court", damaged(built("imperial", levels=2), take_a_serefe))

    def test_the_court_keeps_its_fountain_and_the_imperial_court_its_arcade(self):
        mosque = built("imperial")
        fountain = [p for p in members(mosque, "fountain") if p.parameters.get("construction") == "octagonal fountain"]
        self.assertEqual(len(fountain), 1)
        self.assertAlmostEqual(fountain[0].position[0], 0.0, delta=.3)
        self.assertGreaterEqual(len(members(mosque, "arcade_arch")), 16)
        self.assertTrue(members(mosque, "fountain_dome"))
        self.assertTrue(members(built("revak"), "fountain_dome"))

        def move_the_fountain(document):
            for p in document.placements:
                if p.role in ("fountain", "fountain_dome"):
                    p.position = (p.position[0] + 6.0, p.position[1], p.position[2])
        self.assertIn("ottoman.court_with_fountain", damaged(mosque, move_the_fountain))

    def test_the_mihrab_stands_on_the_qibla_axis_with_the_minbar_beside_it(self):
        mosque = built("imperial")
        mihrabs = members(mosque, "mihrab")
        self.assertTrue(mihrabs)
        self.assertAlmostEqual(sum(p.position[0] for p in mihrabs) / len(mihrabs), 0.0, delta=.8)
        minbars = members(mosque, "minbar")
        self.assertTrue(minbars)
        qibla = max(p.position[2] + p.dimensions[2] / 2 for p in members(mosque, "wall", part="perimeter"))
        self.assertGreater(max(p.position[2] + p.dimensions[2] / 2 for p in mihrabs), qibla - 6.0)

        def move_the_mihrab(document):
            for p in document.placements:
                if p.role == "mihrab":
                    p.position = (p.position[0] + 3.0, p.position[1], p.position[2])
        self.assertIn("ottoman.mihrab_on_the_qibla_axis", damaged(mosque, move_the_mihrab))

    def test_two_rows_of_windows_light_the_walls(self):
        mosque = built("revak")
        lower = [p for p in members(mosque, "window_arch") if str(p.parameters.get("opening_id", "")).startswith("win.low.")]
        upper = [p for p in members(mosque, "window_arch") if str(p.parameters.get("opening_id", "")).startswith("win.up.")]
        self.assertGreaterEqual(len(hosts(lower)), 8)
        self.assertGreaterEqual(len(hosts(upper)), 8)

        def wall_up_the_lower_row(document):
            document.placements = [p for p in document.placements
                                   if not str(p.parameters.get("opening_id", "")).startswith("win.low.")]
        self.assertIn("ottoman.two_rows_of_windows", damaged(mosque, wall_up_the_lower_row))

    def test_the_porch_runs_in_domed_bays(self):
        mosque = built("revak")
        porch = [p for p in members(mosque, "arcade_arch") if str(p.parameters.get("opening_id", "")).startswith("porch.")]
        self.assertEqual(len(hosts(porch)), 5)
        porch_domes = members(mosque, "porch_dome")
        self.assertGreaterEqual(len(hosts(porch_domes)), 5)
        self.assertFalse([p for p in built("quarter").document.placements
                          if str(p.parameters.get("opening_id", "")).startswith("porch.")])

        def take_a_bay(document):
            document.placements = [p for p in document.placements
                                   if p.parameters.get("opening_id") != "porch.0.0" and
                                   not (p.role == "porch_dome" and abs(p.position[0]) < 1.0)]
        self.assertIn("ottoman.porch_of_domed_bays", damaged(mosque, take_a_bay))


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
        rules = still[0].document.metadata["ottoman_rules"]
        self.assertEqual(rules["sherefe"], 2)
        self.assertEqual(rules["drum_lights"], 12)

    def test_detail_refines_the_stonework_and_not_the_envelope(self):
        coarse = built("imperial")
        fine = build(BuildRequest(product=PRODUCT, variant="imperial", detail="presentation", seed=73))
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
        bad = [dict(product=PRODUCT, detail="concept", bays=9),             # the drum lights are an even count
               dict(product=PRODUCT, detail="concept", bays=6),
               dict(product=PRODUCT, detail="concept", bays=26),
               dict(product=PRODUCT, detail="concept", levels=0),
               dict(product=PRODUCT, detail="concept", levels=4),
               dict(product=PRODUCT, detail="concept", width=10),
               dict(product=PRODUCT, detail="concept", height=20),
               dict(product=PRODUCT, detail="concept", width=30, height=46, depth=14),
               dict(product=PRODUCT, detail="concept", variant="selimiye"),
               dict(product=PRODUCT, detail="concept", openings="mixed")]
        for controls in bad:
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                build(BuildRequest(**controls))


if __name__ == "__main__":
    unittest.main()
