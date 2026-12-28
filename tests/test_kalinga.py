"""Kalinga architect: the temple of Odisha in its three plans."""
from copy import deepcopy
import random
import unittest

from core.architecture import BuildDocument, BuildRequest, build, describe_product, rebuild
from core.architecture.kalinga import random_controls
from core.architecture.construction import construction_report, craft_catalog

_BUILDS = {}
PRODUCT = "kalinga-temple"
PLANS = ("flat-porch", "pidha-porch", "pidha-hall")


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


def bands_on_the_right_face(result):
    """The bands of the sanctuary's right-hand face at the middle of its bada, each by its number from the corner."""
    face = members(result, "bada", part="deul", face="r")
    middle = (min(low(p) for p in face) + max(high(p) for p in face)) / 2
    level = min({round(p.position[1], 6) for p in face}, key=lambda y: abs(y - middle))
    return sorted({p.parameters["band"] for p in face if abs(p.position[1] - level) < 1e-6})


class CatalogTests(unittest.TestCase):
    def test_product_is_described_with_its_plans_and_substances(self):
        product = describe_product(PRODUCT)
        self.assertEqual(product["architect_id"], "kalinga")
        self.assertEqual(product["variants"], ["auto", "random", *PLANS])
        self.assertEqual(product["rules"]["bays"], [3, 9])
        self.assertEqual(product["rules"]["levels"], [3, 11])
        self.assertIn("Odisha", product["rules"]["region"])
        self.assertEqual(set(product["substances"]), {"sandstone"})

    def test_tradition_is_in_the_craft_catalog(self):
        self.assertGreaterEqual(len(craft_catalog()["traditions"]["kalinga-rekha-deul"]["rules"]), 4)
        for variant in PLANS:
            temple = built(variant)
            self.assertIn("kalinga-rekha-deul", construction_report(temple.document, temple.quality)["traditions"])


class PlanTests(unittest.TestCase):
    def test_each_face_is_cut_into_the_ratha_bands_asked_for(self):
        for count in (3, 5, 7, 9):
            with self.subTest(bays=count):
                temple = built("pidha-porch", bays=count)
                self.assertEqual(temple.quality.status, "pass", failures(temple.quality))
                bands = bands_on_the_right_face(temple)
                centre = (count - 1) // 2                      # the raha, numbered in from the face's corner
                self.assertIn(centre, bands)
                self.assertEqual(sum(1 for k in bands if k != centre and abs(k - centre) <= (count - 3) // 2), count - 3)

        def flatten_the_raha(document):                     # press the central band back level with its neighbours
            for p in document.placements:
                if p.role == "bada" and p.parameters.get("part") == "deul" and p.parameters.get("paga") == "raha" and p.parameters.get("face") == "r":
                    p.position = (p.position[0] - .3, p.position[1], p.position[2])
        self.assertIn("kalinga.ratha_bands", damaged(built("pidha-porch"), flatten_the_raha))

        def open_a_corner(document):                        # take the corner band off one face, as far as the next band
            document.placements = [p for p in document.placements
                                   if not (p.role == "bada" and p.parameters.get("face") == "r" and p.parameters.get("band") == 0)]
        self.assertIn("kalinga.ratha_bands", damaged(built("pidha-porch"), open_a_corner))

    def test_the_tower_curves_inward_through_its_bhumis_and_is_marked_at_every_corner(self):
        for storeys in (3, 7, 11):
            with self.subTest(levels=storeys):
                temple = built("pidha-porch", levels=storeys)
                self.assertEqual(temple.quality.status, "pass", failures(temple.quality))
                discs = [p for p in members(temple, "bhumi_amla") if not p.parameters.get("hub")]
                self.assertEqual(len(discs), 4 * storeys)
                lines = sorted({round(p.position[1], 3) for p in discs})
                self.assertEqual(len(lines), storeys)
                self.assertTrue(all(sum(abs(p.position[1] - y) < 1e-3 for p in discs) == 4 for y in lines))

        def straighten_the_top(document):                  # push the last storey's corner stones back out
            corners = [p for p in document.placements if p.role == "gandi" and p.parameters.get("paga") == "kanika"]
            top = max(p.parameters["bhumi"] for p in corners)
            for p in corners:
                if p.parameters["bhumi"] == top:
                    p.position = (p.position[0] + 1.5, p.position[1], p.position[2] + 1.5)
        self.assertIn("kalinga.gandi_curves_inward", damaged(built("pidha-porch"), straighten_the_top))

        def lose_a_storeys_discs(document):
            document.placements = [p for p in document.placements
                                   if not (p.role == "bhumi_amla" and p.parameters.get("bhumi") == 2)]
        self.assertIn("kalinga.bhumis_marked", damaged(built("pidha-porch"), lose_a_storeys_discs))

    def test_a_ribbed_amalaka_carries_the_crown(self):
        temple = built("pidha-porch")
        ribs = [p for p in members(temple, "amalaka") if "rib" in p.parameters]
        self.assertGreaterEqual(len(ribs), 8)
        self.assertEqual(len(ribs) % 2, 0)
        disc = next(p for p in members(temple, "amalaka") if "rib" not in p.parameters)
        self.assertGreater(disc.dimensions[0], disc.dimensions[1])
        top = max(p.position[1] + p.dimensions[1] / 2 for p in members(temple, "gandi"))
        self.assertLess(low(disc), top + 1.0)                # the disc sits on the neck over the tower
        self.assertAlmostEqual(max(high(p) for p in members(temple, "kalasa")), 24.0, delta=.01)

        def strip_the_ribs(document):
            document.placements = [p for p in document.placements if not (p.role == "amalaka" and "rib" in p.parameters)]
        self.assertIn("kalinga.amalaka_crowns_the_tower", damaged(temple, strip_the_ribs))

    def test_the_porch_is_wider_and_lower_under_diminishing_tiers(self):
        temple = built("pidha-porch")
        porch = members(temple, "bada", part="porch")
        deul = members(temple, "bada", part="deul")
        self.assertGreater(max(p.position[0] for p in porch) - min(p.position[0] for p in porch),
                           max(p.position[0] for p in deul) - min(p.position[0] for p in deul) + .4)
        tiers = sorted({p.parameters["tier"] for p in members(temple, "pidha")})
        self.assertGreaterEqual(len(tiers), 5)
        reach = [max(abs(p.position[0]) + p.dimensions[0] / 2 for p in members(temple, "pidha", tier=k, lift="cushion"))
                 for k in tiers]
        self.assertEqual(reach, sorted(reach, reverse=True))

        def raise_the_porch(document):
            for p in document.placements:
                if p.parameters.get("part") == "porch" or p.role in {"pidha", "bell", "clerestory"}:
                    if p.position[2] < 0:
                        p.position = (p.position[0], p.position[1] + 10.0, p.position[2])
        self.assertIn("kalinga.porch_wider_and_lower", damaged(temple, raise_the_porch))

    def test_the_early_porch_keeps_a_clerestory_and_the_sanctuary_a_weapon(self):
        temple = built("flat-porch")
        self.assertEqual(temple.quality.status, "pass", failures(temple.quality))
        self.assertGreaterEqual(len(members(temple, "clerestory")), 20)
        self.assertTrue(members(temple, "ayudha"))
        band = members(temple, "clerestory")
        lower = max(high(p) for p in members(temple, "pidha", tier=1))
        upper = min(low(p) for p in members(temple, "pidha", tier=2))
        self.assertGreaterEqual(min(low(p) for p in band), lower - .06)
        self.assertLessEqual(max(high(p) for p in band), upper + .06)

        def wall_up_the_windows(document):                   # close every light: widen each stone to its neighbours
            for p in document.placements:
                if p.role == "clerestory" and p.dimensions[0] < 2.5:
                    p.dimensions = (p.dimensions[0] + 1.3, p.dimensions[1], p.dimensions[2])
        self.assertIn("kalinga.clerestory_between_slopes", damaged(temple, wall_up_the_windows))

    def test_nine_planets_are_carved_on_the_porch_door(self):
        temple = built("pidha-porch")
        planets = [p for p in members(temple, "navagraha") if p.parameters.get("construction") == "seated planet"]
        self.assertEqual(len(planets), 9)
        xs = sorted(p.position[0] for p in planets)
        self.assertAlmostEqual(xs[0] + xs[-1], 0.0, delta=.02)
        gaps = [b - a for a, b in zip(xs, xs[1:])]
        self.assertLess(max(gaps) - min(gaps), .02)

        def deface_three(document):
            document.placements = [p for p in document.placements
                                   if not (p.role == "navagraha" and p.parameters.get("planet") in (3, 4, 5))]
        self.assertIn("kalinga.nine_planets_over_the_door", damaged(temple, deface_three))

    def test_the_dancing_hall_stands_open_on_two_rows_of_columns(self):
        hall = built("pidha-hall")
        self.assertEqual(hall.quality.status, "pass", failures(hall.quality))
        shafts = members(hall, "column_shaft")
        self.assertEqual(len(hosts(shafts)), 8)
        self.assertEqual(len({round(p.position[0], 3) for p in shafts}), 2)
        self.assertFalse(members(hall, "bada", part="hall"))

        def take_a_beam(document):
            document.placements = [p for p in document.placements if p.role != "beam"][:1] + [
                p for p in document.placements if p.role != "beam"][1:]
        self.assertIn("kalinga.pillared_hall", damaged(hall, take_a_beam))
        self.assertNotIn("kalinga.pillared_hall", {c.code for c in built("pidha-porch").quality.checks})


class VariationTests(unittest.TestCase):
    def test_seed_changes_the_temple_but_not_its_plot(self):
        plots, prints = [], set()
        for seed in (1, 2, 3, 4):
            temple = build(BuildRequest(product=PRODUCT, detail="concept", seed=seed))
            self.assertEqual(temple.quality.status, "pass", failures(temple.quality))
            plots.append(temple.quality.metrics["bounds_size"])
            prints.add(temple.document.fingerprint())
        self.assertEqual(len(prints), 4)
        for plot in plots[1:]:
            for a, b in zip(plot, plots[0]):
                self.assertAlmostEqual(a, b, delta=.01)

    def test_variation_zero_builds_the_canonical_temple_whatever_the_seed(self):
        still = [build(BuildRequest(product=PRODUCT, detail="concept", seed=seed, parameters={"variation": 0}))
                 for seed in (1, 2)]
        self.assertEqual([p.to_dict()["position"] for p in still[0].document.placements],
                         [p.to_dict()["position"] for p in still[1].document.placements])
        rules = still[0].document.metadata["kalinga_rules"]
        self.assertEqual(rules["amalaka_ribs"], 12)         # the first choice of every seeded pick
        self.assertEqual(rules["finial"], "ayudha (a weapon)")

    def test_detail_refines_the_stonework_and_not_the_envelope(self):
        coarse = built("pidha-porch")
        fine = build(BuildRequest(product=PRODUCT, variant="pidha-porch", detail="presentation", seed=73))
        self.assertEqual(fine.quality.status, "pass", failures(fine.quality))
        self.assertGreater(len(fine.document.placements), len(coarse.document.placements))
        self.assertEqual(coarse.quality.metrics["bounds_size"], fine.quality.metrics["bounds_size"])

    def test_random_controls_pass_and_replay(self):
        for seed in (11, 12, 13):
            controls = random_controls(PRODUCT, random.Random(seed))
            controls["detail"] = "concept"
            with self.subTest(controls=controls):
                temple = build(BuildRequest(product=PRODUCT, seed=seed, **controls))
                self.assertEqual(temple.quality.status, "pass", failures(temple.quality))
                self.assertEqual(BuildDocument.from_dict(temple.document.to_dict()).fingerprint(),
                                 temple.document.fingerprint())
                self.assertEqual(build(temple.document.request).document.fingerprint(), temple.document.fingerprint())

    def test_controls_are_validated(self):
        bad = [dict(product=PRODUCT, detail="concept", bays=4),           # ratha is an odd count
               dict(product=PRODUCT, detail="concept", bays=11),
               dict(product=PRODUCT, detail="concept", levels=2),
               dict(product=PRODUCT, detail="concept", levels=12),
               dict(product=PRODUCT, detail="concept", width=5),
               dict(product=PRODUCT, detail="concept", width=15, height=60, depth=22),
               dict(product=PRODUCT, detail="concept", width=15, height=24, depth=14),
               dict(product=PRODUCT, detail="concept", parameters={"ribs": 8}),
               dict(product=PRODUCT, detail="concept", variant="vesara"),
               dict(product=PRODUCT, detail="concept", openings="mixed")]
        for controls in bad:
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                build(BuildRequest(**controls))


if __name__ == "__main__":
    unittest.main()
