"""Every part of every product is a piece somebody could make: no polygon-sized roofs or slabs."""
import unittest

from core.architecture import BuildRequest, build, historic, list_products, members
from core.architecture.schema import Placement


def part(substance, dimensions, **parameters):
    return Placement(id="p", kind="roof", role="roof", block_type="CUBE", position=(0., 0., 0.),
                     dimensions=dimensions, material=(1, 1, 1, 255), parent_id=None,
                     parameters=parameters, substance=substance)


class MemberRuleTest(unittest.TestCase):
    def test_units_by_substance(self):
        self.assertTrue(members.fits(part("oak", (6., .2, .12))))              # a rafter
        self.assertTrue(members.fits(part("softwood", (4., .03, 1.2))))        # a board
        self.assertFalse(members.fits(part("softwood", (12., .1, 6.))))        # a roof plane in one piece
        self.assertFalse(members.fits(part("copper-sheet", (13.9, 1.4, 6.9))))
        self.assertFalse(members.fits(part("limestone", (.8, 66., .8))))       # a pier the height of a tower
        self.assertFalse(members.fits(part("window-glass", (6.8, .1, 6.1))))
        self.assertTrue(members.fits(part("cast-concrete", (40., .5, 30.))))   # poured in place
        self.assertTrue(members.fits(part("limestone", (4., 1.5, 4.), unit="core")))
        self.assertFalse(members.fits(part("limestone", (21., 1., 21.), unit="core")))

    def test_a_named_monolith_needs_its_role_listed(self):
        obelisk = part("granite", (1.4, 12., 1.4))
        self.assertEqual(members.oversized([obelisk]), [obelisk])
        self.assertEqual(members.oversized([obelisk], {"roof": "a single stone"}), [])

    def test_every_massive_role_states_a_reason(self):
        for name, (module, _) in historic.styles().items():
            for role, reason in getattr(module, "MASSIVE", {}).items():
                self.assertIn(role, module.KINDS, name)
                self.assertGreater(len(str(reason)), 20, f"{name} {role}")

    def test_every_product_is_built_of_members(self):
        styles = historic.styles()
        for product in list_products():
            name = product["name"]
            variants = styles[name][1].variants if name in styles else ("auto",)
            for variant in variants:
                with self.subTest(product=name, variant=variant):
                    result = build(BuildRequest(product=name, variant=variant, detail="concept", seed=73))
                    check = next(c for c in result.quality.checks if c.code == "craft.buildable_members")
                    self.assertEqual(check.status, "pass", check.message)


if __name__ == "__main__":
    unittest.main()
