"""Experimental machiya shop threshold. Not a default house or a gait model."""
from dataclasses import replace
from itertools import pairwise

from .grammar import Bounds, TOL
from .historic import slab_joints
from .machiya import DECK_BASE, DECK_MODULE, PASSAGE_LEVEL, Machiya


class _RecessedShop(Machiya):
    def slab(self, role, *args, cutouts=(), **kwargs):
        if role == 'boards':
            cutouts = (*cutouts, self.notch)
        return super().slab(role, *args, cutouts=cutouts, **kwargs)


class SteppedShop(_RecessedShop):
    """Compose a native document for a 620 mm counter gap and 300 mm tread.

    Use with shop.work_counter(court_gap=.62) after rebuilding and exporting.
    Design study, metres. Keep the passage, jamb pad and shared board seats;
    only the court end of the front room is rebated. No change to house rules.
    """

    def tread_start(self, rail, seam):
        # A separate 40 mm seat opposite an existing 40 leaves less than
        # 20 mm for the skirt if the offcut is shorter than 100. Then take
        # the entire course: the nearest leg is 110 behind the counter end.
        end = rail-.62
        # Match the slab setting-out precision at the 100 mm tie.
        return seam if end-seam < .10-1e-9 else end

    def sleepers(self, left, right, grid):
        gaps = super().sleepers(left, right, grid)
        if grid[-1] > 0:  # rear wing
            return gaps

        rail = grid[-1]-.08
        seam = max(z for z in slab_joints(*grid[-2:], DECK_MODULE) if z <= rail-.62)
        start = self.tread_start(rail, seam)
        inner = right-.30
        self.notch = (inner, right, start, grid[-1])

        # Instead of the v38 80 mm board stub on a single bed, bring one
        # stone up to the rail. Stop the existing inboard course beside it.
        i, = [i for i, p in enumerate(self.placements) if p.role == 'sleeper'
              and abs(Bounds.of(p).low[2]-rail) < TOL and abs(Bounds.of(p).high[0]-(right-.15)) < TOL]
        bed = self.placements[i]
        x, y, z = bed.position
        w, h, d = bed.dimensions
        self.placements[i] = replace(bed, position=(x-.075, y, z), dimensions=(w-.15, h, d))
        self.member('sill', inner, right-.15, 0., .25, rail, grid[-1])

        # Retain each transverse course under the tread, filling only the
        # intervals between them. Return beside the offset jamb-end seat.
        remaining = []
        for a, b in gaps:
            if b <= start:
                remaining.append((a, b))
                continue
            if a < start:
                # Straddle the new joint. Stop both the recessed skirt and
                # its earth return at the near face, not the tread edge.
                remaining.append((a, start-.04))
                self.member('sleeper', inner, right, 0., DECK_BASE, start-.04, start+.04)
                a = start+.04
            self.member('sleeper', inner, right, 0., DECK_BASE, a, b)
        self.member('sleeper', inner, right-.15, 0., DECK_BASE, rail-.08, rail)
        self.member('stepping', inner, right, DECK_BASE, (PASSAGE_LEVEL+.25)/2, start, rail)
        return remaining


class ReturnedShop(_RecessedShop):
    """Experimental 420 × 300 tread with an unbroken return at the court jamb.

    Trial 46 design, metres. Reserve the last 300 mm from the jamb centre
    for boards and the pad (v4). A 400 mm sole centred on the tread leaves
    10 mm each way; allow .74 to the counter for a 600 mm upper body.
    """

    def sleepers(self, left, right, grid):
        gaps = super().sleepers(left, right, grid)
        if grid[-1] > 0:
            return gaps

        inner = right-.30
        rail = grid[-1]-.08
        stop = grid[-1]-.30
        start = stop-.42
        # Keep the nearest joint leaving two 40 mm seats and at least 20
        # of skirt. If too close, go one course farther back and redivide
        # just the outer strip, rather than lengthening the tread (v39).
        seams = slab_joints(*grid[-2:], DECK_MODULE)
        anchor = max(z for z in seams if start-z >= .10-1e-9)
        self.notch = (inner, right, anchor, grid[-1])
        remaining = [(a, b) for a, b in gaps if b < anchor]

        # Stop intermediate stones at the side of the new strip. Do not
        # cut the common anchor bed or either of the staggered jamb beds.
        for i, p in enumerate(self.placements):
            if p.role != 'sleeper' or not anchor+TOL < p.position[2] < rail-.08:
                continue
            if abs(Bounds.of(p).high[0]-right) < TOL:
                x, y, z = p.position
                w, h, d = p.dimensions
                self.placements[i] = replace(p, position=(x-.15, y, z), dimensions=(w-.30, h, d))

        for a, b in pairwise(slab_joints(anchor, start, DECK_MODULE)):
            self.member('boards', inner, right, DECK_BASE, .25, a, b)
            self.member('sleeper', inner, right, 0., DECK_BASE, b-.04, b+.04)
            remaining.append((a+.04, b-.04))
        self.member('sleeper', inner, right, 0., DECK_BASE, start+.04, stop-.04)
        self.member('stepping', inner, right, DECK_BASE, (PASSAGE_LEVEL+.25)/2, start, stop)
        self.member('sleeper', inner, right, 0., DECK_BASE, stop-.04, stop+.04)
        self.member('boards', inner, right-.15, DECK_BASE, .25, stop, grid[-1])
        self.member('boards', right-.15, right, DECK_BASE, .25, stop, rail)
        remaining.append((stop+.04, rail-.08))
        return remaining
