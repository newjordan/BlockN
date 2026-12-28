"""Level walking surfaces assembled from axis-aligned box members, Y-up metres."""


def first_footing_gap(placements, x0, x1, z0, z1, level, *, tol=1e-6):
    """Return one unsupported (left, right, front, back) rectangle or None.

    Only a CUBE has a guaranteed rectangular top; a mesh's bounds can span a
    hole. Split the route at every top edge in X. Within each open strip the
    same Z intervals apply everywhere, so a union sweep needs no sample pitch.
    """
    if not (x0 < x1 and z0 < z1):
        raise ValueError('Expected a positive route width and length')
    cuts = {x0, x1}
    tops = []
    for p in placements:
        x, y, z = p.position
        w, h, d = p.dimensions
        if p.block_type != 'CUBE' or h <= 0 or abs(y + h/2 - level) > tol:
            continue
        left, right = max(x0, x-w/2), min(x1, x+w/2)
        front, back = max(z0, z-d/2), min(z1, z+d/2)
        if left < right and front < back:
            cuts.update((left, right))
            tops.append((left, right, front, back))

    edges = sorted(cuts)
    for left, right in zip(edges, edges[1:]):
        if right - left <= tol:
            continue
        end = z0
        for front, back in sorted((a, b) for l, r, a, b in tops if l <= left and right <= r):
            if front > end + tol:
                return left, right, end, front
            end = max(end, back)
        if end < z1 - tol:
            return left, right, end, z1
    return None
