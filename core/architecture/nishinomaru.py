"""West bailey: hundred-bay, twin-level rising patrol circuit (Y up)."""
from core.architectural_geometry import extrude_profile
from .kigumi import block
from .renritsu import turret, watari, placed


def plate(bays, phase):
    """Continuous chain of stop-splayed laps. Key driven across both rebates."""
    pitch = 2.8
    start = [(0,-.17),(0,.17)]
    role = "scarf"
    for i in range(phase,bays,4):
        x = i*pitch
        # Walk the seam bottom to top. Reversed steps resist axial pull.
        seam = [(x+.64,-.17),(x+.64,.07),(x+.46,.07),(x+.46,0),
                (x+.07,0),(x+.07,-.09),(x-.07,-.09),(x-.07,0),
                (x-.46,0),(x-.46,-.07),(x-.64,-.07),(x-.64,.17)]
        yield role,extrude_profile(start[::-1]+seam,.4)
        yield 'lock',block(x-.07,x+.07,-.09,.09,-.32,.32)
        role = 'splice' if role=='scarf' else 'scarf'
        start = seam[:4]+[(x+.07,0),(x+.07,.09),(x-.07,.09),(x-.07,0)]+seam[8:]
    yield role,extrude_profile(start[::-1]+[(pitch*bays,-.17),(pitch*bays,.17)],.4)


def stock(bays, climbing):
    for r,m in watari(bays*2.8):
        if r=='keta' or (climbing and r=='board' and abs(m.centroid[2])<1.3):
            continue
        yield r,m
    for floor,y in enumerate((10.35,14.35)):
        for side in (-1,1):
            phase = 1+2*((floor+(side>0))%2)
            for r,m in plate(bays,phase):
                yield r,m.apply_translation([0,y,side*2])


def gallery(bays, climbing=False):
    length = bays*2.8
    rise = 4 if climbing else 0
    for r,m in stock(bays,climbing):
        v = m.vertices
        if r=='ishi':
            # Return into the tower foot without burying its flared quoins.
            inset = 2.2*(1-v[:,1]/6.88)**2
            v[:,0] = inset+v[:,0]*(length-2*inset)/length
        v[:,1] += rise*v[:,0]/length
        yield r,m
    if climbing:
        # Level treads above graded sleepers.
        for floor in (7,11):
            for i in range(40):
                a,b = i*length/40,(i+1)*length/40
                m = block(a,b,floor-.12,floor+(i+1)*.1,-1.35,1.35)
                v = m.vertices
                mask = v[:,1]<floor
                v[mask,1] += v[mask,0]*rise/length
                yield 'patrol',m


def members():
    # 30 + 20 + 30 + 20 bays. Northern towers stand on a four-metre bank.
    for rear in (False,True):
        z = 68.4*rear
        for side in (-1,1):
            x = side*48.2
            for r,m in placed(turret(side,rear,3+rear),x,z):
                yield r,m.apply_translation([0,4*rear,0])
            if not rear:
                yield from placed(gallery(20,True),x,6.2,True)
        for r,m in placed(gallery(30),-42,z):
            yield r,m.apply_translation([0,4*rear,0])
    for i in range(38):
        z = -10+2.4*i
        bank = block(-59,59,-2,0,z,z+2.4)
        v = bank.vertices
        top = v[:,1]==0
        v[top,1] = ((v[top,2]-6.2)/14).clip(0,4)
        yield 'bank',bank
