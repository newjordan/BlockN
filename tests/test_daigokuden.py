import numpy as np
from core.architecture.daigokuden import socket, throne, court
from core.architecture.timber_monuments import builder


def locked(stock):
    keys = [m for r,m in stock if r=='lock']
    if len(keys)!=1:
        return False
    contacts = []
    for r,m in stock:
        if r=='lock':
            continue
        a,b = keys[0].bounds,m.bounds
        overlap = np.minimum(a[1],b[1])-np.maximum(a[0],b[0])
        if min(overlap)>1e-7:
            return False
        if min(overlap)>-1e-7:
            contacts.append(r)
    return sorted(contacts)==['crown','ear','ear','fork','fork','tongue']


def test_captured_key():
    parts = list(socket())
    assert all(m.is_volume for _,m in parts) and locked(parts)
    assert not locked([(r,m) for r,m in parts if r!='ear'])
    next(m for r,m in parts if r=='lock').apply_translation([0,0,.03])
    assert not locked(parts)


def test_open_dais():
    parts = list(throne())
    assert sum(r=='lock' for r,m in parts)==8
    pillars = [m for r,m in parts if r=='lacquer' and m.extents[1]>4]
    def clear():
        return all(m.bounds[0,2]>0 or abs(m.centroid[0])-m.extents[0]/2>1 for m in pillars)
    assert len(pillars)==8 and clear()
    m = min(pillars,key=lambda m:m.centroid[2])
    m.apply_translation([-m.centroid[0],0,0])
    assert not clear()


def test_twin_flights():
    assert builder('daigokuden').__module__.endswith('.daigokuden')
    flights = [m for r,m in court() if r=='flight']
    def continuous():
        return all(np.allclose(m.bounds[:,2],[-30+i*.5,-29.5+i*.5]) and
                   np.isclose(m.bounds[1,1],-3.42+.18*i)
                   for side in (0,1) for i,m in enumerate(flights[side::2]))
    assert len(flights)==40 and continuous()
    flights[19].apply_translation([0,-.2,0])
    assert not continuous()
