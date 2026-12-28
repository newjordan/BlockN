"""Standalone lazy registry for Neon Monumental European & Crusader Stone Citadels."""
from importlib import import_module

STREAMS: tuple[str, ...] = (
    'krak',
    'chambord',
    'carcassonne',
    'caernarfon',
    'segovia',
    'vauban',
    'castel_del_monte',
    'mont_saint_michel',
    'malbork',
    'alhambra',
    'bodiam',
    'gaillard',
    'sant_angelo',
    'corvin',
    'rhodes',
    'trakai',
    'chenonceau',
    'rumeli',
    'harlech',
    'edinburgh',
    'eltz',
    'tower_of_london',
    'peniscola',
    'dover',
    'almodovar',
    'chillon',
    'dubrovnik',
    'castel_nuovo',
    'neuschwanstein',
    'spis',
    'predjama',
    'burghausen',
    'stirling',
    'belmonte',
    'hohenwerfen',
    'conwy',
    'san_leo',
)


def builder(name: str):
    """Resolve `members(**options)` for a registered stone citadel stream."""
    if name not in STREAMS:
        raise KeyError(f'Unknown citadel monument: {name!r}')
    return import_module(f'.neon_citadel_{name}', __package__).members
