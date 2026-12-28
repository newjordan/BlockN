"""Standalone lazy registry for Neon Cathedral & Vaulted Abbey monuments."""
from importlib import import_module

STREAMS = (
    "sainte_chapelle",
    "duomo_firenze",
    "kings_chapel",
    "merveille",
    "chartres_choir",
    "san_pietro_dome",
    "wells_scissor",
    "notre_dame_west",
    "ely_octagon",
    "milan_duomo",
    "siena_duomo",
    "burgos_cimborrio",
    "albi_brick",
    "san_marco",
    "salisbury_spire",
    "st_pauls_london",
    "hagia_sophia",
    "pisa_miracoli",
    "westminster_henry7",
    "cologne_west",
    "sagrada_nativity",
    "venice_salute",
    "durham_nave",
    "strasbourg_spire",
    "beauvais_choir",
    "speyer_imperial",
    "aachen_palatine",
    "seville_giralda",
    "reims_coronation",
    "gloucester_cloister",
    "st_stephens_vienna",
    "monreale_cloister",
    "batalha_capelas",
    "lincoln_crazy_vault",
    "san_vitale_ravenna",
    "fontenay_abbey",
    "santa_maria_novella",
)


def builder(name):
    """Resolve members() generator for a registered neon cathedral monument."""
    if name not in STREAMS:
        raise KeyError(f"Unknown neon cathedral monument: {name!r}")
    return import_module(f".neon_cathedral_{name}", __package__).members
