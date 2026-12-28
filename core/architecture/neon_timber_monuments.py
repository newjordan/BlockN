"""Standalone registry for Neon Monumental World Timber & Heavy Carpentry masterworks."""
from importlib import import_module

STREAMS = (
    'kizhi_pogost',
    'jiaolou_tower',
    'westminster_hall',
    'borgund_stave',
    'grubenmann_bridge',
    'changdeok_injeongjeon',
    'todaiji_nandaimon',
    'yingxian_pagoda',
    'kintai_archbridge',
    'tongkonan_toraja',
    'sazaedo_helix',
    'dong_drumtower',
    'swidnica_peace',
    'shwenandaw_kyaung',
    'nyatapola_bhaktapur',
    'maramures_surdesti',
    'zaanse_windmill',
    'haida_longhouse',
    'horyuji_gojunoto',
    'kerimaki_cathedral',
    'padmanabhapuram_palace',
    'bandjoun_chefferie',
    'chiloe_castro',
    'shirakawa_gassho',
    'punakha_bazham',
    'maori_wharenui',
    'rumah_gadang',
    'kammerzell_guildhouse',
    'izumo_taisha',
    'khiva_juma',
    'cressing_wheatbarn',
    'petajavesi_church',
    'sanjusangendo_hall',
    'bangkok_sanctuary',
    'kyoto_kiyomizu',
    'luzern_kapellbruecke',
    'timberline_lodge',
    'chengyang_windrain',
    'st_georges_georgetown',
    'fujian_chengqilou',
    'shuri_seiden',
    'bergen_bryggen',
)


def builder(name):
    """Resolve members(**options) for a registered monumental timber masterwork."""
    if name not in STREAMS:
        raise KeyError(f'Unknown neon timber monument: {name!r}')
    return import_module(f'.neon_timber_{name}', __package__).members
