"""Standalone registry for Neon Subagent 3 monumental Japanese carpentry masterworks."""
from importlib import import_module

STREAMS = (
    "matsumoto_crow",
    "daibutsuden_todaiji",
    "kinkaku_pavilion",
    "byodoin_wings",
    "kumamoto_honmaru",
    "nikko_yomeimon",
    "kiyomizu_butai",
    "horyuji_gojunoto",
    "itsukushima_torii",
    "himeji_shirasagi",
    "kintai_soribashi",
    "izumo_taisha",
    "shirakawa_gassho",
    "sazaedo_aizu",
    "ise_naiku",
    "sanjusangendo_hall",
    "tahoto_ishiyama",
    "azekura_shosoin",
    "kabuki_kanamaruza",
    "yumedono_horyuji",
    "shuri_seiden",
    "nanzenji_sanmon",
    "ginkaku_togudo",
    "inuyama_tenshu",
    "chusonji_konjikido",
    "osaka_tenshu",
    "horyuji_chumon",
    "nohgaku_butai",
    "toshodaiji_kondo",
    "shoro_todaiji",
    "kura_kurashiki",
    "katsura_rikyu",
    "sumiyoshi_taisha",
    "nijo_ninomaru",
    "hikone_tenshu",
    "fushimi_inari",
    "asakusa_kaminarimon",
    "yakushiji_toto",
    "dogo_onsen",
    "suwa_kaguraden",
    "ryoanji_karesansui",
    "mitokusan_nageiredo",
    "kenrokuen_kotoji",
    "engakuji_shariden",
)


def builder(name: str):
    """Return the `members` generator callable for a registered Japanese monument."""
    if name not in STREAMS:
        raise KeyError(f"Unknown neon_jp monument: {name!r}")
    return import_module(f".neon_jp_{name}", __package__).members
