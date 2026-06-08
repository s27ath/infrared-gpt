from rapidfuzz import fuzz
from config import IR_TAGS

_IR_KEYWORDS = ["infrared","thermography","emissivity","NETD","MRTD","radiometry",
                "thermal","LWIR","MWIR","microbolometer","NUC","calibration"]

def is_infrared(hits) -> bool:
    for _, meta in hits:
        if set(meta.get("tags", [])) & IR_TAGS:
            return True
    for doc, _ in hits:
        if any(fuzz.partial_ratio(k, doc) > 80 for k in _IR_KEYWORDS):
            return True
    return False
