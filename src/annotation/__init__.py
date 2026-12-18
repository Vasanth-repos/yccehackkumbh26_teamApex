"""Variant annotation, TCGA MC3 recurrence, Cancer Hotspots lookup, and prioritization."""

from src.annotation.hotspots_lookup import HotspotCatalogue, HotspotMatch, load_hotspot_catalogue
from src.annotation.mc3_lookup import Mc3Index, Mc3VariantMatch, ensure_mc3_index
from src.annotation.prioritizer import prioritize_variants

__all__ = [
    "HotspotCatalogue",
    "HotspotMatch",
    "load_hotspot_catalogue",
    "Mc3Index",
    "Mc3VariantMatch",
    "ensure_mc3_index",
    "prioritize_variants",
]
