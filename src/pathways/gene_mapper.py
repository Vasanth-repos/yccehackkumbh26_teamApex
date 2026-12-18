"""Deterministic human gene identifier & alias resolution without arbitrary duplication."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from src.pathways.string_loader import StringProteinInfo


@dataclass(frozen=True)
class GeneMappingOutcome:
    """Result of resolving one variant's gene annotation against STRING and Reactome."""

    raw_gene_symbol: Optional[str]
    raw_ensembl_gene_id: Optional[str]
    mapped_gene_symbol: Optional[str]
    mapped_string_id: Optional[str]
    mapped_ensembl_gene_id: Optional[str]
    in_string: bool
    in_reactome: bool
    mapping_status: str  # "mapped_string_and_reactome", "mapped_string_only", "mapped_reactome_only", "ambiguous", "unresolved"
    resolution_method: str
    ambiguous_candidates: Tuple[str, ...] = ()


@dataclass
class GeneMapper:
    """Harmonized lookup across STRING v12.5 preferred names, aliases, Ensembl IDs, and Reactome."""

    preferred_name_to_sid: Dict[str, str]
    sid_to_preferred_name: Dict[str, str]
    sid_to_ensembl_ids: Dict[str, List[str]]
    hgnc_symbol_map: Dict[str, Set[str]]
    alias_symbol_map: Dict[str, Set[str]]
    ensembl_gene_map: Dict[str, Set[str]]
    entrez_map: Dict[str, Set[str]]
    reactome_genes: Set[str]
    gene_length_bp_by_symbol: Dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_raw_tables(
        cls,
        protein_info: Dict[str, StringProteinInfo],
        hgnc_symbol_map: Dict[str, Set[str]],
        alias_symbol_map: Dict[str, Set[str]],
        ensembl_gene_map: Dict[str, Set[str]],
        entrez_map: Dict[str, Set[str]],
        reactome_genes: Set[str],
    ) -> "GeneMapper":
        pref_to_sid: Dict[str, str] = {}
        sid_to_pref: Dict[str, str] = {}
        length_by_sym: Dict[str, int] = {}
        for sid, info in protein_info.items():
            sym_u = info.preferred_name.strip().upper()
            pref_to_sid[sym_u] = sid
            sid_to_pref[sid] = sym_u
            if info.protein_size_aa > 0:
                length_by_sym[sym_u] = int(info.protein_size_aa * 3)

        sid_to_ensg: Dict[str, List[str]] = {}
        for ensg, sids in ensembl_gene_map.items():
            for sid in sids:
                sid_to_ensg.setdefault(sid, []).append(ensg)

        return cls(
            preferred_name_to_sid=pref_to_sid,
            sid_to_preferred_name=sid_to_pref,
            sid_to_ensembl_ids=sid_to_ensg,
            hgnc_symbol_map=hgnc_symbol_map,
            alias_symbol_map=alias_symbol_map,
            ensembl_gene_map=ensembl_gene_map,
            entrez_map=entrez_map,
            reactome_genes={g.strip().upper() for g in reactome_genes if g.strip()},
            gene_length_bp_by_symbol=length_by_sym,
        )

    def _status(self, in_string: bool, in_reactome: bool) -> str:
        if in_string and in_reactome:
            return "mapped_string_and_reactome"
        if in_string:
            return "mapped_string_only"
        if in_reactome:
            return "mapped_reactome_only"
        return "unresolved"

    def _pick_ensembl_for_sid(self, sid: str, fallback: Optional[str]) -> Optional[str]:
        candidates = self.sid_to_ensembl_ids.get(sid)
        if candidates:
            return sorted(candidates)[0]
        return fallback

    def resolve(
        self,
        gene_symbol: Optional[str] = None,
        ensembl_gene_id: Optional[str] = None,
        entrez_gene_id: Optional[str] = None,
    ) -> GeneMappingOutcome:
        """Resolve raw identifiers strictly without inventing or duplicating ambiguous targets."""
        raw_sym = gene_symbol.strip() if gene_symbol and str(gene_symbol).strip() else None
        raw_ensg = ensembl_gene_id.strip() if ensembl_gene_id and str(ensembl_gene_id).strip() else None
        raw_entrez = entrez_gene_id.strip() if entrez_gene_id and str(entrez_gene_id).strip() else None

        sym_u = raw_sym.upper() if raw_sym else None
        ensg_u = raw_ensg.upper().split(".", 1)[0] if raw_ensg else None

        # Ignore sentinel missing placeholders
        if sym_u in {".", "NA", "NAN", "NONE", "UNKNOWN", ""}:
            sym_u = None
            raw_sym = None
        if ensg_u in {".", "NA", "NAN", "NONE", "UNKNOWN", ""}:
            ensg_u = None
            raw_ensg = None
        if sym_u and sym_u.startswith("ENSG") and not ensg_u:
            ensg_u = sym_u.split(".", 1)[0]
            sym_u = None

        if sym_u is None and ensg_u is None and raw_entrez is None:
            return GeneMappingOutcome(
                raw_gene_symbol=raw_sym,
                raw_ensembl_gene_id=raw_ensg,
                mapped_gene_symbol=None,
                mapped_string_id=None,
                mapped_ensembl_gene_id=None,
                in_string=False,
                in_reactome=False,
                mapping_status="unresolved",
                resolution_method="missing_gene_identifier",
            )

        # 1. Exact STRING preferred_name match (guaranteed 1-to-1)
        if sym_u and sym_u in self.preferred_name_to_sid:
            sid = self.preferred_name_to_sid[sym_u]
            in_rx = sym_u in self.reactome_genes
            return GeneMappingOutcome(
                raw_gene_symbol=raw_sym,
                raw_ensembl_gene_id=raw_ensg,
                mapped_gene_symbol=sym_u,
                mapped_string_id=sid,
                mapped_ensembl_gene_id=ensg_u or self._pick_ensembl_for_sid(sid, None),
                in_string=True,
                in_reactome=in_rx,
                mapping_status=self._status(True, in_rx),
                resolution_method="string_preferred_name_exact",
            )

        # 2. Exact Reactome canonical symbol match (even if absent from STRING!)
        # Still check if HGNC/Ensembl/alias unambiguously links to STRING; if ambiguous or absent, retain Reactome symbol.
        ambiguous_notes: List[str] = []

        # 3. Direct STRING protein ID passed as symbol
        if sym_u and sym_u.startswith("9606.ENSP") and sym_u in self.sid_to_preferred_name:
            canon = self.sid_to_preferred_name[sym_u]
            in_rx = canon in self.reactome_genes
            return GeneMappingOutcome(
                raw_gene_symbol=raw_sym,
                raw_ensembl_gene_id=raw_ensg,
                mapped_gene_symbol=canon,
                mapped_string_id=sym_u,
                mapped_ensembl_gene_id=ensg_u or self._pick_ensembl_for_sid(sym_u, None),
                in_string=True,
                in_reactome=in_rx,
                mapping_status=self._status(True, in_rx),
                resolution_method="string_protein_id_exact",
            )

        # 4. Ensembl gene ID lookup
        if ensg_u and ensg_u in self.ensembl_gene_map:
            cands = sorted(self.ensembl_gene_map[ensg_u])
            if len(cands) == 1:
                sid = cands[0]
                canon = self.sid_to_preferred_name[sid]
                in_rx = canon in self.reactome_genes
                return GeneMappingOutcome(
                    raw_gene_symbol=raw_sym,
                    raw_ensembl_gene_id=raw_ensg,
                    mapped_gene_symbol=canon,
                    mapped_string_id=sid,
                    mapped_ensembl_gene_id=ensg_u,
                    in_string=True,
                    in_reactome=in_rx,
                    mapping_status=self._status(True, in_rx),
                    resolution_method="ensembl_gene_id_unique",
                )
            if sym_u:
                for sid in cands:
                    if self.sid_to_preferred_name.get(sid) == sym_u:
                        in_rx = sym_u in self.reactome_genes
                        return GeneMappingOutcome(
                            raw_gene_symbol=raw_sym,
                            raw_ensembl_gene_id=raw_ensg,
                            mapped_gene_symbol=sym_u,
                            mapped_string_id=sid,
                            mapped_ensembl_gene_id=ensg_u,
                            in_string=True,
                            in_reactome=in_rx,
                            mapping_status=self._status(True, in_rx),
                            resolution_method="ensembl_gene_id_disambiguated_by_symbol",
                        )
            ambiguous_notes = [self.sid_to_preferred_name.get(c, c) for c in cands]

        # 5. Official HGNC symbol alias map
        if sym_u and sym_u in self.hgnc_symbol_map:
            cands = sorted(self.hgnc_symbol_map[sym_u])
            if len(cands) == 1:
                sid = cands[0]
                canon = self.sid_to_preferred_name[sid]
                in_rx = canon in self.reactome_genes or sym_u in self.reactome_genes
                return GeneMappingOutcome(
                    raw_gene_symbol=raw_sym,
                    raw_ensembl_gene_id=raw_ensg,
                    mapped_gene_symbol=canon,
                    mapped_string_id=sid,
                    mapped_ensembl_gene_id=ensg_u or self._pick_ensembl_for_sid(sid, None),
                    in_string=True,
                    in_reactome=in_rx,
                    mapping_status=self._status(True, in_rx),
                    resolution_method="hgnc_symbol_unique",
                )
            ambiguous_notes = [self.sid_to_preferred_name.get(c, c) for c in cands]

        # 6. Previous / alias HGNC symbol map (strictly unique only)
        if sym_u and sym_u in self.alias_symbol_map and not ambiguous_notes:
            cands = sorted(self.alias_symbol_map[sym_u])
            if len(cands) == 1:
                sid = cands[0]
                canon = self.sid_to_preferred_name[sid]
                in_rx = canon in self.reactome_genes or sym_u in self.reactome_genes
                return GeneMappingOutcome(
                    raw_gene_symbol=raw_sym,
                    raw_ensembl_gene_id=raw_ensg,
                    mapped_gene_symbol=canon,
                    mapped_string_id=sid,
                    mapped_ensembl_gene_id=ensg_u or self._pick_ensembl_for_sid(sid, None),
                    in_string=True,
                    in_reactome=in_rx,
                    mapping_status=self._status(True, in_rx),
                    resolution_method="hgnc_alias_unique",
                )
            ambiguous_notes = [self.sid_to_preferred_name.get(c, c) for c in cands]

        # 7. Entrez gene ID lookup
        if raw_entrez and raw_entrez not in {"0", ".", "NA"} and raw_entrez.upper() in self.entrez_map:
            cands = sorted(self.entrez_map[raw_entrez.upper()])
            if len(cands) == 1:
                sid = cands[0]
                canon = self.sid_to_preferred_name[sid]
                in_rx = canon in self.reactome_genes
                return GeneMappingOutcome(
                    raw_gene_symbol=raw_sym,
                    raw_ensembl_gene_id=raw_ensg,
                    mapped_gene_symbol=canon,
                    mapped_string_id=sid,
                    mapped_ensembl_gene_id=ensg_u or self._pick_ensembl_for_sid(sid, None),
                    in_string=True,
                    in_reactome=in_rx,
                    mapping_status=self._status(True, in_rx),
                    resolution_method="entrez_id_unique",
                )

        # 8. If symbol is directly in Reactome (even without STRING membership), preserve it!
        if sym_u and sym_u in self.reactome_genes:
            return GeneMappingOutcome(
                raw_gene_symbol=raw_sym,
                raw_ensembl_gene_id=raw_ensg,
                mapped_gene_symbol=sym_u,
                mapped_string_id=None,
                mapped_ensembl_gene_id=ensg_u,
                in_string=False,
                in_reactome=True,
                mapping_status="mapped_reactome_only",
                resolution_method="reactome_direct_without_string",
                ambiguous_candidates=tuple(sorted(set(ambiguous_notes))),
            )

        if ambiguous_notes:
            return GeneMappingOutcome(
                raw_gene_symbol=raw_sym,
                raw_ensembl_gene_id=raw_ensg,
                mapped_gene_symbol=None,
                mapped_string_id=None,
                mapped_ensembl_gene_id=ensg_u,
                in_string=False,
                in_reactome=False,
                mapping_status="ambiguous",
                resolution_method="ambiguous_alias_multiple_candidates",
                ambiguous_candidates=tuple(sorted(set(ambiguous_notes))),
            )

        return GeneMappingOutcome(
            raw_gene_symbol=raw_sym,
            raw_ensembl_gene_id=raw_ensg,
            mapped_gene_symbol=sym_u,
            mapped_string_id=None,
            mapped_ensembl_gene_id=ensg_u,
            in_string=False,
            in_reactome=False,
            mapping_status="unresolved",
            resolution_method="unmapped_in_string_and_reactome",
        )


def check_local_vep_availability() -> Dict[str, Any]:
    """Detect whether an offline local Ensembl VEP installation is available on localhost.

    Patient records are NEVER transmitted to external REST/API services.
    """
    vep_bin = shutil.which("vep")
    if not vep_bin:
        return {
            "available": False,
            "binary": None,
            "offline_only": True,
            "note": "Local Ensembl VEP CLI not installed; using input MAF/VCF annotations and local references without external upload.",
        }
    try:
        proc = subprocess.run(
            [vep_bin, "--help"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        ok = proc.returncode == 0
    except OSError:
        ok = False
    return {
        "available": ok,
        "binary": vep_bin if ok else None,
        "offline_only": True,
        "note": "Local offline Ensembl VEP detected." if ok else "VEP binary found but --help failed.",
    }
