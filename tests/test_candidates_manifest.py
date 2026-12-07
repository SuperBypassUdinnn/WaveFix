# Purpose: Cross-check the research candidate ledger against the license ledger.
# Data & Logic Flow: parse ``research/CANDIDATES.md``'s model table; for every
#   row whose Status is ``acquired``, assert ``research/LICENSES.md`` carries a
#   row for the same model with a source URL, a license, and a verification date.
#   Offline by design: reads only the two committed markdown files.
# Key Components: _parse_md_table, test_acquired_candidates_have_license_records

from __future__ import annotations

from pathlib import Path

import pytest

CANDIDATES = Path("research/CANDIDATES.md")
LICENSES = Path("research/LICENSES.md")


def _parse_md_table(path: Path) -> list[dict[str, str]]:
    """Parse a simple pipe table into a list of header->cell dicts."""
    rows: list[dict[str, str]] = []
    header: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|") or "---" in line:
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not header:
            header = cells
            continue
        if len(cells) == len(header):
            rows.append({key: value for key, value in zip(header, cells)})
    return rows


def _asset_name(cell: str) -> str:
    """Normalize a ledger asset cell (backtick-quoted name or plain) to its model id."""
    return cell.strip().strip("`")


@pytest.mark.skipif(
    not CANDIDATES.is_file() or not LICENSES.is_file(),
    reason="research/CANDIDATES.md or research/LICENSES.md missing",
)
def test_acquired_candidates_have_license_records() -> None:
    candidates = _parse_md_table(CANDIDATES)
    assert candidates, f"no candidate table rows parsed from {CANDIDATES}"
    acquired = {
        _asset_name(row["Model"])
        for row in candidates
        if row.get("Status", "").strip() == "acquired"
    }
    assert acquired, "no candidates with status 'acquired' (nothing to gate)"

    licenses = _parse_md_table(LICENSES)
    license_assets = {_asset_name(row.get("Asset / Model", "")) for row in licenses}

    missing = sorted(acquired - license_assets)
    assert not missing, f"acquired candidates without a LICENSES.md row: {missing}"

    for row in licenses:
        asset = _asset_name(row.get("Asset / Model", ""))
        if asset in acquired:
            assert row.get("Source", "").strip(), f"license row for {asset} lacks a source"
            assert row.get("License", "").strip(), f"license row for {asset} lacks a license"
            assert row.get("Verified", "").strip(), (
                f"license row for {asset} lacks a verification date"
            )
