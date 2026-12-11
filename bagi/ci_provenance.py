"""Fail-closed PR merge provenance checks with actionable diagnostics."""
from __future__ import annotations

from collections.abc import Sequence


def inspect_pr_merge(
    *,
    checkout_sha: str,
    github_sha: str,
    parents: Sequence[str],
    base_sha: str,
    head_sha: str,
) -> dict[str, object]:
    """Return observed provenance and independent exact-match predicates."""
    observed_parents = list(parents)
    expected_parents = [base_sha, head_sha]
    checkout_matches_event = checkout_sha == github_sha
    parents_match_event = observed_parents == expected_parents
    return {
        "checkout_sha": checkout_sha,
        "github_sha": github_sha,
        "observed_parents": observed_parents,
        "expected_parents": expected_parents,
        "checkout_matches_github_sha": checkout_matches_event,
        "parents_match_event_order": parents_match_event,
        "valid": checkout_matches_event and parents_match_event,
    }
