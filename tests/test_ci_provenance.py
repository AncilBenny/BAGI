from bagi.ci_provenance import inspect_pr_merge


def test_exact_pr_merge_provenance_is_accepted() -> None:
    result = inspect_pr_merge(
        checkout_sha="merge",
        github_sha="merge",
        parents=["base", "head"],
        base_sha="base",
        head_sha="head",
    )
    assert result["valid"] is True
    assert result["checkout_matches_github_sha"] is True
    assert result["parents_match_event_order"] is True


def test_checkout_sha_mismatch_is_rejected_and_reported() -> None:
    result = inspect_pr_merge(
        checkout_sha="merge",
        github_sha="head",
        parents=["base", "head"],
        base_sha="base",
        head_sha="head",
    )
    assert result["valid"] is False
    assert result["checkout_matches_github_sha"] is False
    assert result["parents_match_event_order"] is True
    assert result["checkout_sha"] == "merge"
    assert result["github_sha"] == "head"


def test_parent_order_or_value_mismatch_is_rejected_and_reported() -> None:
    result = inspect_pr_merge(
        checkout_sha="merge",
        github_sha="merge",
        parents=["head", "base"],
        base_sha="base",
        head_sha="head",
    )
    assert result["valid"] is False
    assert result["checkout_matches_github_sha"] is True
    assert result["parents_match_event_order"] is False
    assert result["observed_parents"] == ["head", "base"]
    assert result["expected_parents"] == ["base", "head"]
