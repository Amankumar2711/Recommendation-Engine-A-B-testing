from src.api.ab_router import assign_variant, VARIANT_A, VARIANT_B


def test_assignment_is_deterministic():
    user_id = "user_123"
    first = assign_variant(user_id)
    second = assign_variant(user_id)
    assert first == second


def test_assignment_returns_valid_variant():
    result = assign_variant("user_456")
    assert result in {VARIANT_A, VARIANT_B}


def test_split_ratio_roughly_respected():
    """With a 0.5 split, roughly half of a large sample should land in each
    variant. This isn't a strict guarantee (it's hash-based, not truly
    random), but it should be close for a large enough sample."""
    n = 5000
    variant_b_count = sum(
        1 for i in range(n) if assign_variant(f"user_{i}", split_ratio=0.5) == VARIANT_B
    )
    ratio = variant_b_count / n
    assert 0.45 < ratio < 0.55


def test_split_ratio_zero_gives_all_variant_a():
    for i in range(100):
        assert assign_variant(f"user_{i}", split_ratio=0.0) == VARIANT_A


def test_split_ratio_one_gives_all_variant_b():
    for i in range(100):
        assert assign_variant(f"user_{i}", split_ratio=1.0) == VARIANT_B
