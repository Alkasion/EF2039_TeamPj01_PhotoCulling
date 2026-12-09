"""Tests for the union-find and for turning pairwise matches into groups."""

from photocull.duplicates.grouping import UnionFind, build_groups


def test_union_find_starts_with_separate_items():
    """Before any union, every item is alone in its own set."""
    sets = UnionFind(3)

    assert len({sets.find(0), sets.find(1), sets.find(2)}) == 3


def test_union_find_merges_chained_items():
    """A~B and B~C puts A, B and C in the same set; D stays separate."""
    sets = UnionFind(4)
    sets.union(0, 1)
    sets.union(1, 2)

    assert sets.find(0) == sets.find(1) == sets.find(2)
    assert sets.find(3) != sets.find(0)


def test_chained_matches_form_one_group():
    """Matches (0,1) and (1,2) give a single group of three."""
    groups = build_groups(4, hash_matches=[(0, 1), (1, 2)], embedding_matches=[])

    assert groups == [([0, 1, 2], "exact")]


def test_items_without_matches_are_not_groups():
    """Groups need at least two members, so unmatched items are left out."""
    assert build_groups(3, hash_matches=[], embedding_matches=[]) == []


def test_group_needing_an_embedding_match_is_near():
    """A group that only holds together through an embedding match is "near"."""
    groups = build_groups(3, hash_matches=[(0, 1)], embedding_matches=[(1, 2)])

    assert groups == [([0, 1, 2], "near")]


def test_group_fully_connected_by_hashes_stays_exact():
    """An extra embedding match inside a hash-connected group changes nothing."""
    groups = build_groups(2, hash_matches=[(0, 1)], embedding_matches=[(0, 1)])

    assert groups == [([0, 1], "exact")]


def test_groups_are_ordered_by_first_member():
    """The order of the matches does not affect the order of the groups."""
    groups = build_groups(5, hash_matches=[(3, 4), (2, 0)], embedding_matches=[])

    assert groups == [([0, 2], "exact"), ([3, 4], "exact")]
