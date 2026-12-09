"""Turn pairwise matches ("photo 2 looks like photo 5") into duplicate groups.

Matches come in pairs, but the user wants groups. If A matches B and B matches
C, all three belong together even when A and C were never matched directly.
Union-find (also called disjoint-set) is the classic data structure for this:
every item starts in its own set, and each match merges two sets.

The module also decides the label of each group:

* "exact" - the hash matches alone are enough to connect all members
* "near"  - at least one embedding match was needed to connect them
"""


class UnionFind:
    """A minimal union-find over the items 0 .. item_count - 1."""

    def __init__(self, item_count: int) -> None:
        # parent[i] points towards the representative ("root") of i's set.
        # At the start every item is its own root.
        self.parent = list(range(item_count))

    def find(self, item: int) -> int:
        """Return the root that identifies the set containing ``item``."""
        # Walk up until we reach an item that is its own parent.
        root = item
        while self.parent[root] != root:
            root = self.parent[root]

        # Path compression: point every visited item straight at the root,
        # so the next lookup is fast.
        while self.parent[item] != root:
            next_item = self.parent[item]
            self.parent[item] = root
            item = next_item

        return root

    def union(self, first_item: int, second_item: int) -> None:
        """Merge the sets that contain the two items."""
        first_root = self.find(first_item)
        second_root = self.find(second_item)
        if first_root != second_root:
            self.parent[second_root] = first_root


def build_groups(
    item_count: int,
    hash_matches: list[tuple[int, int]],
    embedding_matches: list[tuple[int, int]],
) -> list[tuple[list[int], str]]:
    """Merge all matches and return one (member_indices, kind) per group.

    Only groups with two or more members are returned. Members are listed in
    increasing index order, and groups are ordered by their first member.
    """
    # Sets built from the hash matches only: used to decide "exact" vs "near".
    hash_sets = UnionFind(item_count)
    for first_index, second_index in hash_matches:
        hash_sets.union(first_index, second_index)

    # Sets built from every match: these are the final groups.
    all_sets = UnionFind(item_count)
    for first_index, second_index in hash_matches + embedding_matches:
        all_sets.union(first_index, second_index)

    # Collect the members of each final set, keyed by the set's root.
    members_by_root: dict[int, list[int]] = {}
    for index in range(item_count):
        members_by_root.setdefault(all_sets.find(index), []).append(index)

    groups = []
    for members in members_by_root.values():
        # A photo without any match is not a duplicate of anything.
        if len(members) < 2:
            continue

        # If all members already share one hash set, no embedding match was needed.
        hash_roots = {hash_sets.find(index) for index in members}
        kind = "exact" if len(hash_roots) == 1 else "near"
        groups.append((members, kind))

    # Members were appended in index order, so sorting the groups by their
    # member lists orders them by first member.
    groups.sort()
    return groups
