"""Graph-cursor transitions shared by Living Data and the native map table."""


def declared_exit(source, target, relationship, edge_source, edge_target, edge_relationship):
    return source == edge_source and target == edge_target and relationship == edge_relationship


class MapState:
    """A map cursor over the node and relationship slots of a Living Data graph."""

    def __init__(self, start: int, revision: int = 0) -> None:
        self.at = start
        self.revision = revision

    def move(self, target: int, relationship: int, outgoing: bool, expected_revision: int,
             sources, targets, relationships, edge_count: int, node_count: int) -> bool:
        if expected_revision != self.revision or target < 0 or target >= node_count:
            return False
        source = self.at if outgoing else target
        destination = target if outgoing else self.at
        found = False
        for index in range(edge_count):
            found = found or declared_exit(source, destination, relationship,
                                           sources[index], targets[index], relationships[index])
        if found:
            self.at = target
            self.revision += 1
        return found


def map_move_row(at, revision, target, relationship, outgoing, expected_revision,
                 sources, targets, relationships, edge_count, node_count):
    """Compile the map transition with the Nodus table's column ABI."""
    state = MapState(int(at[0]), int(revision[0]))
    accepted = state.move(
        int(target[0]), int(relationship[0]), bool(outgoing[0]),
        int(expected_revision[0]), sources, targets, relationships,
        int(edge_count[0]), int(node_count[0]),
    )
    return at * 0 + state.at, revision * 0 + state.revision, at * 0 + int(accepted)
