"""Bidirectional editor: declarative EditPatch -> surgical source/config patches, verified on a
shadow overlay before any byte of the user's repo is touched."""


class EditError(ValueError):
    """An operation cannot be applied safely (reported in the verification report)."""
