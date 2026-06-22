"""Example comparing performance of element lookup in lists versus sets."""

import perfplot


def list_lookup(lst: list[int]) -> bool:
    """Check if element is in the list.

    Returns
    -------
    bool
        True if element is found, False otherwise.

    """
    return -1 in lst


def set_lookup(st: set[int]) -> bool:
    """Check if element is in the set.

    Returns
    -------
    bool
        True if element is found, False otherwise.

    """
    return -1 in st


def setup_list(n: int) -> list[int]:
    """Prepare a list of size n.

    Returns
    -------
    list[int]
        The prepared list.

    """
    return list(range(n))


def setup_set(n: int) -> set[int]:
    """Prepare a set of size n.

    Returns
    -------
    set[int]
        The prepared set.

    """
    return set(range(n))


if __name__ == "__main__":
    perfplot.show(
        setup=[setup_list, setup_set],
        kernels=[list_lookup, set_lookup],
        labels=["list", "set"],
        n_range=[2**k for k in range(4, 15)],
        xlabel="Number of elements",
    )
