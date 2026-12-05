"""The caller's thread count, and the ceiling it puts on scorch's own teams.

scorch sizes each parallel team from the work, and with nothing set it may use every processor
the process can run on -- more than torch's pool on a hybrid CPU, where torch keeps to the
performance cores. Once a thread count has been set, every team scorch launches stays within it.
The rule and its one blind spot are stated where it is enforced, in ``scorch_policy.h``
("The caller's thread setting").
"""

import torch

import scorch_ops as _native  # type: ignore[import-not-found]


def set_num_threads(n: int) -> None:
    """Set the thread count for PyTorch and for Scorch's kernels.

    Calls ``torch.set_num_threads(n)`` and records that a count was set. With no
    count set, Scorch sizes each parallel region from its work, up to the number of
    processors the process may run on. Once a count is set, no region Scorch sizes
    runs more threads than the smaller of ``n`` and that number of processors.

    Scorch also treats these as a count set: ``OMP_NUM_THREADS`` or
    ``MKL_NUM_THREADS`` in the environment at ``import scorch``, and a call to
    ``torch.set_num_threads`` after the import that changes PyTorch's count. It
    cannot see a call to ``torch.set_num_threads`` made before the import, or one
    that sets the count PyTorch had at the import. This function covers both cases.

    Parameters
    ----------
    n : int
        The thread count, as ``torch.set_num_threads`` takes it.

    Returns
    -------
    None

    Examples
    --------
    >>> import torch
    >>> import scorch
    >>> scorch.set_num_threads(2)
    >>> torch.get_num_threads()
    2
    """
    torch.set_num_threads(n)
    _native.thread_policy_record_setting()
