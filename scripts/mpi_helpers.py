"""Error handling shared by the MPI scripts in this directory.

An uncaught error on one rank otherwise leaves the others waiting in the next
collective until the allocation runs out.
"""

import sys
import traceback


def run_on_root(comm, rank, setup):
    """Run ``setup`` on the root rank and make every rank agree on its outcome.

    Only the root rank does the set-up work, while the other ranks go straight
    to the collective orbit integration. If the set-up failed and the others
    were not told, they would wait in that collective forever. The outcome is
    therefore broadcast: on failure the root re-raises the error and the other
    ranks exit with status 1.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm or None
        The communicator (None for a serial run).
    rank : int
        This process's rank.
    setup : callable
        Called with no arguments on the root rank only.

    Returns
    -------
    result : object
        ``setup()``'s return value on the root rank, None elsewhere.
    """
    result = error = None
    if rank == 0:
        try:
            result = setup()
        except Exception as exc:  # re-raised below, after telling the others
            error = exc
    failed = error is not None
    if comm is not None:
        failed = comm.bcast(failed, root=0)
    if failed:
        if rank == 0:
            raise error
        sys.exit(1)
    return result


def abort_on_error(func):
    """Run ``func``, aborting every MPI rank if it raises.

    An exception on one rank otherwise leaves the others waiting forever in
    the next collective (for instance the orbit integration). The traceback is
    printed first, then ``MPI.COMM_WORLD.Abort(1)`` stops the whole job. In a
    serial run, or if MPI was never imported, the exception propagates as
    usual. ``SystemExit`` (argparse errors, the coordinated exit of
    :func:`run_on_root`) is not caught.

    Parameters
    ----------
    func : callable
        Called with no arguments.
    """
    try:
        func()
    except Exception:
        mpi = sys.modules.get("mpi4py.MPI")
        if mpi is None or mpi.COMM_WORLD.Get_size() == 1:
            raise
        traceback.print_exc()
        sys.stderr.flush()
        mpi.COMM_WORLD.Abort(1)
