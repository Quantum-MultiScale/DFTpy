import numpy as np
import collections
from mpi4py_fft import PFFT, newDistArray
from mpi4py import MPI

from dftpy.constants import environ

# Global variables
fft_saved = collections.OrderedDict()
#-----------------------------------------------------------------------
class MPI4PYFFTRUN :
    def __init__(self, grid, forward = True, backend = None, fft = None, **kwargs):
        if fft is None :
            # full has to go through as well as cplx.  A grid built with
            # full=True but cplx=False (LocalPseudo.core_density makes one)
            # took its local slices from a c2c plan, because grid.local_slice
            # does pass full down -- but this call did not, so it asked for an
            # r2c plan and the half-length last axis met the full one:
            #   could not broadcast (320,40,80) into (320,40,41)
            # Until 2026-10-26 the plan cache was keyed on id(comm) alone and
            # returned the c2c plan here regardless of the dtype asked for, so
            # this line was wrong and worked anyway.  Keying the cache
            # properly made the latent bug reachable; it is not the cause.
            fft = get_mpi4py_fft(grid.mp.comm, grid.nrR, decomposition=grid.mp.decomposition,
                                 backend=backend, cplx = grid.cplx,
                                 full = kwargs.pop('full', grid.full), **kwargs)
        # self.arr = newDistArray(fft, False, view = True)
        # self.arr_g = newDistArray(fft, True, view = True)
        self.arr = newDistArray(fft, False)
        self.arr_g = newDistArray(fft, True)
        self.forward = forward
        self.fft = fft

    def __call__(self, input_array, *args, **kwargs):
        if self.forward :
            value = self.arr
            results = self.arr_g
            value[:] = input_array
            results = self.fft.forward(value, results, normalize=False)
        else :
            value = self.arr_g
            results = self.arr
            value[:] = input_array
            # results = self.fft.backward(value, results, normalize=False)
            results = self.fft.backward(value, results, normalize=True)
        return results


def get_mpi4py_fft(comm, nr, decomposition = 'Slab', backend = None, grid = None, max_saved = 10, cplx = False, full = False, **kwargs):
    """
    Note :
        'max_saved' means the number of fft objects saved. It should be manual release. see MP.free()
    """
    fft_support = ['pyfftw', 'numpy','scipy', 'mkl_fft']
    # fft_support = ['fftw', 'pyfftw', 'numpy','scipy', 'mkl_fft']
    if backend not in fft_support :
        backend = environ["FFTLIB"]
    if backend not in fft_support :
        backend = 'numpy'

    cplx = cplx or full
    if cplx :
        backend = 'numpy' # If cplx, use numpy for safe
        dtype = np.complex128
    else :
        dtype = np.float64

    global fft_saved
    # The key has to carry dtype, decomposition and backend, not just the
    # communicator: a real r2c plan and a complex one for the SAME global
    # shape have different local slices, and handing one back for the other
    # makes the pencil transpose fail with "Message truncated". Keying on
    # id(comm) alone also meant one plan per communicator, so any second
    # shape evicted the first and the two thrashed.
    key = (id(comm), tuple(int(n) for n in nr), np.dtype(dtype).str,
           str(decomposition), str(backend))
    saved = 0
    item = fft_saved.get(key, None)
    if item is not None and item.global_shape() == tuple(nr):
        saved = 1
    saved = comm.allreduce(saved, op=MPI.MIN)
    if saved :
        fft = fft_saved[key]
    else :
        if decomposition == 'Slab' :
            fft = PFFT(comm, nr, axes=(0, 1, 2), dtype=dtype, grid=(-1,), backend = backend)
        else :
            fft = PFFT(comm, nr, axes=(0, 1, 2), dtype=dtype, backend = backend)
        if len(fft_saved) >= max_saved :
            # NOT `for key in ...`: that rebinds the key this plan is about to
            # be stored under, so every plan after the tenth overwrote the one
            # just evicted.
            for oldest in fft_saved :
                delfft = fft_saved.pop(oldest)
                delfft.destroy()
                break
        fft_saved[key] = fft
    return fft

def mpi_fft(grid, **kwargs):
    fft_object = MPI4PYFFTRUN(grid, forward = True, **kwargs)
    return fft_object

def mpi_ifft(grid, **kwargs):
    fft_object = MPI4PYFFTRUN(grid, forward = False, **kwargs)
    return fft_object
