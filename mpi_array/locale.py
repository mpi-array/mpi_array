"""
==================================
The :mod:`mpi_array.locale` Module
==================================

Defines :obj:`LndarrayProxy` class and factory functions for
creating multi-dimensional arrays where memory is allocated
using :meth:`mpi4py.MPI.Win.Allocate_shared` or :meth:`mpi4py.MPI.Win.Allocate`.

Classes
=======

.. autosummary::
   :toctree: generated/

   lndarray - Sub-class of :obj:`numpy.ndarray` which uses MPI allocated memory buffer.
   win_lndarray - Sub-class of :obj:`numpy.ndarray` which allocates its memory in an MPI window.
   LndarrayProxy - Thin container for :obj:`lndarray` which provides convenience views.
   PartitionViewSlices - Container for per-rank slices for created locale extent array views.

Factory Functions
=================

.. autosummary::
   :toctree: generated/

   empty - Create uninitialised array.
   empty_like - Create uninitialised array same size/shape as another array.
   zeros - Create zero-initialised array.
   zeros_like - Create zero-initialised array same size/shape as another array.
   ones - Create one-initialised array.
   ones_like - Create one-initialised array same size/shape as another array.
   copy - Create a replica of a specified array.

Utilities
=========

.. autosummary::
   :toctree: generated/

   NdarrayMetaData - Strides, offset and order info.
   check_order - Checks the memory layout (order) argument, only C order is implemented.
   check_intra_partition_dims - Checks the partitioning of the locale arrays into tiles.

"""

from __future__ import absolute_import

import weakref as _weakref
import numpy as _np
import mpi4py.MPI as _mpi
import array_split as _array_split
from array_split.split import convert_halo_to_array_form as _convert_halo_to_array_form
import collections as _collections

from .license import license as _license, copyright as _copyright, version as _version
from .comms import create_distribution, get_win_memory
from .comms import deferred_frees as _deferred_frees
from .comms import WindowFree as _WindowFree
from .comms import get_canonical_dims as _get_canonical_dims
from .distribution import LocaleExtent as _LocaleExtent
from .distribution import HaloSubExtent as _HaloSubExtent
from .distribution import IndexingExtent as _IndexingExtent
from .utils import log_shared_memory_alloc as _log_shared_memory_alloc
from .utils import log_memory_alloc as _log_memory_alloc
from .utils import LruCache as _LruCache
from . import logging as _logging


__author__ = "Shane J. Latham"
__license__ = _license()
__copyright__ = _copyright()
__version__ = _version()


class NdarrayMetaData(object):

    """
    Encapsulates the strides, offset and order arguments of :obj:`LndarrayProxy`.
    """

    def __init__(self, offset, strides, order):
        """
        Construct.

        :type offset: :samp:`None` or :obj:`int`
        :param offset: Offset of array data in buffer.
        :type strides: :samp:`None` or sequence of :obj:`int`
        :param strides: Strides of data in memory.
        :type order: {:samp:`C`, :samp:`F`} or :samp:`None`
        :param order: Row-major (C-style) or column-major (Fortran-style) order.
        """
        object.__init__(self)
        self._strides = strides
        self._offset = offset
        self._order = order

    @property
    def order(self):
        """
        The memory layout, :samp:`'C'` (row-major) or :samp:`'F'` (column-major)
        or :samp:`None`.
        """
        return self._order


class win_lndarray(_np.ndarray):

    """
    Sub-class of :obj:`numpy.ndarray` which allocates buffer using
    MPI window allocated memory.
    """

    _comm = None
    _win = None
    #: Only the array which allocated the window frees it, not views or derived arrays.
    _owns_win = False
    #: The :obj:`mpi_array.comms.WindowFree` of the window this array allocated.
    _win_free = None
    #: The :obj:`mpi_array.globale.gndarray` whose :samp:`locale_get` (or :samp:`peer_rank_get`)
    #: fetched the elements of this array. Arrays made from this array get it too.
    #:
    #: This array keeps it alive, as do the views which these methods return where the region
    #: is local. So it is freed, collectively, at the same point on every process.
    _fetched_from = None

    def __new__(
        cls,
        shape,
        dtype=_np.dtype("float64"),
        buffer=None,
        offset=0,
        strides=None,
        order=None,
        comm=None,
        root_rank=0
    ):
        """
        Construct. When :samp:`{buffer}` is :samp:`None`, allocates shared memory
        (:meth:`mpi4py.MPI.Win.Allocate_shared`) when :samp:`{comm}.size > 1`, and
        uses :meth:`mpi4py.MPI.Win.Allocate` when :samp:`{comm}.size == 1`.

        :type shape: sequence of :obj:`int`
        :param shape: Shape of the array. When the memory is allocated, all processes
           of :samp:`{comm}` must pass the same shape: they share the memory.
        :type dtype: :obj:`numpy.dtype`
        :param dtype: Data type for elements of the array.
        :type buffer: :samp:`None` or :obj:`memoryview`
        :param buffer: The sequence of bytes providing array element storage.
           If :samp:`None`, the memory is allocated in an MPI window (collective
           over :samp:`{comm}`), otherwise no window is created.
        :type offset: :samp:`None` or :obj:`int`
        :param offset: Offset of array data in buffer, i.e where array begins in buffer
           (in buffer bytes).
        :type strides: :samp:`None` or sequence of :obj:`int`
        :param strides: Strides of data in memory.
        :type order: {:samp:`C`, :samp:`F`} or :samp:`None`
        :param order: Row-major (C-style) or column-major (Fortran-style) order.
        :type comm: :obj:`mpi4py.MPI.Comm`
        :param comm: Communicator used for allocating MPI window memory.
        :type root_rank: :obj:`int`
        :param root_rank: Rank (of :samp:`{comm}`) of the process which allocates the memory,
           the other processes of :samp:`{comm}` share it. Raises :obj:`ValueError` if it
           isn't a rank of :samp:`{comm}` (when the memory is allocated).
        """
        dtype = _np.dtype(dtype)
        if comm is None:
            raise ValueError("Got comm is None, require comm to be a valid mpi4py.MPI.Comm object")
        if comm is _mpi.COMM_NULL:
            raise ValueError(
                "Got comm is COMM_NULL, require comm to be a valid mpi4py.MPI.Comm object"
            )
        win = None
        if buffer is None:
            if not (0 <= root_rank < comm.size):
                raise ValueError(
                    "Got root_rank=%s, expected a rank of comm (of size %s)."
                    %
                    (root_rank, comm.size)
                )
            # All the processes of comm allocate (an array of the same shape), they free
            # the windows which all of them have deferred.
            _deferred_frees.note_allocation(comm, int(_np.prod(shape)) * dtype.itemsize)
            num_rank_bytes = 0
            rank_shape = shape
            if comm.rank == root_rank:
                num_rank_bytes = int(_np.prod(rank_shape) * dtype.itemsize)
            else:
                rank_shape = tuple(_np.zeros_like(rank_shape))

            logger = _logging.get_rank_logger(__name__ + "." + cls.__name__)

            if (_mpi.VERSION >= 3) and (comm.size > 1):
                _log_shared_memory_alloc(
                    logger.debug, "BEG: ", num_rank_bytes, rank_shape, dtype
                )
                win = \
                    _mpi.Win.Allocate_shared(
                        num_rank_bytes,
                        dtype.itemsize,
                        comm=comm
                    )
                _log_shared_memory_alloc(
                    logger.debug, "END: ", num_rank_bytes, rank_shape, dtype
                )
                buf_isize_pair = win.Shared_query(root_rank)
                buffer = buf_isize_pair[0]
            else:
                _log_memory_alloc(
                    logger.debug, "BEG: ", num_rank_bytes, rank_shape, dtype
                )
                win = _mpi.Win.Allocate(num_rank_bytes, dtype.itemsize, comm=comm)
                _log_memory_alloc(
                    logger.debug, "END: ", num_rank_bytes, rank_shape, dtype
                )
                buffer = get_win_memory(win)
        else:
            buffer = _np.frombuffer(buffer, dtype='B')
        # The window memory buffer is the base, not a numpy.ndarray of it. So
        # numpy.asarray of this array (a base class array) has this array as its base,
        # and doesn't skip it.
        self = \
            _np.ndarray.__new__(
                cls,
                shape,
                dtype,
                buffer,
                offset,
                strides,
                order
            )
        self._comm = comm
        self._win = win
        self._owns_win = win is not None
        if win is not None:
            self._win_free = _WindowFree(win, comm)

        return self

    def __array_finalize__(self, obj):
        """
        Sets the :attr:`comm` and :attr:`win` attributes of a view from :samp:`{obj}`.
        An array with its own memory (e.g. a copy or a ufunc output) has no window.
        Neither owns the window, so their :meth:`free` doesn't free it.

        :type obj: :obj:`object` or :samp:`None`
        :param obj: Object from which attributes are set.
        """
        if obj is None:
            return

        is_view = _np.may_share_memory(self, obj)
        self._comm = getattr(obj, '_comm', None) if is_view else None
        self._win = getattr(obj, '_win', None) if is_view else None
        self._owns_win = False
        # All arrays made from this array keep it alive, whether they are views or not.
        # Being a view can depend on the layout, and so differ between processes.
        self._fetched_from = getattr(obj, '_fetched_from', None)

    @property
    def comm(self):
        """
        The :obj:`mpi4py.MPI.Comm` communicator which was collectively used to allocate
        the buffer (memory) for this array.
        """
        return self._comm

    @property
    def win(self):
        """
        The :obj:`mpi4py.MPI.Win` window which was created when allocating
        the buffer (memory) for this array.
        """
        return self._win

    def free(self):
        """
        Frees the MPI window and its memory, collective over the processes of :attr:`comm`.
        Only the array which allocated the window frees it. Does nothing for views, copies
        and other derived arrays, or if the array was created from a :samp:`buffer`.

        It also does nothing if the window has already been freed. The array, and any views
        of it, must not be accessed after the window is freed.
        """
        if self._owns_win and (self._win_free is not None):
            self._win_free.free()

    def __del__(self):
        """
        Defers the collective free of the window to a point which all the processes
        of :attr:`comm` reach (see :obj:`mpi_array.comms.DeferredFrees`). Only the array
        which allocated the window does this. Garbage collection can happen at different
        points on different processes.

        Free explicitly (:meth:`free` or a :samp:`with` statement) to release the memory at
        once.
        """
        if self._owns_win and (self._win_free is not None):
            self._win_free.defer()

    def __enter__(self):
        """
        For use with :samp:`with` contexts.
        """
        return self

    def __exit__(self, type, value, traceback):
        """
        For use with :samp:`with` contexts. Calls :meth:`free` (collective), except
        when an exception is propagating. The other processes may never reach the
        collective free, so it is skipped, and the exception propagates without waiting.
        """
        if type is None:
            self.free()
        return False


class lndarray(_np.ndarray):

    """
    Sub-class of :obj:`numpy.ndarray` which requires :samp:`{buffer}` to
    be specified for instantiation.
    """

    #: The object which frees the memory of the array, such as the
    #: :obj:`mpi_array.globale.gndarray`. The views which :obj:`LndarrayProxy` returns hold
    #: it, which keeps it alive. Arrays made from a view (views and copies) get it too.
    #:
    #: It is not set for the locale array itself, as that would be a reference cycle.
    _memory_owner = None

    def __new__(
        cls,
        shape=None,
        dtype=_np.dtype("float64"),
        buffer=None,
        offset=0,
        strides=None,
        order=None
    ):
        """
        Construct an array of the memory :samp:`{buffer}` (e.g. the buffer of
        an :obj:`mpi_array.comms.RmaWindowBuffer`), which must be given.

        :type shape: sequence of :obj:`int`
        :param shape: Shape of the array.
        :type dtype: :obj:`numpy.dtype`
        :param dtype: Data type for elements of the array.
        :type buffer: :obj:`memoryview`
        :param buffer: The sequence of bytes providing array element storage.
           Raises :obj:`ValueError` if :samp:`{buffer} is None`.
        :type offset: :samp:`None` or :obj:`int`
        :param offset: Offset of array data in buffer, i.e where array begins in buffer
           (in buffer bytes).
        :type strides: :samp:`None` or sequence of :obj:`int`
        :param strides: Strides of data in memory.
        :type order: {:samp:`C`, :samp:`F`} or :samp:`None`
        :param order: Row-major (C-style) or column-major (Fortran-style) order.
        """

        if buffer is None:
            raise ValueError("Got buffer=None, require buffer allocated from LocaleComms.")

        self = \
            _np.ndarray.__new__(
                cls,
                shape,
                dtype,
                buffer,
                offset,
                strides,
                order
            )
        self._md = NdarrayMetaData(offset=offset, strides=strides, order=order)

        return self

    def __array_finalize__(self, obj):
        """
        Sets :attr:`md` attribute for :samp:`{self}`
        from :samp:`{obj}` if required.

        :type obj: :obj:`object` or :samp:`None`
        :param obj: Object from which attributes are set.
        """
        if obj is None:
            return

        self._md = getattr(obj, '_md', None)
        memory_owner = getattr(obj, '_memory_owner', None)
        # Whether an array is kept alive must not depend on the processes (the frees
        # are collective). So views and copies both get the owner. Whether NumPy makes a
        # view (e.g. ravel, reshape) can depend on the layout of a tile. An empty view
        # shares no memory.
        if memory_owner is not None:
            self._memory_owner = memory_owner

    @property
    def md(self):
        """
        Meta-data object of type :obj:`NdarrayMetaData`.
        """
        return self._md

    def free(self):
        """
        Does nothing: the array doesn't own its memory. The memory is freed with the
        windows of the :obj:`mpi_array.comms.RmaWindowBuffer` it belongs to, for example
        by :meth:`LndarrayProxy.free`.
        """
        pass


PartitionViewSlices = \
    _collections.namedtuple(
        "PartitionViewSlices",
        [
            "rank_view_slice_n",
            "rank_view_slice_h",
            "rank_view_relative_slice_n",
            "rank_view_partition_slice_h",
            "lndarray_view_slice_n"
        ]
    )
PartitionViewSlices.__doc__ =\
    """
    Stores multiple :obj:`tuple`-of-:obj:`slice` objects indicating
    the slice (tile) of the :obj:`lndarray` on which a :samp:`intra_locale_comm`
    rank MPI process operates.
    """
PartitionViewSlices.rank_view_slice_n.__doc__ =\
    """
    Slice indicating tile of the non-halo array.
    """
PartitionViewSlices.rank_view_slice_h.__doc__ =\
    """
    The slice :attr:`rank_view_slice_n` with halo added.
    """
PartitionViewSlices.rank_view_relative_slice_n.__doc__ =\
    """
    *Relative* slice which can be used to remove the
    halo elements from a view generated using :attr:`rank_view_slice_h`.
    """
PartitionViewSlices.rank_view_partition_slice_h.__doc__ =\
    """
    Slice indicating tile of the halo array.
    """
PartitionViewSlices.lndarray_view_slice_n.__doc__ =\
    """
    Slice for generating a view of a :obj:`lndarray` with
    the halo removed.
    """

#: Cache for locale array partitioning (least recently used are removed).
_intra_partition_cache = _LruCache(max_size=1024)


class LndarrayProxy(object):

    """
    Proxy for :obj:`lndarray` instances. Provides :samp:`peer_rank`
    views of the array for parallelism.
    """

    #: The "low index" indices.
    LO = _LocaleExtent.LO

    #: The "high index" indices.
    HI = _LocaleExtent.HI

    def __new__(
        cls,
        shape=None,
        dtype=_np.dtype("float64"),
        buffer=None,
        offset=0,
        strides=None,
        order=None,
        intra_locale_rank=None,
        intra_locale_size=0,
        intra_partition_dims=None,
        locale_extent=None,
        halo=None,
        comms_and_distrib=None,
        rma_window_buffer=None
    ):
        """
        Initialise, :samp:`{locale_extent}` must be specified (raises :obj:`ValueError`
        otherwise), it determines the shape of the locale array.

        :type shape: :samp:`None` or sequence of :obj:`int`
        :param shape: Shape of the array apportioned to this locale. If not :samp:`None`,
           it must equal :samp:`{locale_extent}.shape_h` (raises :obj:`ValueError` otherwise).
        :type dtype: :obj:`numpy.dtype`
        :param dtype: Data type for elements of the array.
        :type buffer: :obj:`memoryview`
        :param buffer: The sequence of bytes providing array element storage.
           Must be specified (not :samp:`None`).
        :type offset: :samp:`None` or :obj:`int`
        :param offset: Offset of array data in buffer, i.e where array begins in buffer
           (in buffer bytes).
        :type strides: :samp:`None` or sequence of :obj:`int`
        :param strides: Strides of data in memory.
        :type order: {:samp:`C`, :samp:`F`} or :samp:`None`
        :param order: Row-major (C-style) or column-major (Fortran-style) order.
        :type locale_extent: :obj:`mpi_array.distribution.LocaleExtent`
        :param locale_extent: The array extent to be allocated on this locale.
        """

        self = object.__new__(cls)

        # initialise these members before potential exceptions
        # because they are referenced in self.free.
        self._lndarray = None
        self.rma_window_buffer = None
        self._memory_owner_ref = None

        if locale_extent is None or (not isinstance(locale_extent, _LocaleExtent)):
            raise ValueError(
                "Got locale_extent=%s, expecting instance of type %s"
                %
                (locale_extent, _LocaleExtent)
            )
        if (shape is not None) and (not _np.all(locale_extent.shape_h == shape)):
            raise ValueError(
                "Got conflicting locale shape: shape=%s, locale_extent.shape_h=%s"
                %
                (shape, locale_extent.shape_h)
            )

        self._lndarray = \
            lndarray(
                shape=locale_extent.shape_h,
                dtype=dtype,
                buffer=buffer,
                offset=offset,
                strides=strides,
                order=order
            )
        self._intra_locale_rank = intra_locale_rank
        self._intra_locale_size = intra_locale_size
        self._requested_intra_partition_dims = intra_partition_dims
        if intra_partition_dims is None:
            intra_partition_dims = _np.zeros_like(locale_extent.shape_h)
        self._intra_partition_dims = intra_partition_dims
        self._locale_extent = locale_extent
        self._halo = _convert_halo_to_array_form(halo, self._locale_extent.ndim)
        self._intra_partition_dims, self._intra_partition = \
            self.calculate_intra_partition(
                intra_locale_size=self._intra_locale_size,
                intra_locale_dims=self._intra_partition_dims,
                intra_locale_rank=self._intra_locale_rank,
                extent=self._locale_extent,
                halo=self._halo
            )
        self.comms_and_distrib = comms_and_distrib
        self.rma_window_buffer = rma_window_buffer

        return self

    def free(self):
        """
        Release locale array memory and assign :samp:`None` to self attributes.
        """
        if self._lndarray is not None:
            self._lndarray.free()
            self._lndarray = None
        self._intra_locale_rank = None
        self._intra_locale_size = None
        self._intra_partition_dims = None
        self._locale_extent = None
        self._halo = None
        self._intra_partition_dims = None
        self._intra_partition = None
        self.comms_and_distrib = None
        if self.rma_window_buffer is not None:
            self.rma_window_buffer.free()
            self.rma_window_buffer = None

    def __del__(self):
        """
        Defers the collective free of the MPI windows of the array to a point which all
        processes reach (:meth:`mpi_array.comms.RmaWindowBuffer.defer_free`). Does nothing if
        the proxy has no windows of its own. Garbage collection can happen at different
        points on different processes.
        """
        rma_window_buffer = getattr(self, "rma_window_buffer", None)
        if rma_window_buffer is not None:
            rma_window_buffer.defer_free()

    def __enter__(self):
        """
        For use with :samp:`with` contexts.
        """
        return self

    def __exit__(self, type, value, traceback):
        """
        For use with :samp:`with` contexts. Calls :meth:`free` (can be collective),
        except when an exception is propagating. The other processes may never reach
        the collective free, so it is skipped, and the exception propagates without waiting.
        """
        if type is None:
            self.free()
        return False

    @staticmethod
    def calculate_intra_partition(
            intra_locale_size,
            intra_locale_dims,
            intra_locale_rank,
            extent,
            halo
    ):
        """
        Splits the part of a locale, without its halo, into a tile for each process of the
        locale. Returns the tile of one process. Makes no MPI calls.

        :type intra_locale_size: :obj:`int`
        :param intra_locale_size: The number of processes of the locale.
        :type intra_locale_dims: sequence of :obj:`int`
        :param intra_locale_dims: The number of tiles along each axis. A 0 lets the method
           choose, as in :func:`mpi_array.comms.get_canonical_dims`.
        :type intra_locale_rank: :obj:`int`
        :param intra_locale_rank: The rank of the process in the locale.
        :type extent: :obj:`mpi_array.distribution.LocaleExtent`
        :param extent: The extent of the locale, with its halo.
        :type halo: :samp:`(ndim, 2)` shaped :obj:`numpy.ndarray`
        :param halo: The width of the halo of the tiles, on the low and high sides of each
           axis. The method trims it to the halo of the locale.
        :rtype: :obj:`tuple`
        :return: The pair :samp:`({dims}, {slices})`: the number of tiles along each axis,
           and the :obj:`PartitionViewSlices` of the tile, in locale indices.
        """
        key = \
            (
                intra_locale_size,
                tuple(intra_locale_dims),
                intra_locale_rank,
                extent.to_tuple(),
                tuple(tuple(row) for row in halo.tolist())
            )
        partition_pair = _intra_partition_cache.get(key)

        if partition_pair is None:
            ndim = extent.ndim
            rank_view_slice_n = tuple()
            rank_view_slice_h = rank_view_slice_n
            rank_view_relative_slice_n = rank_view_slice_n
            rank_view_partition_h = rank_view_slice_n
            lndarray_view_slice_n = rank_view_slice_n

            if ndim > 0:
                intra_locale_dims = \
                    _get_canonical_dims(
                        intra_locale_size,
                        dims=intra_locale_dims,
                        shape=extent.shape_n
                    )
                if extent.size_n > 0:

                    shape_splitter = \
                        _array_split.ShapeSplitter(
                            array_shape=extent.shape_n,
                            axis=intra_locale_dims,
                            halo=0,
                            array_start=extent.start_n
                        )
                    split = shape_splitter.calculate_split()
                    rank_extent = \
                        _HaloSubExtent(
                            globale_extent=extent,
                            slice=split.flatten()[intra_locale_rank],
                            halo=halo
                        )
                    # Convert rank_extent_n and rank_extent_h from global-indices
                    # to local-indices
                    rank_extent = extent.globale_to_locale_extent_h(rank_extent)

                    rank_h_relative_extent_n = \
                        _IndexingExtent(
                            start=rank_extent.start_n - rank_extent.start_h,
                            stop=rank_extent.start_n - rank_extent.start_h + rank_extent.shape_n,
                        )

                    rank_view_slice_n = rank_extent.to_slice_n()
                    rank_view_slice_h = rank_extent.to_slice_h()
                    rank_view_relative_slice_n = rank_h_relative_extent_n.to_slice()
                    rank_view_partition_h = rank_view_slice_n
                    if _np.any(extent.halo > 0):
                        shape_splitter = \
                            _array_split.ShapeSplitter(
                                array_shape=extent.shape_h,
                                axis=intra_locale_dims,
                                halo=0,
                            )
                        split = shape_splitter.calculate_split()
                        rank_view_partition_h = tuple(split.flatten()[intra_locale_rank])
                    lndarray_view_slice_n = extent.globale_to_locale_extent_h(extent).to_slice_n()

            partition_pair = \
                (
                    intra_locale_dims,
                    PartitionViewSlices(
                        rank_view_slice_n,
                        rank_view_slice_h,
                        rank_view_relative_slice_n,
                        rank_view_partition_h,
                        lndarray_view_slice_n
                    )
                )
            _intra_partition_cache[key] = partition_pair

        return partition_pair

    def set_memory_owner(self, owner):
        """
        Sets the object which frees the memory of the locale array, when it is not this
        proxy. An example is the :obj:`mpi_array.globale.gndarray` which has this proxy.
        Only a weak reference to :samp:`{owner}` is kept.

        :type owner: :obj:`object`
        :param owner: The object which frees the memory of :attr:`lndarray`.
        """
        self._memory_owner_ref = _weakref.ref(owner)

    @property
    def memory_owner(self):
        """
        The object which frees the memory of the locale array:

        - the object given to :meth:`set_memory_owner`;
        - otherwise, this proxy when it has an RMA window buffer
          (its :samp:`rma_window_buffer`);
        - otherwise, :samp:`None`.

        The views of the array, such as :attr:`view_n`, keep it alive, as do
        the :obj:`lndarray` arrays made from them. Its memory isn't freed while they exist.
        Views are invalid after an explicit :meth:`free` of the owner.
        """
        owner = None
        if self._memory_owner_ref is not None:
            owner = self._memory_owner_ref()
        elif self.rma_window_buffer is not None:
            owner = self
        return owner

    def keep_owner_alive(self, view):
        """
        Returns :samp:`{view}`, a view of :attr:`lndarray`, which keeps
        the :attr:`memory_owner` alive.

        :type view: :obj:`lndarray`
        :param view: A view (or copy) of :attr:`lndarray`, other objects (e.g. the scalars
           returned by indexing) are returned unchanged.
        :rtype: :samp:`type({view})`
        :return: The :samp:`{view}`.
        """
        if isinstance(view, lndarray):
            owner = self.memory_owner
            if owner is not None:
                view._memory_owner = owner
        return view

    def __getitem__(self, *args, **kwargs):
        """
        Return slice/item from :attr:`lndarray` array.
        """
        return self.keep_owner_alive(self._lndarray.__getitem__(*args, **kwargs))

    def _view(self, slice_tuple):
        """
        Returns the view :samp:`{self}.lndarray[{slice_tuple}]`, which keeps
        the :attr:`memory_owner` alive. It indexes with an :obj:`Ellipsis` appended, which
        gives the same view. For a 0-d array, it gives a 0-d view instead of a NumPy scalar,
        which would be a copy.
        """
        return self.keep_owner_alive(self._lndarray[tuple(slice_tuple) + (Ellipsis,)])

    def __setitem__(self, *args, **kwargs):
        """
        Set slice/item in :attr:`lndarray` array.
        """
        self._lndarray.__setitem__(*args, **kwargs)

    def __eq__(self, other):
        """
        """
        if isinstance(other, LndarrayProxy):
            return self._lndarray == other._lndarray
        else:
            return self._lndarray == other

    @property
    def lndarray(self):
        """
        An :obj:`lndarray` instance containing array data in (potentially)
        shared memory. Unlike its views (e.g. :attr:`view_h`) it doesn't keep
        the :attr:`memory_owner` alive.
        """
        return self._lndarray

    @property
    def intra_partition(self):
        """
        A :obj:`PartitionViewSlices` containing slices for this rank (of :samp:`peer_comm`).
        """
        return self._intra_partition

    @property
    def intra_partition_dims(self):
        """
        A sequence of integers indicating the number of partitions
        along each axis which determines the per-rank views of the locale extent array.
        """
        return self._intra_partition_dims

    @property
    def requested_intra_partition_dims(self):
        """
        The :samp:`intra_partition_dims` argument this array was created with, or :samp:`None`.
        Its zero elements are calculated for each locale, see :attr:`intra_partition_dims`.

        An array created like this one, such as a copy, gets the same partitioning when
        created with these dims. The calculated dims can differ between locales of different
        sizes.
        """
        return self._requested_intra_partition_dims

    @property
    def locale_extent(self):
        """
        A :obj:`mpi_array.distribution.LocaleExtent` describing the portion of the array
        assigned to this locale.
        """
        return self._locale_extent

    @property
    def halo(self):
        """
        The halo of the tiles of the locale array, an array of shape :samp:`(ndim, 2)`.
        It holds the low and high halo widths of each axis. They are upper bounds, because
        a tile's halo is trimmed at the edges of the globale array.
        """
        return self._halo

    @property
    def md(self):
        """
        Meta-data object of type :obj:`NdarrayMetaData`.
        """
        return self._lndarray.md

    @property
    def dtype(self):
        """
        A :obj:`numpy.dtype` object describing the element type of this array.
        """
        return self._lndarray.dtype

    @property
    def shape(self):
        """
        The shape of the locale array (including halo), i.e. :samp:`self.lndarray.shape`.
        """
        return self._lndarray.shape

    @property
    def rank_view_n(self):
        """
        A tile view of the array for this rank of :samp:`peer_comm`.
        """
        return self._view(self._intra_partition.rank_view_slice_n)

    @property
    def rank_view_h(self):
        """
        A tile view (including halo elements) of the array for this rank of :samp:`peer_comm`.
        """
        return self._view(self._intra_partition.rank_view_slice_h)

    @property
    def rank_view_slice_n(self):
        """
        Sequence of :obj:`slice` objects used to generate :attr:`rank_view_n`.
        """
        return self._intra_partition.rank_view_slice_n

    @property
    def rank_view_slice_h(self):
        """
        Sequence of :obj:`slice` objects used to generate :attr:`rank_view_h`.
        """
        return self._intra_partition.rank_view_slice_h

    @property
    def rank_view_partition_h(self):
        """
        Rank tile view from the partitioning of entire :samp:`self._lndarray`
        (i.e. partition of halo array). Same as :samp:`self.rank_view_n` when
        halo is zero.
        """
        return self._view(self._intra_partition.rank_view_partition_slice_h)

    @property
    def view_n(self):
        """
        View of entire array without halo.
        """
        return self._view(self._intra_partition.lndarray_view_slice_n)

    @property
    def view_h(self):
        """
        The entire :obj:`LndarrayProxy` view including halo (i.e. :samp:{self}).
        """
        return self.keep_owner_alive(self._lndarray.view())

    def fill(self, value):
        """
        Fill the array with a scalar value (excludes ghost elements).

        :type value: scalar
        :param value: All non-ghost elements are assigned this value.
        """
        self._view(self._intra_partition.rank_view_slice_n).fill(value)

    def fill_h(self, value):
        """
        Fill the array with a scalar value (including ghost elements).

        :type value: scalar
        :param value: All elements (including ghost elements) are assigned this value.
        """
        self._view(self._intra_partition.rank_view_partition_slice_h).fill(value)


def check_order(order):
    """
    Checks the memory layout argument of the array creation functions.
    Only C (row-major) order is implemented: the locale arrays are always C-contiguous.

    :type order: :samp:`None` or :obj:`str`
    :param order: Memory layout, :samp:`'C'`, :samp:`'K'`, :samp:`'A'` and :samp:`None`
       all mean C order (case-insensitive).
    :rtype: :obj:`str`
    :return: :samp:`'C'`.
    :raises NotImplementedError: If :samp:`{order}` is :samp:`'F'` (Fortran order).
    :raises ValueError: If :samp:`{order}` is not a valid order.

    Example::

       >>> check_order('K')
       'C'
    """
    if order is None:
        return 'C'
    if isinstance(order, str):
        if order.upper() in ('C', 'K', 'A'):
            return 'C'
        if order.upper() == 'F':
            raise NotImplementedError(
                "Got order=%r, only C (row-major) order arrays are implemented." % (order,)
            )
    raise ValueError("Got order=%r, expected one of 'C', 'F', 'A', 'K' or None." % (order,))


def check_intra_partition_dims(intra_partition_dims, ndim, locale_sizes):
    """
    Checks that :samp:`{intra_partition_dims}` partitions a locale array
    of :samp:`{ndim}` dimensions into one tile for each process of the locale. Checks
    it for each locale size (number of processes) in :samp:`{locale_sizes}`.

    Zero elements are calculated, see :func:`array_split.split.calculate_num_slices_per_axis`.
    All processes have the sizes of all locales, so they all raise, or none does.

    :type intra_partition_dims: sequence of :obj:`int`
    :param intra_partition_dims: The number of tiles along each axis.
    :type ndim: :obj:`int`
    :param ndim: The number of dimensions of the array.
    :type locale_sizes: sequence of :obj:`int`
    :param locale_sizes: The number of processes of each locale.
    :raises ValueError: If a locale doesn't get one tile for each of its processes.

    Example::

       >>> check_intra_partition_dims((0, 1), 2, (4, 3))
       >>> check_intra_partition_dims((2, 1), 2, (4,))
       Traceback (most recent call last):
       ...
       ValueError: Got intra_partition_dims=(2, 1) ...
    """
    for locale_size in sorted(set(int(size) for size in locale_sizes)):
        try:
            dims = \
                _array_split.split.calculate_num_slices_per_axis(
                    intra_partition_dims,
                    locale_size
                )
            is_valid = (len(dims) == ndim) and (_np.prod(dims) == locale_size)
        except ValueError:
            is_valid = False
        if not is_valid:
            raise ValueError(
                (
                    "Got intra_partition_dims=%s which doesn't partition a %s dimensional"
                    +
                    " locale array into one tile for each of the %s processes of a locale."
                )
                %
                (tuple(int(d) for d in intra_partition_dims), ndim, locale_size)
            )


def empty(
    shape=None,
    dtype="float64",
    comms_and_distrib=None,
    order='C',
    return_rma_window_buffer=False,
    intra_partition_dims=None,
    **kwargs
):
    """
    Creates array of uninitialised elements.

    :type shape: :samp:`None` or sequence of :obj:`int`
    :param shape: **Globale** shape to be distributed amongst
       memory nodes.
    :type dtype: :obj:`numpy.dtype`
    :param dtype: Data type of array elements.
    :type comms_and_distrib: :obj:`mpi_array.comms.CommsAndDistribution`
    :param comms_and_distrib: The communicators and distribution of the array
       (e.g. from :func:`mpi_array.comms.create_distribution`), :samp:`{shape}` is then
       ignored. If :samp:`None`, they are created by :func:`mpi_array.comms.create_distribution`
       from :samp:`{shape}` and :samp:`{kwargs}`.
    :type order: :samp:`{'C', 'K', 'A'}` or :samp:`None`
    :param order: Only C order is implemented, see :func:`check_order`.
    :type return_rma_window_buffer: :obj:`bool`
    :param return_rma_window_buffer: If :samp:`True`, returns the locale array and
       its :obj:`mpi_array.comms.RmaWindowBuffer`, which the caller frees (the returned
       :obj:`LndarrayProxy` doesn't have it).
    :type intra_partition_dims: :samp:`None` or sequence of :obj:`int`
    :param intra_partition_dims: The number of tiles (one for each process of the locale)
       along each axis of the locale array, zero elements are calculated.
       See :func:`check_intra_partition_dims`.
    :rtype: :obj:`LndarrayProxy`
    :return: Newly created array with uninitialised elements, or
       the :samp:`(lndarray_proxy, rma_window_buffer)` pair
       when :samp:`{return_rma_window_buffer}` is :samp:`True`.
    :raises NotImplementedError: If :samp:`{order}` is :samp:`'F'`.
    """
    order = check_order(order)
    if comms_and_distrib is None:
        comms_and_distrib = create_distribution(shape=shape, **kwargs)

    intra_locale_rank = comms_and_distrib.locale_comms.intra_locale_comm.rank
    intra_locale_size = comms_and_distrib.locale_comms.intra_locale_comm.size
    locale_extent = \
        comms_and_distrib.distribution.get_extent_for_rank(
            inter_locale_rank=comms_and_distrib.this_locale.inter_locale_rank
        )
    if (intra_partition_dims is not None) and (locale_extent.ndim > 0):
        peer_ranks_per_locale = comms_and_distrib.locale_comms.peer_ranks_per_locale
        check_intra_partition_dims(
            intra_partition_dims,
            locale_extent.ndim,
            tuple(len(peer_ranks_per_locale[i]) for i in range(len(peer_ranks_per_locale)))
        )

    # All the processes of peer_comm create the array, they free the windows which all
    # of them have deferred (see mpi_array.comms.DeferredFrees). The number of bytes of
    # the largest locale array is the same on all processes.
    _deferred_frees.note_allocation(
        comms_and_distrib.locale_comms.peer_comm,
        comms_and_distrib.distribution.max_locale_size_h * _np.dtype(dtype).itemsize
    )
    rma_window_buffer = \
        comms_and_distrib.locale_comms.alloc_locale_buffer(
            shape=locale_extent.shape_h,
            dtype=dtype
        )

    kwargs = dict()
    if not return_rma_window_buffer:
        kwargs = {
            "comms_and_distrib": comms_and_distrib,
            "rma_window_buffer": rma_window_buffer,
        }
    ret = \
        LndarrayProxy(
            shape=rma_window_buffer.shape,
            buffer=rma_window_buffer.buffer,
            dtype=dtype,
            order=order,
            intra_locale_rank=intra_locale_rank,
            intra_locale_size=intra_locale_size,
            intra_partition_dims=intra_partition_dims,
            locale_extent=locale_extent,
            halo=comms_and_distrib.distribution.halo,
            **kwargs
        )

    if return_rma_window_buffer:
        ret = ret, rma_window_buffer
    return ret


def empty_like(ary, dtype=None):
    """
    Return a new array with the same shape and type as a given array. For
    an :obj:`LndarrayProxy`, the new array has the same communicators and distribution
    (collective, see :func:`empty`).

    :type ary: :obj:`LndarrayProxy` or :obj:`numpy.ndarray`
    :param ary: Copy attributes from this array.
    :type dtype: :obj:`numpy.dtype`
    :param dtype: Specifies different dtype for the returned array.
    :rtype: :samp:`type(ary)`
    :return: Array of uninitialized (arbitrary) data with the same shape and type
       as :samp:`{ary}`.
    """
    if dtype is None:
        dtype = ary.dtype
    if (isinstance(ary, LndarrayProxy)):
        ret_ary = \
            empty(
                dtype=dtype,
                comms_and_distrib=ary.comms_and_distrib,
                order=ary.md.order,
                intra_partition_dims=ary.requested_intra_partition_dims
            )
    else:
        ret_ary = _np.empty_like(ary, dtype=dtype)

    return ret_ary


def zeros(shape=None, dtype="float64", comms_and_distrib=None, order='C', **kwargs):
    """
    Creates array of zero-initialised elements.

    :type shape: :samp:`None` or sequence of :obj:`int`
    :param shape: **Globale** shape to be distributed amongst
       memory nodes.
    :type dtype: :obj:`numpy.dtype`
    :param dtype: Data type of array elements.
    :type comms_and_distrib: :obj:`mpi_array.comms.CommsAndDistribution`
    :param comms_and_distrib: The communicators and distribution of the array,
       see :func:`empty`.
    :type order: :samp:`{'C', 'K', 'A'}` or :samp:`None`
    :param order: Only C order is implemented, see :func:`check_order`.
    :rtype: :obj:`LndarrayProxy`
    :return: Newly created array with zero-initialised elements.
    """
    ary = empty(shape, dtype=dtype, comms_and_distrib=comms_and_distrib, order=order, **kwargs)
    ary.fill_h(ary.dtype.type(0))

    return ary


def zeros_like(ary, *args, **kwargs):
    """
    Return a new zero-initialised array with the same shape and type as a given array.

    :type ary: :obj:`LndarrayProxy`
    :param ary: Copy attributes from this array.
    :type dtype: :obj:`numpy.dtype`
    :param dtype: Specifies different dtype for the returned array.
    :rtype: :obj:`LndarrayProxy`
    :return: Array of zero-initialized data with the same shape and type as :samp:`{ary}`.
    """
    ary = empty_like(ary, *args, **kwargs)
    ary.fill_h(ary.dtype.type(0))

    return ary


def ones(shape=None, dtype="float64", comms_and_distrib=None, order='C', **kwargs):
    """
    Creates array of one-initialised elements.

    :type shape: :samp:`None` or sequence of :obj:`int`
    :param shape: **Globale** shape to be distributed amongst
       memory nodes.
    :type dtype: :obj:`numpy.dtype`
    :param dtype: Data type of array elements.
    :type comms_and_distrib: :obj:`mpi_array.comms.CommsAndDistribution`
    :param comms_and_distrib: The communicators and distribution of the array,
       see :func:`empty`.
    :type order: :samp:`{'C', 'K', 'A'}` or :samp:`None`
    :param order: Only C order is implemented, see :func:`check_order`.
    :rtype: :obj:`LndarrayProxy`
    :return: Newly created array with one-initialised elements.
    """
    ary = empty(shape, dtype=dtype, comms_and_distrib=comms_and_distrib, order=order, **kwargs)
    ary.fill_h(ary.dtype.type(1))

    return ary


def ones_like(ary, *args, **kwargs):
    """
    Return a new one-initialised array with the same shape and type as a given array.

    :type ary: :obj:`LndarrayProxy`
    :param ary: Copy attributes from this array.
    :type dtype: :obj:`numpy.dtype`
    :param dtype: Specifies different dtype for the returned array.
    :rtype: :obj:`LndarrayProxy`
    :return: Array of one-initialized data with the same shape and type as :samp:`{ary}`.
    """
    ary = empty_like(ary, *args, **kwargs)
    ary.fill_h(ary.dtype.type(1))

    return ary


def copy(ary):
    """
    Return an array copy of the given object.

    :type ary: :obj:`LndarrayProxy`
    :param ary: Array to copy.
    :rtype: :obj:`LndarrayProxy`
    :return: A copy of :samp:`ary`.
    """
    ary_out = empty_like(ary)
    ary_out.rank_view_n[...] = ary.rank_view_n[...]

    return ary_out


__all__ = [s for s in dir() if not s.startswith('_')]
