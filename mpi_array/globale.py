"""
===================================
The :mod:`mpi_array.globale` Module
===================================

Defines :obj:`gndarray` class and factory functions for
creating multi-dimensional distributed arrays (Partitioned Global Address Space).

Classes
=======

.. autosummary::
   :toctree: generated/

   gndarray - A :obj:`numpy.ndarray` like distributed array.
   PerAxisRmaHaloUpdater - Helper class for performing ghost element updates.
   RmaRedistributeUpdater - Helper class for redistributing elements between distributions.
   RedistributeUpdatesCache - Cache of the updates of copies between arrays.
   RankTranslator - Translates ranks between two process groups.
   CommLogger - Has a logger for all processes and a logger for the root process.

Functions
=========

.. autosummary::
   :toctree: generated/

   copyto - Copy elements of one array to another array.
   free_all - Free the arrays of a sequence.


"""

from __future__ import absolute_import

import collections as _collections
import math as _math
import warnings as _warnings
import weakref as _weakref
import mpi4py.MPI as _mpi
import numpy as _np
from numpy.lib.mixins import NDArrayOperatorsMixin as _NDArrayOperatorsMixin
from numpy.lib.array_utils import normalize_axis_tuple as _normalize_axis_tuple

from .license import license as _license, copyright as _copyright, version as _version
from .update import MpiUpdatesForRedistribute as _MpiUpdatesForRedistribute
from .update import MpiUpdatesForGet as _MpiUpdatesForGet
from .update import MpiHalosUpdate as _MpiHalosUpdate
from .update import RmaUpdateExecutor as _RmaUpdateExecutor
from .locale import win_lndarray as _win_lndarray
from .comms import agree_on_error as _agree_on_error
from .distribution import LocaleExtent as _LocaleExtent
from .indexing import HaloIndexingExtent as _HaloIndexingExtent
from .indexing import normalize_basic_index as _normalize_basic_index
from .indexing import intersect_selection as _intersect_selection

__author__ = "Shane J. Latham"
__license__ = _license()
__copyright__ = _copyright()
__version__ = _version()

_builtin_slice = slice

#: The NumPy functions whose own implementations work on a :obj:`gndarray`, see
#: :meth:`gndarray.__array_function__`. The reductions call the methods of the array, and
#: :func:`numpy.ptp` its ufunc reductions. The others read its attributes.
_ARRAY_FUNCTIONS = \
    frozenset(
        (
            _np.sum, _np.prod, _np.min, _np.max, _np.amin, _np.amax, _np.mean, _np.var,
            _np.std, _np.any, _np.all, _np.ptp, _np.shape, _np.ndim, _np.size
        )
    )


class CommLogger:

    """
    Has a logger for messages from all processes (:attr:`~CommLogger.rank_logger`) and
    a logger for messages from the root process (:attr:`~CommLogger.root_logger`).
    """

    def __init__(self, rank_logger=None, root_logger=None):
        self._rank_logger = rank_logger
        self._root_logger = root_logger

    @property
    def rank_logger(self):
        """
        A :obj:`logging.Logger` for messages from all processes.
        """
        return self._rank_logger

    @rank_logger.setter
    def rank_logger(self, logger):
        self._rank_logger = logger

    @property
    def root_logger(self):
        """
        A :obj:`logging.Logger` for messages from the root process.
        """
        return self._root_logger

    @root_logger.setter
    def root_logger(self, logger):
        self._root_logger = logger


class PerAxisRmaHaloUpdater(CommLogger):

    """
    Helper class for performing halo data transfer using RMA
    via MPI windows (:obj:`mpi4py.MPI.Win` objects).
    """

    #: Halo "low index" indices.
    LO = _HaloIndexingExtent.LO

    #: Halo "high index" indices.
    HI = _HaloIndexingExtent.HI

    def __init__(
        self,
        distribution,
        dtype,
        order,
        inter_locale_win,
        dst_buffer,
        inter_locale_rank
    ):
        """
        Initialise.

        :type distribution: :obj:`mpi_array.distribution.Distribution`
        :param distribution: The distribution of the array.
        :type dtype: :obj:`numpy.dtype`
        :param dtype: Data type of elements in array.
        :type order: :obj:`str`
        :param order: The array order, :samp:`'C'` for C memory layout.
        :type inter_locale_win: :obj:`mpi4py.MPI.Win`
        :param inter_locale_win: The window used to exchange halo element data.
        :type dst_buffer: :obj:`memoryview`
        :param dst_buffer: The buffer into which the halo elements are written.
        :type inter_locale_rank: :obj:`int`
        :param inter_locale_rank: The rank (of the :samp:`inter_locale_comm` communicator)
           of the locale whose halo elements are updated.
        """
        CommLogger.__init__(self)
        self._distribution = distribution
        self._dtype = dtype
        self._order = order
        self._inter_locale_win = inter_locale_win
        self._dst_buffer = dst_buffer
        self._inter_locale_rank = inter_locale_rank
        self._halo_updates = None
        self._have_axis_updates = None

    @property
    def distribution(self):
        """
        The :obj:`mpi_array.distribution.Distribution` of the array.
        """
        return self._distribution

    @property
    def locale_extents(self):
        """
        Sequence of :obj:`mpi_array.distribution.LocaleExtent` objects which
        define the partitioning of the array.
        """
        return self._distribution.locale_extents

    @property
    def inter_locale_rank(self):
        """
        The rank (of the :samp:`inter_locale_comm` communicator) of the locale whose
        halo elements are updated.
        """
        return self._inter_locale_rank

    @property
    def dtype(self):
        """
        The :obj:`numpy.dtype` of the data to be exchanged in the halo update.
        """
        return self._dtype

    @property
    def order(self):
        """
        Array order :obj:`str`, :samp:`'C'` for C memory layout.
        """
        return self._order

    def calc_have_axis_updates(self):
        """
        Returns the axes which have halo updates. An axis has them when it has a halo,
        and a block partition splits it between several locales.

        Each process calculates the updates of its own locale only. The axes depend on the
        distribution only, so all processes agree on the axes for which they call the
        collective fences.

        Other distributions, such as cloned, have no halo updates: the halos of their
        locale extents are empty.

        :rtype: :obj:`numpy.ndarray`
        :return: The :obj:`bool` array, :samp:`have_axis_updates[a]` is true when axis
           :samp:`a` has halo updates.
        """
        ndim = self._distribution.globale_extent.ndim
        have_axis_updates = _np.zeros((ndim,), dtype="bool")
        extent = self._distribution.get_extent_for_rank(self._inter_locale_rank)
        if hasattr(extent, "cart_shape"):
            have_axis_updates = \
                (_np.asarray(extent.cart_shape) > 1) \
                & \
                _np.any(_np.asarray(self._distribution.halo) > 0, axis=1)
        return have_axis_updates

    def calc_halo_updates(self):
        """
        Calculates the per-axis halo-region updates of the locale of :attr:`inter_locale_rank`
        (only, the updates of the other locales are not calculated).

        :rtype: :obj:`tuple` pair
        :return: A :samp:`(halos_update, bool_sequence)` pair. The :samp:`halos_update`
           is a :obj:`mpi_array.update.MpiHalosUpdate`, which describes the regions to fetch
           from remote processes. It is :samp:`None` when no axis has halo updates.
           The :samp:`bool_sequence[a]` is true when axis :samp:`a` has halo updates
           (see :meth:`calc_have_axis_updates`). For the other axes,
           :samp:`halos_update.updates_per_axis[a]` is :samp:`None`.
        """
        have_axis_updates = self.calc_have_axis_updates()
        halos_update = None
        if _np.any(have_axis_updates):
            distribution = self._distribution
            inter_locale_rank = self._inter_locale_rank
            cart_coord_to_extent = getattr(distribution, "get_extent_for_cart_coord", None)
            if cart_coord_to_extent is not None:
                rank_to_extents_map = \
                    {inter_locale_rank: distribution.get_extent_for_rank(inter_locale_rank)}
            else:
                rank_to_extents_map = distribution.locale_extents
            halos_update = \
                _MpiHalosUpdate(
                    inter_locale_rank,
                    rank_to_extents_map,
                    cart_coord_to_extent=cart_coord_to_extent
                )
            for a in range(len(have_axis_updates)):
                if not have_axis_updates[a]:
                    halos_update.updates_per_axis[a] = None

        return halos_update, have_axis_updates

    @property
    def dst_buffer(self):
        """
        A :obj:`memoryview` which provides the buffer
        into which the halo data is written.
        """
        return self._dst_buffer

    @property
    def halo_updates(self):
        """
        The :obj:`mpi_array.update.MpiHalosUpdate` (or :samp:`None`) calculated
        by :meth:`calc_halo_updates`.
        """
        if self._have_axis_updates is None:
            self._halo_updates, self._have_axis_updates = self.calc_halo_updates()

        return self._halo_updates

    def update_halos(self):
        """
        Performs the data exchange required to update the halo (ghost)
        elements of the array buffer :attr:`dst_buffer`:samp:`.buffer`.
        Collective over the :samp:`inter_locale_comm` processes.
        """
        self.do_update_halos(self.halo_updates)

    def do_update_halos(self, halo_updates):
        """
        Performs the data exchange required to update the halo (ghost)
        elements of the array buffer :attr:`dst_buffer`:samp:`.buffer`.
        Collective over the :samp:`inter_locale_comm` processes.

        :type halo_updates: :obj:`mpi_array.update.MpiHalosUpdate`
        :param halo_updates: The halo region updates of this locale (:samp:`None`
           on all processes when no axis has halo updates). See :meth:`calc_halo_updates`.
        """
        if halo_updates is not None:
            rank_inter_locale_updates = halo_updates
            # Get the updates separated into per-axis (hyper-slab) updates
            rank_updates_per_axis = rank_inter_locale_updates.updates_per_axis

            if rank_updates_per_axis is not None:
                for a in range(len(rank_updates_per_axis)):
                    lo_hi_updates_pair = rank_updates_per_axis[a]

                    # When the axis doesn't have a halo, lo_hi_updates_pair is None on all
                    # inter_locale_comm ranks. They all skip the Fence then.
                    if lo_hi_updates_pair is not None:
                        axis_inter_locale_rank_updates = \
                            lo_hi_updates_pair[rank_inter_locale_updates.LO] + \
                            lo_hi_updates_pair[rank_inter_locale_updates.HI]
                        self.rank_logger.debug(
                            "BEG: Fence(_mpi.MODE_NOPUT | _mpi.MODE_NOPRECEDE)..."
                        )
                        self._inter_locale_win.Fence(
                            _mpi.MODE_NOPUT | _mpi.MODE_NOPRECEDE)
                        self.rank_logger.debug(
                            "END: Fence(_mpi.MODE_NOPUT | _mpi.MODE_NOPRECEDE)..."
                        )
                        for single_update in axis_inter_locale_rank_updates:
                            single_update.initialise_data_types(self.dtype, self.order)
                            self.rank_logger.debug(
                                "BEG: Getting update:\n%s\n%s",
                                single_update._header_str,
                                single_update
                            )
                            self._inter_locale_win.Get(
                                [self._dst_buffer, 1, single_update.dst_data_type],
                                single_update.src_extent.cart_rank,
                                [0, 1, single_update.src_data_type]
                            )
                            self.rank_logger.debug(
                                "END: Getting update:\n%s\n%s",
                                single_update._header_str,
                                single_update
                            )
                        self.rank_logger.debug(
                            "BEG: Fence(_mpi.MODE_NOSUCCEED)."
                        )
                        self._inter_locale_win.Fence(_mpi.MODE_NOSUCCEED)
                        self.rank_logger.debug(
                            "END: Fence(_mpi.MODE_NOSUCCEED)."
                        )


class RankTranslator(object):

    """
    Translate ranks between two `mpi4py.MPI.Group` objects.
    """

    def __init__(self, dst_group, src_group):
        """
        """
        object.__init__(self)
        self._dst_group = dst_group
        self._src_group = src_group

    def dst_to_src(self, ranks):
        """
        Returns :samp:`mpi4py.MPI.Group.Translate_ranks(self.dst_group, ranks, self.src_group)`.
        """
        r = _np.array(ranks, copy=True)
        r.ravel()[...] = _mpi.Group.Translate_ranks(self.dst_group, r.ravel(), self.src_group)
        return r

    def src_to_dst(self, ranks):
        """
        Returns :samp:`mpi4py.MPI.Group.Translate_ranks(self.src_group, ranks, self.dst_group)`.
        """
        r = _np.array(ranks, copy=True)
        r.ravel()[...] = _mpi.Group.Translate_ranks(self.src_group, r.ravel(), self.dst_group)
        return r

    @property
    def dst_group(self):
        """
        A :obj:`mpi4py.MPI.Group`.
        """
        return self._dst_group

    @property
    def src_group(self):
        """
        A :obj:`mpi4py.MPI.Group`.
        """
        return self._src_group


class RedistributeUpdatesCache(object):

    """
    A least recently used cache of the updates calculated for copies between arrays
    (:obj:`RmaRedistributeUpdater`). Repeated copies between arrays of the same
    distributions (the same objects), element types and orders reuse the updates.

    The cache holds weak references to the distributions, so it doesn't keep them alive.
    The entries of a distribution are removed when it is deleted, and an entry is never
    used for another distribution object.
    """

    def __init__(self, max_size=32):
        """
        Initialise.

        :type max_size: :obj:`int`
        :param max_size: The maximum number of entries, the least recently used entry
           is removed when there are more.
        """
        self._max_size = max_size
        self._entries = _collections.OrderedDict()

    def __len__(self):
        """
        The number of entries.
        """
        return len(self._entries)

    def clear(self):
        """
        Removes all entries.
        """
        self._entries.clear()

    def remove_entry(self, cache_key, ref):
        """
        Removes the entry of :samp:`{cache_key}` if it has the weak reference :samp:`{ref}`
        (called when the referenced distribution is deleted).
        """
        entry = self._entries.get(cache_key, None)
        if (entry is not None) and ((entry[0] is ref) or (entry[1] is ref)):
            del self._entries[cache_key]

    def get(self, dst_distrib, src_distrib, key, calc_updates):
        """
        Returns the updates for copies from arrays of the :samp:`{src_distrib}`
        distribution to arrays of the :samp:`{dst_distrib}` distribution. They are
        calculated (:samp:`{calc_updates}()`) and cached when they are not in the cache.

        :type dst_distrib: :obj:`mpi_array.distribution.Distribution`
        :param dst_distrib: The distribution of the array which receives the elements.
        :type src_distrib: :obj:`mpi_array.distribution.Distribution`
        :param src_distrib: The distribution of the array from which the elements are copied.
        :type key: :obj:`tuple`
        :param key: The other (hashable) parameters of the updates, e.g. the element types.
        :type calc_updates: callable
        :param calc_updates: Calculates the updates.
        :rtype: :obj:`object`
        :return: The updates.
        """
        cache_key = (id(dst_distrib), id(src_distrib)) + tuple(key)
        entry = self._entries.get(cache_key, None)
        if (entry is not None) and (entry[0]() is dst_distrib) and (entry[1]() is src_distrib):
            updates = entry[2]
        else:
            updates = calc_updates()

            def remove_entry(ref, cache=self, cache_key=cache_key):
                cache.remove_entry(cache_key, ref)

            entry = \
                (
                    _weakref.ref(dst_distrib, remove_entry),
                    _weakref.ref(src_distrib, remove_entry),
                    updates
                )
            self._entries[cache_key] = entry
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)
        self._entries.move_to_end(cache_key)
        return updates


#: The updates of copies between arrays.
_redistribute_updates_cache = RedistributeUpdatesCache()


class RmaRedistributeUpdater(object):

    """
    Copies the elements of the :samp:`{src}` array to the :samp:`{dst}` array, which can
    have another distribution. In :meth:`do_update`, the elements of source locales which
    share processes with the destination locale are copied directly. The others are
    fetched from the remote source locales with one-sided RMA.

    The updates are calculated for the destination locale of this process only, and the
    processes of the locale share them (:attr:`updates`).
    """

    def __init__(self, dst, src, casting="same_kind"):
        """
        Initialise.

        :type dst: :obj:`gndarray`
        :param dst: Array which receives the elements.
        :type src: :obj:`gndarray`
        :param src: Array from which the elements are copied.
        :type casting: :obj:`str`
        :param casting: See :samp:`{casting}` parameter in :func:`numpy.copyto`.
        """
        self._dst = dst
        self._src = src
        self._casting = casting
        self._updates = None

    def calc_updates(self):
        """
        Calculates the updates of this process, its share of the updates of its destination
        locale (see :meth:`mpi_array.update.MpiUpdatesForRedistribute.create_process_updates`).

        :rtype: :obj:`mpi_array.update.ProcessUpdates`
        :return: The updates.
        :raises ValueError: If elements of the destination locale are not in the source
           distribution (on the processes of that locale only), or if processes of the
           destination array are not processes of the source array.
        """
        dst_group = self._dst.locale_comms.peer_comm.group
        src_group = self._src.locale_comms.peer_comm.group
        try:
            if _np.any(
                _np.array(
                    _mpi.Group.Translate_ranks(dst_group, range(dst_group.size), src_group)
                )
                ==
                _mpi.UNDEFINED
            ):
                raise ValueError(
                    "Got a destination array with processes which are not processes of the"
                    +
                    " source array."
                )
            locale_updates = \
                _MpiUpdatesForRedistribute(
                    self._dst.distribution,
                    self._src.distribution,
                    dst_dtype=self._dst.dtype,
                    src_dtype=self._src.dtype,
                    dst_order=self._dst.order,
                    src_order=self._src.order,
                    casting=self._casting,
                    peer_rank_translator=RankTranslator(dst_group, src_group),
                    dst_inter_locale_rank=self._dst.this_locale.inter_locale_rank
                )
        finally:
            dst_group.Free()
            src_group.Free()
        intra_locale_comm = self._dst.locale_comms.intra_locale_comm
        return \
            locale_updates.create_process_updates(
                intra_locale_rank=intra_locale_comm.rank,
                intra_locale_size=intra_locale_comm.size,
                src_inter_locale_rank=self._src.this_locale.inter_locale_rank,
                src_peer_rank=self._src.locale_comms.peer_comm.rank
            )

    @property
    def updates(self):
        """
        The :obj:`mpi_array.update.ProcessUpdates` updates of this process, calculated
        (:meth:`calc_updates`) when first used, unless they are in the cache
        (:obj:`RedistributeUpdatesCache`).
        """
        if self._updates is None:
            self._updates = \
                _redistribute_updates_cache.get(
                    self._dst.distribution,
                    self._src.distribution,
                    (
                        self._dst.dtype,
                        self._src.dtype,
                        self._dst.order,
                        self._src.order,
                        self._casting,
                        int(self._dst.this_locale.inter_locale_rank)
                    ),
                    self.calc_updates
                )
        return self._updates

    def do_locale_cpy2_update(self):
        """
        Performs the direct copy updates of this process.
        """
        src_lndarray = self._src.lndarray_proxy.lndarray
        dst_lndarray = self._dst.lndarray_proxy.lndarray
        for update in self.updates.cpy2_updates:
            self._dst.rank_logger.debug("Copying update:\n%s\n%s", update._header_str, update)
            update.copyto(dst_lndarray, src_lndarray, casting=self._casting)

    def do_locale_rma_update(self):
        """
        Fetches the elements of the updates of this process from remote locales, with RMA.
        All the processes of a locale fetch a share of its elements, into the locale array
        in shared memory. Collective over the :samp:`peer_comm` of the source array when
        its window is created.
        """
        # Created on all processes (collective).
        peer_win = self._src.rma_window_buffer.peer_win
        update_executor = \
            _RmaUpdateExecutor(
                inter_win=peer_win,
                dst_lndarray=self._dst.lndarray_proxy.lndarray,
                src_inter_win_rank_attr="peer_rank",
                rank_logger=self._dst.rank_logger,
                win_rank=self._src.locale_comms.peer_comm.rank
            )
        update_executor.do_locale_rma_update(self.updates.rget_updates)

    def do_update(self):
        """
        Copies the elements, collective over the :samp:`peer_comm` of the source array.
        A first barrier makes sure that the source elements have been written before they
        are read. A second makes sure that all processes have finished reading the source
        and writing the destination before any of them returns.

        The direct copies and the fetches write different regions of the destination, so
        they need no barrier between them.

        :raises ValueError: (on all processes) If elements of the destination are not
           in the source distribution, or if processes of the destination array are not
           processes of the source array. Each process calculates the updates of its locale
           only, the processes agree on the error in the first barrier.
        """
        error = None
        try:
            self.updates
        except Exception as e:
            error = e
        error = self.barrier(error)
        if error is not None:
            try:
                raise error
            finally:
                # The frame shouldn't reference its own exception (a reference cycle).
                error = None

        self._dst.locale_comms.rank_logger.debug(
            "%s: BEG: do_locale_cpy2_update()...", self.__class__.__name__
        )
        self.do_locale_cpy2_update()
        self._dst.locale_comms.rank_logger.debug(
            "%s: END: do_locale_cpy2_update().", self.__class__.__name__
        )

        self._dst.locale_comms.rank_logger.debug(
            "%s: BEG: do_locale_rma_update()...", self.__class__.__name__
        )
        self.do_locale_rma_update()
        self._dst.locale_comms.rank_logger.debug(
            "%s: END: do_locale_rma_update().", self.__class__.__name__
        )

        self.barrier()

    def barrier(self, error=None):
        """
        Barrier, collective over the :samp:`peer_comm` of the source array, in which
        the processes agree on an error (see :func:`mpi_array.comms.agree_on_error`).

        :type error: :samp:`None` or :obj:`Exception`
        :param error: The error of this process.
        :rtype: :samp:`None` or :obj:`Exception`
        :return: The exception to raise on this process, :samp:`None` if no process
           had an error.
        """
        self._dst.locale_comms.rank_logger.debug(
            "%s: BEG: barrier of self._src.locale_comms.peer_comm...", self.__class__.__name__
        )
        error = _agree_on_error(self._src.locale_comms.peer_comm, error)
        self._dst.locale_comms.rank_logger.debug(
            "%s: END: barrier of self._src.locale_comms.peer_comm.", self.__class__.__name__
        )
        return error


def _check_extent_within(extent, globale_extent):
    """
    Raises :obj:`ValueError` if the elements of :samp:`{extent}` (including
    the halo) are not all within :samp:`{globale_extent}`. Called on all processes
    before a (collective) fetch, so that they all raise.
    """
    if (
        _np.any(extent.start_h < globale_extent.start_n)
        or
        _np.any(extent.stop_h > globale_extent.stop_n)
    ):
        raise ValueError(
            "Got region start=%s, stop=%s which is not within the array, start=%s, stop=%s."
            %
            (
                extent.start_h.tolist(),
                extent.stop_h.tolist(),
                globale_extent.start_n.tolist(),
                globale_extent.stop_n.tolist()
            )
        )


class gndarray(_NDArrayOperatorsMixin):

    """
    A Partitioned Global Address Space array with :obj:`numpy.ndarray` API.
    """

    def __new__(
        cls,
        comms_and_distrib,
        rma_window_buffer,
        lndarray_proxy
    ):
        """
        Construct from an allocated locale array. Use the creation functions
        (e.g. :func:`mpi_array.globale_creation.empty`) to create arrays.

        :type comms_and_distrib: :obj:`mpi_array.comms.CommsAndDistribution`
        :param comms_and_distrib: The communicators and distribution of the array.
        :type rma_window_buffer: :obj:`mpi_array.comms.RmaWindowBuffer`
        :param rma_window_buffer: The memory and RMA windows of the locale array,
           freed by :meth:`free`.
        :type lndarray_proxy: :obj:`mpi_array.locale.LndarrayProxy`
        :param lndarray_proxy: The locale array, its memory is
           that of :samp:`{rma_window_buffer}`.
        """
        self = _NDArrayOperatorsMixin.__new__(cls)
        self._comms_and_distrib = comms_and_distrib
        self._rma_window_buffer = rma_window_buffer
        self._lndarray_proxy = lndarray_proxy
        self._halo_updater = None
        # The distribution never changes: its shape and counted tiles are calculated once.
        self._shape = None
        self._is_counted = None
        if lndarray_proxy is not None:
            # The views of the locale array keep this array, which frees the memory, alive.
            lndarray_proxy.set_memory_owner(self)

        return self

    def free(self):
        """
        Collective (all :samp:`peer_comm` processes) free of MPI windows (and locale array memory).
        """
        self._halo_updater = None
        if self._comms_and_distrib is not None:
            self._comms_and_distrib = None
        if self._lndarray_proxy is not None:
            self._lndarray_proxy.free()
            self._lndarray_proxy = None
        if self._rma_window_buffer is not None:
            self._rma_window_buffer.free()
            self._rma_window_buffer = None

    def __del__(self):
        """
        Defers the collective free of the MPI windows to a point which all processes reach
        (:meth:`mpi_array.comms.RmaWindowBuffer.defer_free`). Garbage collection can happen
        at different points on different processes. Free explicitly (:meth:`free` or
        a :samp:`with` statement) to release the memory at once.
        """
        rma_window_buffer = getattr(self, "_rma_window_buffer", None)
        if rma_window_buffer is not None:
            rma_window_buffer.defer_free()

    def __enter__(self):
        """
        For use with :samp:`with` contexts.
        """
        return self

    def __exit__(self, type, value, traceback):
        """
        For use with :samp:`with` contexts. Calls :meth:`free` (collective), except
        when an exception is propagating.

        The other processes may never reach the collective free, so it is skipped, and the
        exception propagates without waiting. The array is then freed by an
        explicit :meth:`free`, or after it is garbage collected (see :meth:`__del__`).
        """
        if type is None:
            self.free()
        return False

    def __getitem__(self, index):
        """
        Returns the element at :samp:`{index}`, which has an integer for each axis, as
        in :samp:`{x} = {a}[10, 10, 10]`. All the processes call it with the same index, and
        all of them return the element, a NumPy scalar. A 0-d array has the
        index :samp:`()`.

        Collective over the :samp:`peer_comm`: the process whose tile holds the element
        sends it to the others. Reading many elements one by one is slow, so read a tile
        with :attr:`rank_view_n`.

        :type index: :obj:`int` or :obj:`tuple` of :obj:`int`
        :param index: The globale indices of the element. Negative indices count from the
           end of their axis, as in NumPy.
        :raises IndexError: For an index which NumPy rejects, such as an integer out of
           the bounds of its axis.
        :raises NotImplementedError: For slices, :obj:`Ellipsis`, :samp:`None` and advanced
           indices, which select more than one element. Read the tile of this process
           with :attr:`rank_view_n`, or a region with :meth:`locale_get`.
        """
        selection = _normalize_basic_index(index, self.shape)
        items = index if isinstance(index, tuple) else (index,)
        if any(isinstance(item, range) for item in selection) or any(i is Ellipsis for i in items):
            raise NotImplementedError(
                "Reading with an index which selects more than one element (index=%r) is not"
                " implemented: give an integer for each axis. Read the tile of this process"
                " with gndarray.rank_view_n, or a region with gndarray.locale_get." % (index,)
            )
        # One tile holds the counted copy of the element, its halo copies may be stale.
        is_found = False
        value = None
        if self._rank_view_is_counted:
            indices = _intersect_selection(selection, self.rank_globale_slice_n)
            if indices is not None:
                is_found = True
                value = self.rank_view_n[indices[0]]
        peer_comm = self.locale_comms.peer_comm
        root = peer_comm.allreduce(peer_comm.rank if is_found else peer_comm.size, op=_mpi.MIN)
        if root >= peer_comm.size:
            raise RuntimeError("No process holds the element at index %r." % (index,))
        return peer_comm.bcast(value, root)

    def __setitem__(self, index, value):
        """
        Assigns :samp:`{value}` to the elements which :samp:`{index}` selects, as
        for a :obj:`numpy.ndarray`. For example, :samp:`{a}[10, 10, 10] = 1`
        and :samp:`{a}[2:10] = 5`. All the processes call it with the same index and value.

        Each process writes its part of the locale array, without communication. The halo
        copies of the elements get the new values too. Before it returns, the processes of
        each locale wait for each other. Then they may read the elements of their locale.

        :type index: :obj:`int`, :obj:`slice`, :obj:`Ellipsis` or :obj:`tuple` of them
        :param index: A NumPy basic index (see
           :func:`mpi_array.indexing.normalize_basic_index`), with globale indices.
        :type value: scalar or array_like
        :param value: The new elements. They broadcast to the shape of the selection
           and convert to the dtype of the array, as in NumPy.
        :raises IndexError: For an index which NumPy rejects, such as an integer out of
           the bounds of its axis.
        :raises ValueError: If the value doesn't broadcast to the shape of the selection.
        :raises NotImplementedError: For :samp:`None` (:obj:`numpy.newaxis`) and the
           booleans and sequences of advanced indexing in the index. Also for
           a :obj:`gndarray` value: :func:`copyto` copies a whole array.
        """
        if isinstance(value, gndarray):
            raise NotImplementedError(
                "Assigning a gndarray to an index of a gndarray is not implemented, "
                "use mpi_array.copyto to copy a whole array."
            )
        selection = _normalize_basic_index(index, self.shape)
        selection_shape = tuple(len(item) for item in selection if isinstance(item, range))
        is_sequence = isinstance(value, (list, tuple))
        if isinstance(value, _np.ndarray) and (value.dtype.kind in "biufc"):
            # Each process converts the elements of its part only, when it assigns them.
            # So it reads only its part of a large value, such as a memory-mapped file.
            value = _np.asarray(value)
        else:
            # Converted on all processes, which then all raise the same errors.
            value = _np.asarray(value, dtype=self.dtype)
        # As in NumPy, an array value can have extra leading axes of length 1, a list can't.
        if is_sequence and (value.ndim > len(selection_shape)):
            raise ValueError(
                "setting an array element with a sequence. The requested array would exceed"
                " the maximum number of dimension of %d." % (len(selection_shape),)
            )
        while (value.ndim > len(selection_shape)) and (value.shape[0] == 1):
            value = value[0]
        try:
            value = _np.broadcast_to(value, selection_shape)
        except ValueError:
            raise ValueError(
                "could not broadcast input array from shape %s into shape %s"
                %
                (value.shape, selection_shape)
            ) from None

        proxy = self._lndarray_proxy
        if self.ndim == 0:
            # All the processes of the locale share the element: one writes it.
            if self.locale_comms.have_valid_inter_locale_comm:
                proxy.lndarray[...] = value
        else:
            # The parts of the processes split the locale array, halo included.
            part_slices = \
                self._rank_globale_slice(proxy.intra_partition.rank_view_partition_slice_h)
            indices = _intersect_selection(selection, part_slices)
            if indices is not None:
                part_index, selection_index = indices
                proxy.rank_view_partition_h[part_index] = value[selection_index]
        self.intra_locale_barrier()

    def __bool__(self):
        """
        Raises :obj:`ValueError`, as the truth value of an array is ambiguous.
        So :samp:`if {a} == {b}:` raises it, as for a :obj:`numpy.ndarray` of more than one
        element. Use :samp:`({a} == {b}).all()` or :samp:`({a} == {b}).any()` instead.

        It raises for a single element too, where NumPy returns its truth value. All the
        processes would need to read the element, and :samp:`bool({a})` may run on only some
        of them. The methods :meth:`all` and :meth:`any` return the same NumPy scalar on all
        the processes.

        :raises ValueError: Always.
        """
        raise ValueError(
            "The truth value of a gndarray is ambiguous. Use gndarray.any() or gndarray.all(),"
            " which all the processes call, or gndarray.size > 0 to check that it isn't empty."
        )

    def __array__(self, dtype=None, copy=None):
        """
        Raises :obj:`TypeError`, as a :obj:`gndarray` doesn't convert to
        a :obj:`numpy.ndarray`. So :samp:`numpy.asarray({a})` and :samp:`numpy.array({a})`
        raise it. Otherwise, NumPy would see the array as a single object, and return a 0-d
        array which holds it.

        A :obj:`numpy.ndarray` is in the memory of one process, and a :obj:`gndarray` spans
        the memory of all its processes. Read the tile of this process with :attr:`rank_view_n`,
        or a region of the array with :meth:`locale_get`.

        :type dtype: :obj:`numpy.dtype`
        :param dtype: Ignored.
        :type copy: :obj:`bool`
        :param copy: Ignored.
        :raises TypeError: Always.
        """
        raise TypeError(
            "A gndarray doesn't convert to a numpy.ndarray, as it spans the memory of all its"
            " processes. Read the tile of this process with gndarray.rank_view_n, or a region"
            " with gndarray.locale_get."
        )

    def __array_ufunc__(self, *args, **kwargs):
        """
        Executes a :obj:`numpy.ufunc` which has :obj:`gndarray` arguments (inputs or outputs),
        see :func:`mpi_array.globale_ufunc.gndarray_array_ufunc`.
        """
        from . import globale_ufunc as _globale_ufunc
        return _globale_ufunc.gndarray_array_ufunc(self, *args, **kwargs)

    def __array_function__(self, func, types, args, kwargs):
        """
        Executes a NumPy function which has :obj:`gndarray` arguments, such
        as :samp:`numpy.sum({a})`, in the protocol of
        `NEP 18 <https://numpy.org/neps/nep-0018-array-function-protocol.html>`_.

        The reductions work: :func:`numpy.sum`, :func:`numpy.prod`, :func:`numpy.min`,
        :func:`numpy.max` and :func:`numpy.mean`. So do :func:`numpy.var`, :func:`numpy.std`,
        :func:`numpy.any`, :func:`numpy.all` and :func:`numpy.ptp`. Their NumPy
        implementations call the methods of the array, or ufunc reductions.

        :func:`numpy.shape`, :func:`numpy.ndim` and :func:`numpy.size` work too, as they read
        the attributes of the array. For the other functions, it returns :obj:`NotImplemented`,
        so NumPy raises :obj:`TypeError`. Their NumPy implementations would see the array as a
        single object, as :func:`numpy.cumsum` and :func:`numpy.argmax` do.

        :func:`numpy.asarray` and :func:`numpy.array` don't call this method, but
        :meth:`__array__`, which raises :obj:`TypeError` too.
        """
        if (
            (func not in _ARRAY_FUNCTIONS)
            or
            not all(issubclass(t, (gndarray, _np.ndarray)) for t in types)
        ):
            return NotImplemented
        return func._implementation(*args, **kwargs)

    @property
    def this_locale(self):
        """
        The :obj:`mpi_array.comms.ThisLocaleInfo` of this process: the inter-locale rank
        of its locale and its peer rank.
        """
        return self._comms_and_distrib.this_locale

    @property
    def locale_comms(self):
        """
        The :obj:`mpi_array.comms.LocaleComms` of the array: the peer, intra-locale and
        inter-locale communicators.
        """
        return self._comms_and_distrib.locale_comms

    @property
    def distribution(self):
        """
        The :obj:`mpi_array.distribution.Distribution` of the array: the extent of each
        locale array.
        """
        return self._comms_and_distrib.distribution

    @property
    def comms_and_distrib(self):
        """
        The :obj:`mpi_array.comms.CommsAndDistribution` of the array, e.g. to create
        an array with the same distribution (the :samp:`comms_and_distrib` argument
        of :func:`mpi_array.globale_creation.empty`).
        """
        return self._comms_and_distrib

    @property
    def rma_window_buffer(self):
        """
        The :obj:`mpi_array.comms.RmaWindowBuffer`, the memory and the RMA windows of
        the locale array.
        """
        return self._rma_window_buffer

    @property
    def lndarray_proxy(self):
        """
        The :obj:`mpi_array.locale.LndarrayProxy` of the locale array of this process.
        It has views of the locale array and of the tile of this process.
        """
        return self._lndarray_proxy

    @property
    def ndim(self):
        """
        The number of dimensions of the array, :samp:`len({self}.shape)`.
        """
        return len(self.shape)

    @property
    def size(self):
        """
        The number of elements of the array, :samp:`math.prod({self}.shape)`.
        """
        return _math.prod(self.shape)

    @property
    def num_locales(self):
        """
        The number of locales over which the array is distributed.
        """
        return self._comms_and_distrib.locale_comms.num_locales

    @property
    def shape(self):
        """
        The globale shape of the array, a :obj:`tuple` of :obj:`int`.
        """
        shape = self._shape
        if shape is None:
            shape = \
                tuple(int(n) for n in self._comms_and_distrib.distribution.globale_extent.shape_n)
            self._shape = shape
        return shape

    @property
    def dtype(self):
        """
        The :obj:`numpy.dtype` of the elements of the array.
        """
        return self._lndarray_proxy.dtype

    @property
    def order(self):
        """
        The memory layout of the locale arrays, :samp:`'C'` (only C order is implemented).
        """
        return self._lndarray_proxy.md.order

    @property
    def view_n(self):
        """
        View of the locale array without the halo. Views, and the arrays of their type made
        from them, keep this array alive: its memory isn't freed while they exist. Views
        are invalid after an explicit :meth:`free`.

        Processes can release their views at different points. For example,
        :samp:`numpy.ascontiguousarray({view})` makes a view or a copy, depending on the
        layout of the tile of the process. The memory is freed when all processes have
        released the array (see :obj:`mpi_array.comms.DeferredFrees`).
        """
        return self._lndarray_proxy.view_n

    @property
    def view_h(self):
        """
        View of the locale array including the halo, see :attr:`view_n`.
        """
        return self._lndarray_proxy.view_h

    @property
    def rank_view_n(self):
        """
        View of the tile of this process without the halo, see :attr:`view_n`.
        Its globale indices are :attr:`rank_globale_slice_n`.
        """
        return self._lndarray_proxy.rank_view_n

    @property
    def rank_view_h(self):
        """
        View of the tile of this process including the halo, see :attr:`view_n`.
        Its globale indices are :attr:`rank_globale_slice_h`.
        """
        return self._lndarray_proxy.rank_view_h

    @property
    def rank_globale_slice_n(self):
        """
        The globale indices of the tile of this process, without the halo: a :obj:`tuple`
        with a :obj:`slice` for each axis. Not collective.

        The view :attr:`rank_view_n` holds the elements at these indices. For example,
        a process copies its tile from a :obj:`numpy.ndarray` of the globale shape
        with :samp:`{a}.rank_view_n[...] = {image}[{a}.rank_globale_slice_n]`.
        The tuple is empty for a 0-d array.
        """
        return self._rank_globale_slice(self._lndarray_proxy.rank_view_slice_n)

    @property
    def rank_globale_slice_h(self):
        """
        The globale indices of the tile of this process, including the halo,
        see :attr:`rank_globale_slice_n`. The view :attr:`rank_view_h` holds the elements
        at these indices, once :meth:`update` has copied the halos.
        """
        return self._rank_globale_slice(self._lndarray_proxy.rank_view_slice_h)

    @property
    def _rank_view_is_counted(self):
        """
        Whether the tile of this process, :attr:`rank_view_n`, holds the counted copy of its
        elements. Reductions and reading an element use the counted copies, and each element
        has one. The tiles of the counted locales count
        (see :attr:`mpi_array.distribution.Distribution.counted_locales`): for example,
        only locale 0 of a cloned array. All the processes of a locale see the element of a
        0-d array, so only one of them counts it. Not collective. Calculated when first used.
        """
        is_counted = self._is_counted
        if is_counted is None:
            if self._lndarray_proxy.locale_extent.size_n <= 0:
                is_counted = False
            elif not self.distribution.counted_locales[self.this_locale.inter_locale_rank]:
                is_counted = False
            elif self.ndim == 0:
                is_counted = (self.locale_comms.intra_locale_comm.rank == 0)
            else:
                is_counted = True
            self._is_counted = is_counted
        return is_counted

    def _rank_globale_slice(self, locale_slice):
        """
        Returns the globale indices of :samp:`{locale_slice}`, a :obj:`tuple` of slices of
        the locale array, as slices of :obj:`int`. A locale without elements has no tiles:
        its tile views are views of the whole locale array, which is empty. The returned
        slices are then those of the whole locale array, with the shape of the views.
        """
        proxy = self._lndarray_proxy
        if len(locale_slice) < proxy.lndarray.ndim:
            locale_slice = tuple(slice(0, n) for n in proxy.lndarray.shape)
        return \
            tuple(
                slice(int(s.start), int(s.stop))
                for s in proxy.locale_extent.locale_to_globale_slice_h(locale_slice)
            )

    @property
    def rank_logger(self):
        """
        A :obj:`logging.Logger` for messages from all the processes
        (see :attr:`mpi_array.comms.LocaleComms.rank_logger`).
        """
        return self._comms_and_distrib.locale_comms.rank_logger

    @property
    def root_logger(self):
        """
        A :obj:`logging.Logger` for messages from the root process of the peer communicator
        (see :attr:`mpi_array.comms.LocaleComms.root_logger`).
        """
        return self._comms_and_distrib.locale_comms.root_logger

    def initialise_windows(self):
        """
        Creates the RMA windows required for inter-locale (and peer) one-sided RMA comms.
        """
        self.rma_window_buffer.initialise_windows()

    def intra_locale_barrier(self):
        """
        Waits until all the processes of the locale of this process have called it, a
        barrier over the :samp:`intra_locale_comm`. Use it, for example, after writing
        the locale array and before other processes of the locale read it.
        """
        self.rank_logger.debug(
            "BEG: self.comms_and_distrib.locale_comms.intra_locale_comm.barrier()..."
        )
        self.comms_and_distrib.locale_comms.intra_locale_comm.barrier()
        self.rank_logger.debug(
            "END: self.comms_and_distrib.locale_comms.intra_locale_comm.barrier()."
        )

    def inter_locale_barrier(self):
        """
        Barrier of the inter-locale processes (one process of each locale, collective over
        the :samp:`inter_locale_comm`), the other processes return at once.
        See :meth:`locale_get`.
        """
        if self.comms_and_distrib.locale_comms.have_valid_inter_locale_comm:
            self.rank_logger.debug(
                "BEG: self.comms_and_distrib.locale_comms.inter_locale_comm.barrier()..."
            )
            self.comms_and_distrib.locale_comms.inter_locale_comm.barrier()
            self.rank_logger.debug(
                "END: self.comms_and_distrib.locale_comms.inter_locale_comm.barrier()."
            )

    @property
    def halo_updater(self):
        """
        The :obj:`PerAxisRmaHaloUpdater` which updates the halos of the locale array
        (created when first used), see :meth:`update`.
        """
        if self._halo_updater is None:
            self._halo_updater = \
                PerAxisRmaHaloUpdater(
                    distribution=self.distribution,
                    dtype=self.dtype,
                    order=self.order,
                    inter_locale_win=self.rma_window_buffer.inter_locale_win,
                    dst_buffer=self.lndarray_proxy.lndarray,
                    inter_locale_rank=self.this_locale.inter_locale_rank
                )
            self._halo_updater.rank_logger = self.rank_logger
            self._halo_updater.root_logger = self.root_logger

        return self._halo_updater

    def update(self):
        """
        Updates the halo (ghost) elements of the locale arrays with the elements of the
        neighbouring locales, collective over the :samp:`peer_comm`. The inter-locale
        processes fetch the halos with one-sided RMA, an axis at a time.

        It synchronises: the processes may write the elements until they call it, and
        again once it returns. When it returns, the halo of each tile holds the elements
        of the neighbouring tiles. With one locale, there are no halos to fetch.
        The processes of the locale still wait for each other, because they read
        each other's tiles.
        """
        if self.comms_and_distrib.locale_comms.num_locales == 1:
            # The halos of the tiles are elements of the other tiles, in shared memory.
            self.intra_locale_barrier()
        else:
            rank_logger = self.comms_and_distrib.locale_comms.rank_logger
            # Only communicate data between the ranks
            # of self.comms_and_distrib.locale_comms.inter_locale_comm
            self.comms_and_distrib.locale_comms.peer_comm.barrier()
            if (
                self.comms_and_distrib.locale_comms.have_valid_inter_locale_comm
            ):
                rank_logger.debug(
                    "BEG: update_halos..."
                )
                self.halo_updater.update_halos()
                rank_logger.debug(
                    "END: update_halos."
                )
            self.intra_locale_barrier()

    def calculate_copyfrom_updates(self, src, casting="same_kind"):
        """
        Returns the :obj:`RmaRedistributeUpdater` which copies the elements of :samp:`{src}`
        to this array (see :meth:`copyfrom`). It calculates the updates when they are
        first used.

        :type src: :obj:`gndarray`
        :param src: Array from which the elements are copied.
        :type casting: :obj:`str`
        :param casting: See :samp:`{casting}` parameter in :func:`numpy.copyto`.
        :rtype: :obj:`RmaRedistributeUpdater`
        :return: The updater.
        """
        return \
            RmaRedistributeUpdater(
                self,
                src,
                casting
            )

    def copyfrom(self, src, casting="same_kind"):
        """
        Copies the elements of the :samp:`{src}` array to the same globale indices of
        the :samp:`{self}` array. Collective over the :samp:`peer_comm` of :samp:`{src}`.
        The arrays can have different distributions and dtypes.

        It synchronises: the processes may write :samp:`{src}` until they call it. Once it
        returns, they may read the elements of :samp:`{self}`, or write :samp:`{src}`.

        :type src: :obj:`gndarray`
        :param src: Globale array from which elements are copied.
        :type casting: :obj:`str`
        :param casting: See :samp:`{casting}` parameter in :func:`numpy.copyto`.
        :raises ValueError: If :samp:`{src}` isn't a :obj:`gndarray`, or (on all processes)
           if elements of :samp:`{self}` are not elements of :samp:`{src}`
           (see :meth:`RmaRedistributeUpdater.do_update`).
        """

        if not isinstance(src, gndarray):
            raise ValueError(
                "Got type(src)=%s, expected %s." % (type(src), gndarray)
            )

        redistribute_updater = self.calculate_copyfrom_updates(src, casting)
        redistribute_updater.do_update()

    def _reduce(self, ufunc, initial=_np._NoValue, **kwargs):
        """
        Returns :samp:`{ufunc}.reduce({self}, **{kwargs})`, with :samp:`{initial}` only when
        it is given.
        """
        if initial is not _np._NoValue:
            kwargs["initial"] = initial
        return ufunc.reduce(self, **kwargs)

    def sum(
        self, axis=None, dtype=None, out=None, keepdims=False, initial=_np._NoValue, where=True
    ):
        """
        Returns the sum of the elements, as :meth:`numpy.ndarray.sum`
        and :samp:`numpy.sum({a})` do. Collective over the :samp:`peer_comm`.

        Along all the axes (:samp:`{axis}` is :samp:`None`), all the processes return the
        same NumPy scalar. Along some of them, as in :samp:`{a}.sum(axis=0)`, the result is
        a :obj:`gndarray`. Each locale holds the sum of its part. The locales which differ
        only along the reduced axes hold copies
        (see :meth:`mpi_array.distribution.Distribution.reduced`). So the result
        broadcasts back against the array with no fetch, as in :samp:`{a} - {a}.sum(axis=0)`.

        The :samp:`{where}` must be :samp:`True`. The other arguments are those
        of :meth:`numpy.ndarray.sum`. Along some of the axes, :samp:`{out}` can be
        a :obj:`gndarray` of any distribution. See
        :meth:`mpi_array.globale_ufunc.GndarrayArrayUfuncExecutor.execute_reduce` for the
        errors.
        """
        return \
            self._reduce(
                _np.add, axis=axis, dtype=dtype, out=out, keepdims=keepdims, initial=initial,
                where=where
            )

    def prod(
        self, axis=None, dtype=None, out=None, keepdims=False, initial=_np._NoValue, where=True
    ):
        """
        Returns the product of the elements, as :meth:`numpy.ndarray.prod`
        and :samp:`numpy.prod({a})` do. Collective over the :samp:`peer_comm`: a NumPy scalar
        along all the axes, a :obj:`gndarray` along some of them. See :meth:`sum` for the
        arguments.
        """
        return \
            self._reduce(
                _np.multiply, axis=axis, dtype=dtype, out=out, keepdims=keepdims,
                initial=initial, where=where
            )

    def min(self, axis=None, out=None, keepdims=False, initial=_np._NoValue, where=True):
        """
        Returns the smallest element, as :meth:`numpy.ndarray.min`
        and :samp:`numpy.min({a})` do. Collective over the :samp:`peer_comm`: a NumPy scalar
        along all the axes, a :obj:`gndarray` along some of them. See :meth:`sum` for the
        arguments.

        As in NumPy, a NaN element gives NaN. A reduced axis of length 0 raises
        :obj:`ValueError`, unless :samp:`{initial}` is given.
        """
        return \
            self._reduce(
                _np.minimum, axis=axis, out=out, keepdims=keepdims, initial=initial, where=where
            )

    def max(self, axis=None, out=None, keepdims=False, initial=_np._NoValue, where=True):
        """
        Returns the largest element, as :meth:`numpy.ndarray.max`
        and :samp:`numpy.max({a})` do. Collective over the :samp:`peer_comm`: a NumPy scalar
        along all the axes, a :obj:`gndarray` along some of them. See :meth:`sum` for the
        arguments.

        As in NumPy, a NaN element gives NaN. A reduced axis of length 0 raises
        :obj:`ValueError`, unless :samp:`{initial}` is given.
        """
        return \
            self._reduce(
                _np.maximum, axis=axis, out=out, keepdims=keepdims, initial=initial, where=where
            )

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
        """
        Returns the mean of the elements, as :meth:`numpy.ndarray.mean`
        and :samp:`numpy.mean({a})` do. Collective over the :samp:`peer_comm`: a NumPy scalar
        along all the axes, a :obj:`gndarray` along some of them. See :meth:`sum` for the
        arguments.

        As in NumPy, the mean of integers or booleans is a :obj:`numpy.float64`.
        A :obj:`numpy.float16` mean is computed with a :obj:`numpy.float32` sum. The mean of
        no elements is NaN, with a :obj:`RuntimeWarning`.
        """
        # As numpy._core._methods._mean.
        is_float16_result = False
        if dtype is None:
            if issubclass(self.dtype.type, (_np.integer, _np.bool_)):
                dtype = _np.dtype("f8")
            elif issubclass(self.dtype.type, _np.float16):
                dtype = _np.dtype("f4")
                is_float16_result = True
        total = self.sum(axis=axis, dtype=dtype, out=out, keepdims=keepdims, where=where)
        shape = self.shape
        axes = tuple(range(len(shape))) if axis is None else _normalize_axis_tuple(axis, len(shape))
        count = int(_np.prod([shape[a] for a in axes]))
        if count == 0:
            _warnings.warn("Mean of empty slice.", RuntimeWarning, stacklevel=2)
        if isinstance(total, gndarray):
            # Each copy of a part computes the same bits.
            _np.true_divide(total, count, out=total, casting="unsafe")
            if is_float16_result and (out is None):
                total_float32 = total
                try:
                    total = total_float32.astype(self.dtype)
                finally:
                    total_float32.free()
        elif isinstance(total, _np.ndarray):
            total = _np.true_divide(total, count, out=total, casting="unsafe", subok=False)
            if is_float16_result and (out is None):
                total = self.dtype.type(total)
        elif hasattr(total, "dtype"):
            if is_float16_result:
                total = self.dtype.type(total / count)
            else:
                total = total.dtype.type(total / count)
        else:
            total = total / count
        return total

    def var(
        self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True,
        mean=_np._NoValue, correction=_np._NoValue
    ):
        """
        Returns the variance of the elements, as :meth:`numpy.ndarray.var`
        and :samp:`numpy.var({a})` do. Collective over the :samp:`peer_comm`: a NumPy scalar
        along all the axes, a :obj:`gndarray` along some of them. See :meth:`sum` for the
        arguments.

        As in NumPy, it is the sum of the squared deviations from the mean, divided
        by :samp:`count - {ddof}`. The count is the number of the reduced elements. The variance
        of integers or booleans is a :obj:`numpy.float64`. A complex variance is real,
        computed with :obj:`numpy.absolute`: its last bits can differ from NumPy's.
        With :samp:`{ddof}` at least the count, it is NaN or infinite, with
        a :obj:`RuntimeWarning`.

        :raises NotImplementedError: For a :samp:`{where}` other than :samp:`True`, or
           a :samp:`{mean}`.
        :raises ValueError: For both :samp:`{ddof}` and :samp:`{correction}`, as in NumPy.
        """
        # As numpy._core._methods._var.
        if where is not True:
            raise NotImplementedError("The where argument of var and std is not implemented.")
        if mean is not _np._NoValue:
            raise NotImplementedError("The mean argument of var and std is not implemented.")
        if correction is not _np._NoValue:
            if ddof != 0:
                raise ValueError("ddof and correction can't be provided simultaneously.")
            ddof = correction
        shape = self.shape
        axes = tuple(range(len(shape))) if axis is None else _normalize_axis_tuple(axis, len(shape))
        count = int(_np.prod([shape[a] for a in axes]))
        if ddof >= count:
            _warnings.warn("Degrees of freedom <= 0 for slice", RuntimeWarning, stacklevel=2)
        if (dtype is None) and issubclass(self.dtype.type, (_np.integer, _np.bool_)):
            dtype = _np.dtype("f8")

        # The mean, with the reduced axes kept, broadcasts against the array.
        mean = self.sum(axis=axis, dtype=dtype, keepdims=True)
        try:
            mean = _np.true_divide(mean, count, out=mean, casting="unsafe")
            deviations = self - mean
        finally:
            if isinstance(mean, gndarray):
                mean.free()
        try:
            if issubclass(self.dtype.type, _np.complexfloating):
                squares = _np.absolute(deviations)
                deviations.free()
                deviations = squares
            _np.multiply(deviations, deviations, out=deviations)
            variance = \
                deviations.sum(axis=axis, dtype=dtype, out=out, keepdims=keepdims)
        finally:
            deviations.free()

        divisor = max(count - ddof, 0)
        if isinstance(variance, (gndarray, _np.ndarray)):
            variance = _np.true_divide(variance, divisor, out=variance, casting="unsafe")
        elif hasattr(variance, "dtype"):
            variance = variance.dtype.type(variance / divisor)
        else:
            variance = variance / divisor
        return variance

    def std(
        self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True,
        mean=_np._NoValue, correction=_np._NoValue
    ):
        """
        Returns the standard deviation of the elements, as :meth:`numpy.ndarray.std`
        and :samp:`numpy.std({a})` do: the square root of the variance. Collective over
        the :samp:`peer_comm`: a NumPy scalar along all the axes, a :obj:`gndarray` along
        some of them. See :meth:`var` for the arguments and errors.
        """
        variance = \
            self.var(
                axis=axis, dtype=dtype, out=out, ddof=ddof, keepdims=keepdims, where=where,
                mean=mean, correction=correction
            )
        if isinstance(variance, (gndarray, _np.ndarray)):
            deviation = _np.sqrt(variance, out=variance)
        elif hasattr(variance, "dtype"):
            deviation = variance.dtype.type(_np.sqrt(variance))
        else:
            deviation = _np.sqrt(variance)
        return deviation

    def any(self, axis=None, out=None, keepdims=False, *, where=True):
        """
        Returns whether any element is true, as :meth:`numpy.ndarray.any`
        and :samp:`numpy.any({a})` do. Collective over the :samp:`peer_comm`:
        a :obj:`numpy.bool_` along all the axes, a :obj:`gndarray` along some of them.
        See :meth:`sum` for the arguments.
        """
        return \
            self._reduce(
                _np.logical_or, axis=axis, dtype=bool, out=out, keepdims=keepdims, where=where
            )

    def all(self, axis=None, out=None, keepdims=False, *, where=True):
        """
        Returns whether all the elements are true, as :meth:`numpy.ndarray.all`
        and :samp:`numpy.all({a})` do. Collective over the :samp:`peer_comm`:
        a :obj:`numpy.bool_` along all the axes, a :obj:`gndarray` along some of them.
        See :meth:`sum` for the arguments.
        """
        return \
            self._reduce(
                _np.logical_and, axis=axis, dtype=bool, out=out, keepdims=keepdims, where=where
            )

    def fill(self, value):
        """
        Fill the array (excluding ghost elements) with a scalar value.

        :type value: scalar
        :param value: All non-ghost elements will be assigned this value.
        """
        self.lndarray_proxy.fill(value)
        self.intra_locale_barrier()

    def fill_h(self, value):
        """
        Fill all array elements (including ghost elements) with a scalar value.

        :type value: scalar
        :param value: All elements will be assigned this value.
        """
        self.lndarray_proxy.fill_h(value)
        self.intra_locale_barrier()

    def copy(self, order='C'):
        """
        Returns a copy of the array, with the same distribution (collective, see
        :func:`mpi_array.globale_creation.empty_like`).

        :type order: :samp:`{'C', 'K', 'A'}`
        :param order: Only C order is implemented, see :func:`mpi_array.locale.check_order`.
        :rtype: :obj:`gndarray`
        :return: The copy, including the halo elements.
        """
        from . import globale_creation as _globale_creation

        ary_out = _globale_creation.empty_like(self, order=order)
        ary_out.lndarray_proxy.rank_view_partition_h[...] = \
            self.lndarray_proxy.rank_view_partition_h[...]
        self.intra_locale_barrier()

        return ary_out

    def astype(self, dtype, order='K', casting='unsafe', subok=True, copy=True):
        """
        Returns a copy of the array with the elements cast to :samp:`{dtype}`, as
        :meth:`numpy.ndarray.astype` does. The copy has the same distribution, and its halos
        hold the cast elements of the halos. Collective over the :samp:`peer_comm`: it creates
        an array (see :func:`mpi_array.globale_creation.empty_like`).

        :type dtype: :obj:`numpy.dtype`
        :param dtype: The dtype of the copy.
        :type order: :samp:`{'C', 'K', 'A'}`
        :param order: Only C order is implemented, see :func:`mpi_array.locale.check_order`.
        :type casting: :obj:`str`
        :param casting: The casts which are allowed, as for :func:`numpy.can_cast`. The default
           allows any cast.
        :type subok: :obj:`bool`
        :param subok: Ignored, the copy is a :obj:`gndarray`.
        :type copy: :obj:`bool`
        :param copy: With :samp:`False`, returns the array itself when it already has
           the :samp:`{dtype}`.
        :rtype: :obj:`gndarray`
        :return: The copy.
        :raises TypeError: On all processes, for a cast which :samp:`{casting}` doesn't allow.
        """
        from . import globale_creation as _globale_creation

        dtype = _np.dtype(dtype)
        if (not copy) and (dtype == self.dtype):
            return self
        if not _np.can_cast(self.dtype, dtype, casting=casting):
            raise TypeError(
                "Cannot cast array data from %r to %r according to the rule %r"
                %
                (self.dtype, dtype, casting)
            )
        ary_out = _globale_creation.empty_like(self, dtype=dtype, order=order)
        _np.copyto(
            ary_out.lndarray_proxy.rank_view_partition_h,
            self.lndarray_proxy.rank_view_partition_h,
            casting="unsafe"
        )
        self.intra_locale_barrier()

        return ary_out

    def get_view(self, slice=None, start=None, stop=None, halo=0):
        """
        Returns :samp:`(ary, extent)` pair, where :samp:`ary` is a
        view from the locale extent array corresponding to the
        specified extent arguments. If any of the globale slice
        lies outside the locale extent, then :samp:`ary` is :samp:`None`.
        The :samp:`extent` element is a :obj:`mpi_array.distribution.LocaleExtent`
        instance which corresponds to the specified extent arguments.
        """
        if slice is not None:
            tmp = _np.array(list([s.start, s.stop] for s in slice))
            start = tmp[:, 0]
            stop = tmp[:, 1]

        # Create an extent object equivalent to the argument slice.
        locale_extent = self.lndarray_proxy.locale_extent
        dst_extent =\
            _LocaleExtent(
                peer_rank=locale_extent.peer_rank,
                inter_locale_rank=locale_extent.inter_locale_rank,
                start=start,
                stop=stop,
                slice=slice,
                globale_extent=self.distribution.globale_extent,
                halo=halo,
            )

        locale_ary = None
        if _np.all(
            _np.logical_and(
                dst_extent.start_h >= locale_extent.start_n,
                dst_extent.stop_h <= locale_extent.stop_n
            )
        ):
            # Can return a view of the locale array data
            shape = dst_extent.shape_h
            lstart = locale_extent.globale_to_locale_h(dst_extent.start_h)
            lstop = lstart + shape
            slc = tuple(_builtin_slice(lstart[a], lstop[a]) for a in range(locale_extent.ndim))
            locale_ary = self.lndarray_proxy[slc]

        return locale_ary, dst_extent

    def reshape(self, shape):
        """
        Returns an array containing the same data with a new shape equal to :samp:`{shape}`.
        """
        raise NotImplementedError()

    def locale_get(self, slice=None, start=None, stop=None, halo=0):
        """
        Gets a region of the globale array, collective over
        :samp:`{self}.locale_comms.intra_locale_comm`. Returns a view of the locale array if
        it holds the region. Otherwise, allocates shared memory
        (a :obj:`mpi_array.locale.win_lndarray`) and fetches the elements from remote
        locales with one-sided RMA.

        Free the allocated array with its :samp:`free` method, collective over the
        intra-locale communicator, when it is no longer needed. Raises :obj:`ValueError`
        if the region is not within the array.

        Either result keeps this array alive (its memory isn't freed after garbage
        collection while the result exists). A fetched result which is garbage collected
        is freed when all the processes of the locale have released it
        (see :obj:`mpi_array.comms.DeferredFrees`).

        Synchronisation is the caller's responsibility (the :obj:`numpy.ufunc`
        implementation in :mod:`mpi_array.globale_ufunc` does this):

        - before the fetch, the remote locales must have finished writing the requested
          elements, e.g. call :meth:`inter_locale_barrier` (all locales) after writing;
        - the remote locales must not overwrite the elements until every locale has
          finished fetching. For example, call :meth:`inter_locale_barrier` and
          then :meth:`intra_locale_barrier` (all locales) after fetching. So the other
          processes of each locale wait as well.
        """
        locale_ary, dst_extent = self.get_view(slice=slice, start=start, stop=stop, halo=halo)
        if locale_ary is None:
            # Need to fetch remote data
            _check_extent_within(dst_extent, self.distribution.globale_extent)

            if not self.rma_window_buffer.inter_locale_win_initialised:
                raise ValueError(
                    "Attempting inter-locale one-sided RMA without having created"
                    +
                    " the inter-locale window, call the initialise_windows method"
                    +
                    " (all *peer* ranks)"
                    +
                    " to create windows before performing one-sided RMA."
                )

            # Allocate (shared) memory for the data to be returned.
            locale_ary = \
                _win_lndarray(
                    shape=dst_extent.shape_h,
                    dtype=self.dtype,
                    comm=self.locale_comms.intra_locale_comm
                )
            locale_ary._fetched_from = self

            if self.locale_comms.have_valid_inter_locale_comm:
                # Calculate the update objects which indicate where to fetch the data.
                update_calculator = \
                    _MpiUpdatesForGet(
                        dst_extent=dst_extent,
                        src_distrib=self.distribution,
                        dtype=self.dtype,
                        order=self.order,
                        update_dst_halo=True
                    )
                update_executor = \
                    _RmaUpdateExecutor(
                        inter_win=self.rma_window_buffer.inter_locale_win,
                        dst_lndarray=locale_ary,
                        src_inter_win_rank_attr="inter_locale_rank",
                        rank_logger=self.rank_logger,
                        win_rank=self.locale_comms.inter_locale_comm.rank
                    )
                # Perform the updates, copy locale array data to locale_ary first.
                updates = update_calculator._dst_cpy2_updates[dst_extent.inter_locale_rank]
                update_executor.do_direct_cpy2_update(updates, self.lndarray_proxy.lndarray)

                # Fetch remote data.
                updates = update_calculator._dst_rget_updates[dst_extent.inter_locale_rank]
                update_executor.do_locale_rma_update(updates)

            # All locale processes wait for data fetch to conclude
            self.intra_locale_barrier()

        return locale_ary

    def peer_rank_get(self, slice=None, start=None, stop=None, halo=0):
        """
        Fetches a region of the globale array to this process, one-sided: not collective.
        Returns a view of the locale array if it holds the region. Otherwise, allocates
        memory for this process only (a :obj:`mpi_array.locale.win_lndarray`) and fetches
        the elements from remote locales with one-sided RMA.

        Free the allocated array with its :samp:`free` method when it is no longer needed.
        Raises :obj:`ValueError` if the region is not within the array. Either result keeps
        this array alive.

        Synchronisation is the caller's responsibility. The processes which write the
        requested elements must finish before the fetch, and not overwrite them until it
        has finished. For example, call a :samp:`peer_comm` barrier
        (:samp:`{self}.locale_comms.peer_comm.barrier()`) after writing and after fetching.
        """
        locale_ary, dst_extent = self.get_view(slice=slice, start=start, stop=stop, halo=halo)
        if locale_ary is None:
            # Need to fetch remote data
            _check_extent_within(dst_extent, self.distribution.globale_extent)

            if not self.rma_window_buffer.peer_win_initialised:
                raise ValueError(
                    "Attempting peer one-sided RMA without having created"
                    +
                    " the peer window, call the initialise_windows method (all *peer* ranks)"
                    +
                    " to create windows before performing one-sided RMA."
                )

            # Allocate memory for the data to be returned.
            locale_ary = \
                _win_lndarray(
                    shape=dst_extent.shape_h,
                    dtype=self.dtype,
                    comm=_mpi.COMM_SELF
                )
            locale_ary._fetched_from = self

            update_calculator = \
                _MpiUpdatesForGet(
                    dst_extent=dst_extent,
                    src_distrib=self.distribution,
                    dtype=self.dtype,
                    order=self.order,
                    update_dst_halo=True
                )
            update_executor = \
                _RmaUpdateExecutor(
                    inter_win=self.rma_window_buffer.peer_win,
                    dst_lndarray=locale_ary,
                    src_inter_win_rank_attr="peer_rank",
                    rank_logger=self.rank_logger,
                    win_rank=self.locale_comms.peer_comm.rank
                )
            # Perform the updates, copy locale array data to locale_ary first.
            updates = update_calculator._dst_cpy2_updates[dst_extent.inter_locale_rank]
            update_executor.do_direct_cpy2_update(updates, self.lndarray_proxy.lndarray)

            # Fetch remote data.
            updates = update_calculator._dst_rget_updates[dst_extent.inter_locale_rank]
            update_executor.do_locale_rma_update(updates)

        return locale_ary


def free_all(objects):
    """
    Call the :samp:`free` attribute on all arguments.

    :type objects: sequence of :obj:`object`
    :param objects: Call the :samp:`free` attribute for all objects in this
        sequence (if it exists and it is :obj:`callable`).
    """
    for obj in objects:
        if hasattr(obj, "free") and hasattr(obj.free, "__call__"):
            obj.free()


def copyto(dst, src, casting="same_kind", **kwargs):
    """
    Copy the elements of the :samp:`{src}` array to corresponding elements of
    the :samp:`dst` array.

    :type dst: :obj:`gndarray`
    :param dst: Globale array which receives elements.
    :type src: :obj:`gndarray`
    :param src: Globale array from which elements are copied.
    :type casting: :obj:`str`
    :param casting: See :samp:`{casting}` parameter in :func:`numpy.copyto`.
    """
    if not isinstance(dst, gndarray):
        raise ValueError(
            "Got type(dst)=%s, expected %s." % (type(dst), gndarray)
        )

    dst.copyfrom(src, casting=casting)


__all__ = [s for s in dir() if not s.startswith('_')]
