"""
========================================
The :mod:`mpi_array.distribution` Module
========================================

Apportionment of arrays over locales.

Classes
=======

.. autosummary::
   :toctree: generated/

   GlobaleExtent - Indexing and halo info for globale array.
   ScalarGlobaleExtent - Indexing extent of a scalar (0-d) globale array.
   HaloSubExtent - Indexing sub-extent of globale extent.
   LocaleExtent - Indexing and halo info for locale array region.
   CartLocaleExtent - Indexing and halo info for a tile in a cartesian distribution.
   ScalarLocaleExtent - Indexing extent of a scalar (0-d) locale array.
   Distribution - Apportionment of extents amongst locales.
   ClonedDistribution - Entire array occurs in each locale.
   SingleLocaleDistribution - Entire array occurs on a single locale.
   BlockPartition - Block partition distribution of array extents amongst locales.

Functions
=========

.. autosummary::
   :toctree: generated/

   calculate_split - Splits an extent into blocks, which may be empty.
   convert_slice_split_to_struct - Converts a split into a structured array of extents.

"""
from __future__ import absolute_import
from .license import license as _license, copyright as _copyright, version as _version

import mpi4py.MPI as _mpi
import numpy as _np
import copy as _copy
import collections as _collections

import array_split as _array_split
import array_split.split  # noqa: F401
from array_split.split import convert_halo_to_array_form as _convert_halo_to_array_form

from .indexing import IndexingExtent, HaloIndexingExtent
from .utils import LruCache as _LruCache


__author__ = "Shane J. Latham"
__license__ = _license()
__copyright__ = _copyright()
__version__ = _version()


class GlobaleExtent(HaloIndexingExtent):

    """
    Indexing extent for an entire globale array.
    """

    pass


class ScalarGlobaleExtent(GlobaleExtent):

    """
    Indexing extent for a scalar.
    """

    def __init__(self):
        GlobaleExtent.__init__(self, start=(), stop=(), halo=0)


class HaloSubExtent(HaloIndexingExtent):

    """
    Indexing extent for single region of a larger globale extent.
    Simply over-rides construction to trim the halo to the
    the :samp:`{globale_extent}` (with halo) bounds.
    """

    def __init__(
        self,
        globale_extent=None,
        slice=None,
        halo=0,
        start=None,
        stop=None,
        struct=None
    ):
        """
        Construct. Trims the halo of this extent, so that it stays inside the halo
        region of :samp:`{globale_extent}`.

        :type globale_extent: :obj:`GlobaleExtent`
        :param globale_extent: The indexing extent of the entire array.
        :type slice: sequence of :obj:`slice`
        :param slice: Per-axis start and stop indices (**not including ghost elements**).
        :type halo: :samp:`(len({split}), 2)` shaped array of :obj:`int`
        :param halo: Desired halo, a :samp:`(len(self.start), 2)` shaped array of :obj:`int`
           indicating the per-axis number of outer ghost elements. :samp:`halo[:,0]` is the
           number of ghost elements on the low-index side, and :samp:`halo[:,1]` on the
           high-index side. The halo is trimmed, so that this extent doesn't extend beyond
           the halo of :samp:`{globale_extent}`.
        :type start: sequence of :obj:`slice`
        :param start: Per-axis start indices (**not including ghost elements**).
        :type stop: sequence of :obj:`slice`
        :param stop: Per-axis stop indices (**not including ghost elements**).
        """
        struct_is_none = (struct is None)
        if (not struct_is_none) or (globale_extent is None):
            HaloIndexingExtent.__init__(
                self,
                slice=slice,
                start=start,
                stop=stop,
                halo=halo,
                struct=struct
            )
        elif struct_is_none:
            HaloIndexingExtent.__init__(self, slice=slice, start=start, stop=stop, halo=None)
            halo = _convert_halo_to_array_form(halo, ndim=self.ndim)

            # Axes with size=0 always get zero halo
            halo[_np.where(self.stop_n <= self.start_n)] = 0
            if globale_extent is not None:
                # Calculate the locale halo, truncate if it strays outside
                # the globale_extent halo region.
                halo = \
                    _np.maximum(
                        0,
                        _np.minimum(
                            _np.asarray(
                                [
                                    self.start_n - globale_extent.start_h,
                                    globale_extent.stop_h - self.stop_n
                                ],
                                dtype=halo.dtype
                            ).T,
                            halo
                        )
                    )
            self.halo = halo


class LocaleExtent(HaloSubExtent):

    """
    Indexing extent of the region of the array which a locale holds. Extends
    :obj:`HaloSubExtent` with the ranks of the process which exchanges the elements of
    this extent with other locales. They are :attr:`~LocaleExtent.peer_rank`
    and :attr:`~LocaleExtent.inter_locale_rank`.
    """

    PEER_RANK = 3
    PEER_RANK_STR = "peer_rank"
    INTER_LOCALE_RANK = 4
    INTER_LOCALE_RANK_STR = "inter_locale_rank"

    struct_dtype_dict = _collections.defaultdict(lambda: None)

    @staticmethod
    def create_struct_dtype_from_ndim(cls, ndim):
        """
        Creates a :obj:`numpy.dtype` structure for holding start and stop indices.

        :rtype: :obj:`numpy.dtype`
        :return: :obj:`numpy.dtype` with :samp:`"start"` and :samp:`"stop"` multi-index
           fields of dimension :samp:`{ndim}`.
        """
        return \
            _np.dtype(
                [
                    (cls.START_STR, _np.int64, (ndim,)),
                    (cls.STOP_STR, _np.int64, (ndim,)),
                    (cls.HALO_STR, _np.int64, (ndim, 2)),
                    (cls.PEER_RANK_STR, _np.int64),
                    (cls.INTER_LOCALE_RANK_STR, _np.int64)
                ]
            )

    def __init__(
        self,
        peer_rank=None,
        inter_locale_rank=None,
        globale_extent=None,
        slice=None,
        halo=0,
        start=None,
        stop=None,
        struct=None
    ):
        """
        Construct.

        :type peer_rank: :obj:`int`
        :param peer_rank: Rank of MPI process in :samp:`peer_comm` communicator which
           corresponds to :samp:`{inter_locale_rank}` rank of :samp:`{inter_locale_comm}`.
        :type inter_locale_rank: :obj:`int`
        :param inter_locale_rank: Rank of MPI process in :samp:`inter_locale_comm` communicator.
        :type globale_extent: :obj:`GlobaleExtent`
        :param globale_extent: The indexing extent of the entire array.
        :type slice: sequence of :obj:`slice`
        :param slice: Per-axis start and stop indices (**not including ghost elements**).
        :type halo: :samp:`(len({split}), 2)` shaped array of :obj:`int`
        :param halo: Desired halo, a :samp:`(len(self.start), 2)` shaped array of :obj:`int`
           indicating the per-axis number of outer ghost elements. :samp:`halo[:,0]` is the
           number of ghost elements on the low-index side, and :samp:`halo[:,1]` on the
           high-index side. The halo is trimmed, so that this extent doesn't extend beyond
           the halo of :samp:`{globale_extent}`.
        :type start: sequence of :obj:`slice`
        :param start: Per-axis start indices (**not including ghost elements**).
        :type stop: sequence of :obj:`slice`
        :param stop: Per-axis stop indices (**not including ghost elements**).
        """
        struct_is_none = (struct is None)
        HaloSubExtent.__init__(
            self,
            globale_extent=globale_extent,
            slice=slice,
            start=start,
            stop=stop,
            halo=halo,
            struct=struct
        )
        if struct_is_none:
            self._struct[self.PEER_RANK] = peer_rank
            self._struct[self.INTER_LOCALE_RANK] = inter_locale_rank

    def __eq__(self, other):
        """
        Equality
        """
        return \
            (
                HaloSubExtent.__eq__(self, other)
                and
                (self.peer_rank == other.peer_rank)
                and
                (self.inter_locale_rank == other.inter_locale_rank)
            )

    @property
    def peer_rank(self):
        """
        The rank in the :samp:`peer_comm` communicator of the process which has
        rank :attr:`inter_locale_rank` in the :samp:`inter_locale_comm` communicator.
        An :obj:`int`.
        """
        return self._struct[self.PEER_RANK]

    @property
    def inter_locale_rank(self):
        """
        An :obj:`int` indicating the rank of the process in the :samp:`inter_locale_comm`
        responsible for exchanging data to/from this extent.
        """
        return self._struct[self.INTER_LOCALE_RANK]

    def halo_slab_extent(self, axis, dir):
        """
        Returns indexing extent of the halo *slab* for specified axis.

        :type axis: :obj:`int`
        :param axis: Indexing extent of halo slab for this axis.
        :type dir: :attr:`~mpi_array.indexing.HaloIndexingExtent.LO`
           or :attr:`~mpi_array.indexing.HaloIndexingExtent.HI`
        :param dir: Indicates low-index halo slab or high-index halo slab.
        :rtype: :obj:`mpi_array.indexing.IndexingExtent`
        :return: Indexing extent for halo slab.

        .. todo::

           Provide an example code here.

        """
        start = self.start_h.copy()
        stop = self.stop_h.copy()
        if dir == self.LO:
            stop[axis] = start[axis] + self.halo[axis, self.LO]
        else:
            start[axis] = stop[axis] - self.halo[axis, self.HI]

        return \
            IndexingExtent(
                start=start,
                stop=stop
            )

    def no_halo_extent(self, axis):
        """
        Returns the indexing extent identical to this extent, except
        has the halo trimmed from the axis specified by :samp:`{axis}`.

        :type axis: :obj:`int` or sequence of :obj:`int`
        :param axis: Axis (or axes) for which halo is trimmed.
        :rtype: :obj:`mpi_array.indexing.IndexingExtent`
        :return: Indexing extent with halo trimmed from specified axis (or axes) :samp:`{axis}`.

        .. todo::

           Provide an example code here.
        """
        start = self.start_h.copy()
        stop = self.stop_h.copy()
        if axis is not None:
            start[axis] += self.halo[axis, self.LO]
            stop[axis] -= self.halo[axis, self.HI]

        return \
            IndexingExtent(
                start=start,
                stop=stop
            )

    def to_tuple(self):
        """
        Convert this instance to a :obj:`tuple` which can be passed to constructor
        (or used as a :obj:`dict` key).

        :rtype: :obj:`tuple`
        :return: The :obj:`tuple` representation of this object.
        """
        return \
            (
                self.peer_rank,
                self.inter_locale_rank,
                None,
                None,
                tuple(tuple(row) for row in self.halo.tolist()),
                tuple(self.start_n),
                tuple(self.stop_n),
                None  # struct arg
            )

    def __repr__(self):
        """
        Stringize.
        """
        return \
            (
                (
                    "%s("
                    "start=%s, stop=%s, halo=%s, peer_rank=%s, inter_locale_rank=%s"
                    +
                    ", globale_extent=None"
                    +
                    ", struct=None"
                    ")"
                )
                %
                (
                    self.__class__.__name__,
                    repr(self.start_n.tolist()),
                    repr(self.stop_n.tolist()),
                    repr(self.halo.tolist()),
                    repr(int(self.peer_rank)),
                    repr(int(self.inter_locale_rank)),
                )
            )

    def __str__(self):
        """
        """
        return self.__repr__()


class ScalarLocaleExtent(LocaleExtent):

    """
    Indexing extent for a scalar.
    """

    def __init__(
        self,
        peer_rank,
        inter_locale_rank,
        struct=None
    ):
        LocaleExtent.__init__(
            self,
            peer_rank=peer_rank,
            inter_locale_rank=inter_locale_rank,
            globale_extent=ScalarGlobaleExtent(),
            start=(),
            stop=(),
            struct=struct
        )


class CartLocaleExtent(LocaleExtent):

    """
    Indexing extents for single tile of cartesian domain distribution.
    """

    CART_COORD = 5
    CART_COORD_STR = "cart_coord"
    CART_SHAPE = 6
    CART_SHAPE_STR = "cart_shape"

    struct_dtype_dict = _collections.defaultdict(lambda: None)

    @staticmethod
    def create_struct_dtype_from_ndim(cls, ndim):
        """
        Creates a :obj:`numpy.dtype` structure for holding start and stop indices.

        :rtype: :obj:`numpy.dtype`
        :return: :obj:`numpy.dtype` with :samp:`"start"` and :samp:`"stop"` multi-index
           fields of dimension :samp:`{ndim}`.
        """
        return \
            _np.dtype(
                [
                    (cls.START_STR, _np.int64, (ndim,)),
                    (cls.STOP_STR, _np.int64, (ndim,)),
                    (cls.HALO_STR, _np.int64, (ndim, 2)),
                    (cls.PEER_RANK_STR, _np.int64),
                    (cls.INTER_LOCALE_RANK_STR, _np.int64),
                    (cls.CART_COORD_STR, _np.int64, (ndim,)),
                    (cls.CART_SHAPE_STR, _np.int64, (ndim,))
                ]
            )

    def __init__(
        self,
        peer_rank=None,
        inter_locale_rank=None,
        cart_coord=None,
        cart_shape=None,
        globale_extent=None,
        slice=None,
        halo=None,
        start=None,
        stop=None,
        struct=None
    ):
        """
        Construct.

        :type peer_rank: :obj:`int`
        :param peer_rank: Rank of MPI process in :samp:`peer_comm` communicator which
           corresponds to the :samp:`{inter_locale_rank}` peer_rank in the :samp:`cart_comm`
           cartesian communicator.
        :type inter_locale_rank: :obj:`int`
        :param inter_locale_rank: Rank of MPI process in :samp:`cart_comm` cartesian communicator
           which corresponds to the :samp:`{peer_comm}` peer_rank in the :samp:`peer_comm`
           communicator.
        :type cart_coord: sequence of :obj:`int`
        :param cart_coord: Coordinate index (:meth:`mpi4py.MPI.Cartcomm.Get_coords`) of
           this :obj:`LocaleExtent` in the cartesian domain distribution.
        :type cart_shape: sequence of :obj:`int`
        :param cart_shape: Number of :obj:`LocaleExtent` regions in each axis direction
           of the cartesian distribution.
        :type globale_extent: :obj:`GlobaleExtent`
        :param globale_extent: The indexing extent of the entire array.
        :type slice: sequence of :obj:`slice`
        :param slice: Per-axis start and stop indices (**not including ghost elements**).
        :type halo: :samp:`(len({split}), 2)` shaped array of :obj:`int`
        :param halo: Desired halo, a :samp:`(len(self.start), 2)` shaped array of :obj:`int`
           indicating the per-axis number of outer ghost elements. :samp:`halo[:,0]` is the
           number of ghost elements on the low-index side, and :samp:`halo[:,1]` on the
           high-index side. The halo is trimmed, so that this extent doesn't extend beyond
           the halo of :samp:`{globale_extent}`.
        :type start: sequence of :obj:`slice`
        :param start: Per-axis start indices (**not including ghost elements**).
        :type stop: sequence of :obj:`slice`
        :param stop: Per-axis stop indices (**not including ghost elements**).
        """
        struct_is_none = (struct is None)
        LocaleExtent.__init__(
            self,
            peer_rank=peer_rank,
            inter_locale_rank=inter_locale_rank,
            globale_extent=globale_extent,
            slice=slice,
            halo=halo,
            start=start,
            stop=stop,
            struct=struct
        )
        if struct_is_none:
            self._struct[self.CART_COORD] = cart_coord
            self._struct[self.CART_SHAPE] = cart_shape

    def __eq__(self, other):
        """
        Equality.
        """
        return \
            (
                LocaleExtent.__eq__(self, other)
                and
                _np.all(self.cart_coord == other.cart_coord)
                and
                _np.all(self.cart_shape == other.cart_shape)
            )

    @property
    def cart_rank(self):
        """
        The rank in the :samp:`cart_comm` cartesian communicator of the process which has
        rank :attr:`~LocaleExtent.peer_rank` in the :samp:`peer_comm` communicator.
        An :obj:`int`.
        """
        return self.inter_locale_rank

    @property
    def cart_coord(self):
        """
        A :obj:`tuple` of :obj:`int` indicating the coordinate
        index (:meth:`mpi4py.MPI.Cartcomm.Get_coords`) of
        this :obj:`LocaleExtent` in the cartesian domain distribution.
        """
        return self._struct[self.CART_COORD]

    @property
    def cart_shape(self):
        """
        A :obj:`tuple` of :obj:`int` indicating the number of :obj:`LocaleExtent`
        regions in each axis direction of the cartesian distribution.
        """
        return self._struct[self.CART_SHAPE]

    def to_tuple(self):
        """
        Convert this instance to a :obj:`tuple` which can be passed to constructor
        (or used as a :obj:`dict` key).

        :rtype: :obj:`tuple`
        :return: The :obj:`tuple` representation of this object.
        """
        return \
            (
                self.peer_rank,
                self.inter_locale_rank,
                tuple(self.cart_coord),
                tuple(self.cart_shape),
                None,
                None,
                tuple(tuple(row) for row in self.halo.tolist()),
                tuple(self.start_n),
                tuple(self.stop_n),
                None  # struct arg
            )

    def __repr__(self):
        """
        Stringize.
        """
        return \
            (
                (
                    "%s("
                    +
                    "start=%s, stop=%s, halo=%s, peer_rank=%s, "
                    +
                    "inter_locale_rank=%s, "
                    +
                    "cart_coord=%s, cart_shape=%s"
                    +
                    ", globale_extent=None"
                    +
                    ", struct=None"
                    +
                    ")"
                )
                %
                (
                    self.__class__.__name__,
                    repr(self.start_n.tolist()),
                    repr(self.stop_n.tolist()),
                    repr(self.halo.tolist()),
                    repr(int(self.peer_rank)),
                    repr(int(self.inter_locale_rank)),
                    repr(tuple(_np.asarray(self.cart_coord).tolist())),
                    repr(tuple(_np.asarray(self.cart_shape).tolist())),
                )
            )

    def __str__(self):
        """
        """
        return self.__repr__()


class Distribution(object):

    """
    Describes the apportionment of array extents amongst locales.
    """

    #: The "low index" indices.
    LO = HaloIndexingExtent.LO

    #: The "high index" indices.
    HI = HaloIndexingExtent.HI

    def __init__(
        self,
        globale_extent,
        locale_extents,
        halo=0,
        globale_extent_type=GlobaleExtent,
        locale_extent_type=LocaleExtent,
        inter_locale_rank_to_peer_rank=None
    ):
        """
        Construct.

        :type globale_extent: :obj:`object`
        :param globale_extent: Can be specified as a *sequence-of-int* shape,
            *sequence-of-slice* slice or a :obj:`mpi_array.indexing.IndexingExtent`.
            Defines the globale extent of the array.
        :type locale_extents: sequence of :obj:`object`
        :param locale_extents: Can be specified as a
            sequence of *sequence-of-slice* slices or
            a sequence of :obj:`mpi_array.indexing.IndexingExtent`.
            Defines the distribution of the globale array over locales.
            The element :samp:`locale_extents[r]` defines the extent
            which is to be allocated by :samp:`inter_locale_comm` rank :samp:`r`.
        :type halo: :obj:`int`, sequence of :obj:`int` or :samp:`(ndim, 2)` shaped array
        :param halo: Locale array halo (ghost elements).
        :type globale_extent_type: :obj:`object`
        :param globale_extent_type: The class/type for :attr:`globale_extent`.
        :type locale_extent_type: :obj:`object`
        :param locale_extent_type: The class/type for elements of :attr:`locale_extents`.
        :type inter_locale_rank_to_peer_rank: sequence of :obj:`int` or :obj:`dict`
        :param inter_locale_rank_to_peer_rank: A :obj:`dict`
           of :samp:`(inter_locale_rank, peer_rank)` pairs. If a sequence,
           then :samp:`{inter_locale_rank_to_peer_rank}[inter_locale_rank] = peer_rank`.

        .. todo::

           Provide example here.

        """
        self._peer_ranks_per_locale = None
        self._locale_extent_type = locale_extent_type
        self._globale_extent_type = globale_extent_type
        self._inter_locale_rank_to_peer_rank = inter_locale_rank_to_peer_rank

        self._globale_extent = self.create_globale_extent(globale_extent, halo=0)
        ndim = self._globale_extent.ndim
        self._halo = \
            _convert_halo_to_array_form(halo=_copy.deepcopy(halo), ndim=ndim)
        num_locales = len(locale_extents)

        self._struct_locale_extents = \
            self.create_struct_locale_extents(num_locales=num_locales, ndim=ndim)

        self.initialise_struct_locale_extents(self._struct_locale_extents, locale_extents)

        self._locale_extents = None
        self._max_locale_size_h = None
        self._counted_locales = None
        self._reduced_distributions = dict()

    def create_struct_locale_extents(self, num_locales, ndim):
        """
        Returns a zero-initialised structured array for the extents of :samp:`{num_locales}`
        locales of an :samp:`{ndim}` dimensional array. Its :obj:`numpy.dtype` is the struct
        dtype of the locale extent type.
        """
        return \
            _np.zeros(
                (num_locales,),
                dtype=self._locale_extent_type.get_struct_dtype_from_ndim(
                    self._locale_extent_type,
                    ndim
                )
            )

    def initialise_struct_locale_extents(self, struct_locale_extents, locale_extents_descr):
        """
        Sets the extents of the locales, :samp:`{struct_locale_extents}`
        (see :meth:`create_struct_locale_extents`). It sets their inter-locale and peer ranks,
        their start and stop, and their halo. The halo is trimmed by the halo of the globale
        extent, unless given.

        :type struct_locale_extents: :obj:`numpy.ndarray`
        :param struct_locale_extents: The extents, which are set.
        :type locale_extents_descr: sequence
        :param locale_extents_descr: The extent of each locale: a structured array (with start,
           stop and optionally halo fields), or a sequence of :obj:`tuple` of :obj:`slice`, of
           objects with :samp:`start` and :samp:`stop` attributes, or of shapes (which start
           at zero).
        :raises ValueError: If :samp:`{locale_extents_descr}` isn't one of these.
        """
        num_locales = len(locale_extents_descr)
        START_STR = self._locale_extent_type.START_STR
        STOP_STR = self._locale_extent_type.STOP_STR
        HALO_STR = self._locale_extent_type.HALO_STR
        PEER_RANK_STR = self._locale_extent_type.PEER_RANK_STR
        INTER_LOCALE_RANK_STR = self._locale_extent_type.INTER_LOCALE_RANK_STR
        ndim = 0
        if num_locales > 0:
            ndim = len(struct_locale_extents[START_STR][0])
        if (num_locales > 0) and (ndim > 0):
            initialise_halos = True
            struct_locale_extents[INTER_LOCALE_RANK_STR] = _np.arange(0, num_locales)
            if self._inter_locale_rank_to_peer_rank is not None:
                if isinstance(self._inter_locale_rank_to_peer_rank, _np.ndarray):
                    struct_locale_extents[PEER_RANK_STR] = \
                        self._inter_locale_rank_to_peer_rank[
                            struct_locale_extents[INTER_LOCALE_RANK_STR]
                    ]
                else:
                    struct_locale_extents[PEER_RANK_STR] = \
                        tuple(
                            self._inter_locale_rank_to_peer_rank[inter_locale_rank]
                            for inter_locale_rank in range(num_locales)
                    )
            else:
                struct_locale_extents[PEER_RANK_STR] = _mpi.UNDEFINED

            if (
                isinstance(locale_extents_descr, _np.ndarray)
                and
                (START_STR in locale_extents_descr.dtype.names)
                and
                (STOP_STR in locale_extents_descr.dtype.names)
            ):
                struct_locale_extents[START_STR] = locale_extents_descr[START_STR]
                struct_locale_extents[STOP_STR] = locale_extents_descr[STOP_STR]
                if HALO_STR in locale_extents_descr.dtype.names:
                    struct_locale_extents[HALO_STR] = locale_extents_descr[HALO_STR]
                    initialise_halos = False
            elif (
                (
                    hasattr(locale_extents_descr[0], "__iter__")
                    or
                    hasattr(locale_extents_descr[0], "__getitem__")
                )
                and
                _np.all([isinstance(e, slice) for e in locale_extents_descr[0]])
            ):
                # assume they are all slices
                start_stop = \
                    _np.array(
                        tuple(
                            _np.array(
                                tuple(
                                    (slc.start, slc.stop)
                                    for slc in le_descr
                                )
                            ).T
                            for le_descr in locale_extents_descr
                        )
                    )
                struct_locale_extents[START_STR] = start_stop[:, 0]
                struct_locale_extents[STOP_STR] = start_stop[:, 1]
            elif (
                (
                    hasattr(locale_extents_descr[0], "start")
                    and
                    hasattr(locale_extents_descr[0], "stop")
                )
            ):
                start_stop = \
                    _np.array(
                        tuple(
                            (le_descr.start, le_descr.stop)
                            for le_descr in locale_extents_descr
                        )
                    )
                struct_locale_extents[START_STR] = start_stop[:, 0]
                struct_locale_extents[STOP_STR] = start_stop[:, 1]
            elif (
                (
                    hasattr(locale_extents_descr[0], "__iter__")
                    or
                    hasattr(locale_extents_descr[0], "__getitem__")
                )
                and
                _np.all(
                    [
                        (hasattr(e, "__int__") or hasattr(e, "__long__"))
                        for e in iter(locale_extents_descr[0])
                    ]
                )
            ):
                struct_locale_extents[START_STR] = 0
                struct_locale_extents[STOP_STR] = locale_extents_descr
            else:
                raise ValueError(
                    "Could not construct dtype=%s instances from locale_extents_descr=%s."
                    %
                    (struct_locale_extents.dtype, locale_extents_descr,)
                )
            if initialise_halos:
                self.initialise_struct_locale_extents_halos(
                    struct_locale_extents,
                    self._globale_extent,
                    self._halo
                )

    def initialise_struct_locale_extents_halos(self, struct_locale_extents, globale_extent, halo):
        """
        Trim locale extent halos so they don't extend beyond the :samp:`{globale_extent}` halo.
        """
        START_N_STR = self._locale_extent_type.START_N_STR
        STOP_N_STR = self._locale_extent_type.STOP_N_STR
        HALO_STR = self._locale_extent_type.HALO_STR
        ge_start_h = globale_extent.start_h
        ge_stop_h = globale_extent.stop_h

        msk = struct_locale_extents[STOP_N_STR] > struct_locale_extents[START_N_STR]
        struct_locale_extents[HALO_STR][:, :, self.LO] = \
            _np.maximum(
                0,
                _np.minimum(
                    _np.where(msk, struct_locale_extents[START_N_STR] - ge_start_h, 0),
                    halo[:, self.LO]
                )
        )
        struct_locale_extents[HALO_STR][:, :, self.HI] = \
            _np.maximum(
                0,
                _np.minimum(
                    _np.where(msk, ge_stop_h - struct_locale_extents[STOP_N_STR], 0),
                    halo[:, self.HI]
                )
        )

    def create_locale_extents(self, struct_locale_extents):
        """
        Returns an :obj:`object` array of the locale extents (of the locale extent type)
        of the elements of :samp:`{struct_locale_extents}`.
        """
        return \
            _np.array(
                tuple(
                    self._locale_extent_type(struct=struct_locale_extents[i])
                    for i in range(len(struct_locale_extents))
                ),
                dtype="object"
            )

    def get_peer_rank(self, inter_locale_rank):
        """
        Returns the rank in :samp:`peer_comm` of the process which has
        rank :samp:`{inter_locale_rank}` in the :samp:`inter_locale_comm` communicator.

        :type inter_locale_rank: :obj:`int`
        :param inter_locale_rank: A rank of :samp:`inter_locale_comm`.
        :rtype: :obj:`int`
        :return: The equivalent rank from :samp:`peer_comm`.
        """
        rank = _mpi.UNDEFINED
        if self._inter_locale_rank_to_peer_rank is not None:
            rank = self._inter_locale_rank_to_peer_rank[inter_locale_rank]
        return rank

    def create_globale_extent(self, globale_extent, halo=0):
        """
        Factory method for creating :obj:`GlobaleExtent` object.

        :type globale_extent: :obj:`object`
        :param globale_extent: Can be specified as a *sequence-of-int* shape,
            *sequence-of-slice* slice or a :obj:`mpi_array.indexing.IndexingExtent`.
            Defines the globale extent of the array.
        :type halo: :obj:`int`
        :param halo: Globale array halo (border), currently ignored.
        :rtype: :obj:`GlobaleExtent`
        :return: A :samp:`self._globale_extent_type` instance.

        .. todo::

           Handle :samp:`{globale_extent}` for non-zero :samp:`{halo}`.
        """

        # Don't support globale halo/border yet.
        halo = 0
        if isinstance(globale_extent, self._globale_extent_type):
            globale_extent = _copy.deepcopy(globale_extent)
            globale_extent.halo = halo
        elif (
            hasattr(globale_extent, "__iter__")
            and
            _np.all([isinstance(e, slice) for e in iter(globale_extent)])
        ):
            globale_extent = self._globale_extent_type(slice=globale_extent, halo=halo)
        elif hasattr(globale_extent, "start") and hasattr(globale_extent, "stop"):
            globale_extent = \
                self._globale_extent_type(
                    start=globale_extent.start,
                    stop=globale_extent.stop,
                    halo=halo
                )
        elif (
            (hasattr(globale_extent, "__iter__") or hasattr(globale_extent, "__getitem__"))
            and
            _np.all(
                [
                    (hasattr(e, "__int__") or hasattr(e, "__long__"))
                    for e in iter(globale_extent)
                ]
            )
        ):
            stop = _np.array(globale_extent)
            globale_extent = \
                self._globale_extent_type(start=_np.zeros_like(stop), stop=stop, halo=halo)
        else:
            raise ValueError(
                "Could not construct %s instance from globale_extent=%s."
                %
                (self._globale_extent_type.__name__, globale_extent,)
            )

        return globale_extent

    def find_overlapping_locales(self, start, stop):
        """
        Returns the ranks of the locales whose extents (without halo) intersect the
        region :samp:`[{start}, {stop})`. They are ranks of the :samp:`inter_locale_comm`
        communicator, in increasing order. For a 0-d array, every locale intersects the
        region.

        All locales are checked at once, with array operations and no loop over the locales.

        :type start: sequence of :obj:`int`
        :param start: Per axis start indices of the region.
        :type stop: sequence of :obj:`int`
        :param stop: Per axis stop indices of the region.
        :rtype: :obj:`numpy.ndarray`
        :return: The ranks of the locales which have elements of the region.
        """
        struct_locale_extents = self._struct_locale_extents
        intersects = \
            _np.all(
                _np.maximum(struct_locale_extents[self._locale_extent_type.START_N_STR], start)
                <
                _np.minimum(struct_locale_extents[self._locale_extent_type.STOP_N_STR], stop),
                axis=1
            )
        return _np.flatnonzero(intersects)

    def get_extent_for_rank(self, inter_locale_rank):
        """
        Returns extent associated with the specified rank
        of the :attr:`~mpi_array.comms.LocaleComms.inter_locale_comm` communicator.

        :type inter_locale_rank: :obj:`int`
        :param inter_locale_rank: Return the locale extent
           associated with this rank.
        :rtype: :obj:`LocaleExtent`
        :return: The locale extent for the specified :samp:`{inter_locale_rank}` rank.
        """
        if self._locale_extents is not None:
            extent = self._locale_extents[inter_locale_rank]
        else:
            extent = self._locale_extent_type(struct=self._struct_locale_extents[inter_locale_rank])
        return extent

    @property
    def halo(self):
        """
        A :samp:`(ndim, 2)` shaped array of :obj:`int` indicating the
        halo (ghost elements) for extents. This may differ from the halo of the locale
        extents (:attr:`~mpi_array.indexing.HaloIndexingExtent.halo`), which are trimmed
        to lie within the globale extent.
        """
        return self._halo

    @property
    def globale_extent(self):
        """
        A :obj:`GlobaleExtent` specifying the globale array indexing extent.
        """
        return self._globale_extent

    @property
    def struct_locale_extents(self):
        """
        A structure :obj:`numpy.ndarray` where :samp:`struct_locale_extents[r]`
        is the extent assigned to locale with :samp:`inter_locale_comm` rank :samp:`r`.
        """
        return self._struct_locale_extents

    @property
    def locale_extents(self):
        """
        Sequence of :obj:`LocaleExtent` objects where :samp:`locale_extents[r]`
        is the extent assigned to locale with :samp:`inter_locale_comm` rank :samp:`r`.
        """
        if self._locale_extents is None:
            self._locale_extents = self.create_locale_extents(self._struct_locale_extents)
        return self._locale_extents

    @property
    def num_locales(self):
        """
        An :obj:`int` specifying the number of locales in this distribution.
        """
        return len(self._struct_locale_extents)

    @property
    def max_locale_size_h(self):
        """
        An :obj:`int`, the largest number of elements (including the halo) of a locale
        extent (calculated when first used).
        """
        if self._max_locale_size_h is None:
            s = self._struct_locale_extents
            max_locale_size_h = 0
            if len(s) > 0:
                shapes_h = \
                    s[self._locale_extent_type.STOP_N_STR] \
                    - \
                    s[self._locale_extent_type.START_N_STR] \
                    + \
                    _np.sum(s[self._locale_extent_type.HALO_STR], axis=-1)
                max_locale_size_h = int(_np.max(_np.prod(shapes_h, axis=-1)))
            self._max_locale_size_h = max_locale_size_h
        return self._max_locale_size_h

    @property
    def counted_locales(self):
        """
        A :obj:`numpy.ndarray` of :obj:`bool`, one for each locale, in the order of the
        inter-locale ranks. A locale counts when it has elements, and no locale of a lower
        rank has the same extent. So each element has one counted copy. Every locale of a
        block distribution counts, but only locale 0 of a cloned distribution.

        Reductions and reading an element use the counted copies. Calculated when first
        used, the same on all processes.
        """
        if self._counted_locales is None:
            s = self._struct_locale_extents
            num_locales = len(s)
            counted = _np.zeros((num_locales,), dtype="bool")
            if num_locales > 0:
                start = s[self._locale_extent_type.START_N_STR].reshape(num_locales, -1)
                stop = s[self._locale_extent_type.STOP_N_STR].reshape(num_locales, -1)
                # The first locale of each extent, for an extent of several locales.
                first = _np.unique(_np.hstack((start, stop)), axis=0, return_index=True)[1]
                counted[first] = True
                # A 0-d extent has no axis, and one element.
                counted &= _np.all(stop > start, axis=1)
            self._counted_locales = counted
        return self._counted_locales

    def reduced(self, axes, keepdims=False):
        """
        Returns the distribution of a reduction along :samp:`{axes}`. Each locale holds the
        projection of its extent onto the other axes. So the locales which differ only along
        :samp:`{axes}` hold copies of the same part. With :samp:`{keepdims}`, each reduced
        axis has length 1, and every locale holds its index 0.

        For example, reduce a :samp:`(12, 18)` array on 2 by 2 locales along axis 0. The
        locales at :samp:`(0, 0)` and :samp:`(1, 0)` hold :samp:`[0:9]`, and the other two
        hold :samp:`[9:18]`. A locale whose extent is empty along :samp:`{axes}` only still
        holds its projection.

        The returned :obj:`Distribution` has no halo, and the inter-locale and peer ranks of
        this one. It is created when first asked for, then cached. Makes no MPI calls.

        :type axes: sequence of :obj:`int`
        :param axes: The reduced axes, non-negative and without repeats.
        :type keepdims: :obj:`bool`
        :param keepdims: Whether the reduced axes stay, with length 1.
        :rtype: :obj:`Distribution`
        :return: The distribution of the result.
        """
        axes = tuple(sorted(int(a) for a in axes))
        key = (axes, bool(keepdims))
        distrib = self._reduced_distributions.get(key, None)
        if distrib is None:
            s = self._struct_locale_extents
            num_locales = len(s)
            ndim = self._globale_extent.ndim
            start = s[self._locale_extent_type.START_N_STR].reshape(num_locales, ndim).copy()
            stop = s[self._locale_extent_type.STOP_N_STR].reshape(num_locales, ndim).copy()
            shape = _np.array(self._globale_extent.shape_n, dtype="int64").reshape(ndim)
            if keepdims:
                start[:, list(axes)] = 0
                stop[:, list(axes)] = 1
                shape[list(axes)] = 1
            else:
                kept = [a for a in range(ndim) if a not in axes]
                start = start[:, kept]
                stop = stop[:, kept]
                shape = shape[kept]
            struct_dtype = LocaleExtent.get_struct_dtype_from_ndim(LocaleExtent, len(shape))
            locale_extents = _np.zeros((num_locales,), dtype=struct_dtype)
            locale_extents[LocaleExtent.START_N_STR] = start
            locale_extents[LocaleExtent.STOP_N_STR] = stop
            distrib = \
                Distribution(
                    globale_extent=tuple(int(n) for n in shape),
                    locale_extents=locale_extents,
                    inter_locale_rank_to_peer_rank=self._inter_locale_rank_to_peer_rank
                )
            distrib.peer_ranks_per_locale = self.peer_ranks_per_locale
            self._reduced_distributions[key] = distrib
        return distrib

    @property
    def peer_ranks_per_locale(self):
        """
        A :obj:`numpy.ndarray` of length :attr:`num_locales`. Each element is a sequence
        of :obj:`int`. The element :samp:`self.peer_ranks_per_locale[r]` holds the ranks
        in :samp:`peer_comm` of the processes of the locale with
        extent :samp:`self.locale_extents[r]`.
        """
        return self._peer_ranks_per_locale

    @peer_ranks_per_locale.setter
    def peer_ranks_per_locale(self, prpl):
        self._peer_ranks_per_locale = prpl


class ClonedDistribution(Distribution):

    """
    Distribution where entire globale extent elements occur on every locale.
    """

    def __init__(self, globale_extent, num_locales, halo=0, inter_locale_rank_to_peer_rank=None):
        """
        Initialise.

        :type globale_extent: :obj:`object`
        :param globale_extent: Can be specified as a *sequence-of-int* shape,
            *sequence-of-slice* slice or a :obj:`mpi_array.indexing.IndexingExtent`.
            Defines the globale extent of the array.
        :type num_locales: :obj:`int`
        :param num_locales: Number of locales over which the globale array is cloned.
        :type halo: :obj:`int`, sequence of :obj:`int` or :samp:`(ndim, 2)` shaped array
        :param halo: Locale array halo (ghost elements).
        :type inter_locale_rank_to_peer_rank: sequence of :obj:`int` or :obj:`dict`
        :param inter_locale_rank_to_peer_rank: A :obj:`dict`
           of :samp:`(inter_locale_rank, peer_rank)` pairs. If a sequence,
           then :samp:`{inter_locale_rank_to_peer_rank}[inter_locale_rank] = peer_rank`.

        .. todo::

           Provide example here.
        """
        Distribution.__init__(
            self,
            globale_extent=globale_extent,
            locale_extents=[_copy.deepcopy(globale_extent) for i in range(num_locales)],
            halo=halo,
            inter_locale_rank_to_peer_rank=inter_locale_rank_to_peer_rank
        )


class SingleLocaleDistribution(Distribution):

    """
    Distribution where entire globale extent elements occur on just a single locale.
    """

    def __init__(
        self,
        globale_extent,
        num_locales,
        inter_locale_rank=0,
        halo=0,
        inter_locale_rank_to_peer_rank=None
    ):
        """
        Initialise.

        :type globale_extent: :obj:`object`
        :param globale_extent: Can be specified as a *sequence-of-int* shape,
            *sequence-of-slice* slice or a :obj:`mpi_array.indexing.IndexingExtent`.
            Defines the globale extent of the array.
        :type num_locales: :obj:`int`
        :param num_locales: Number of locales. One non-empty extent on the first
           (i.e. :samp:`inter_locale_rank == 0` rank) locale, empty extents on
           remaining locales.
        :type halo: :obj:`int`, sequence of :obj:`int` or :samp:`(ndim, 2)` shaped array
        :param halo: Locale array halo (ghost elements).
        :type inter_locale_rank_to_peer_rank: sequence of :obj:`int` or :obj:`dict`
        :param inter_locale_rank_to_peer_rank: A :obj:`dict`
           of :samp:`(inter_locale_rank, peer_rank)` pairs. If a sequence,
           then :samp:`{inter_locale_rank_to_peer_rank}[inter_locale_rank] = peer_rank`.
        """
        self._halo = halo
        self._globale_extent_type = GlobaleExtent
        globale_extent = self.create_globale_extent(globale_extent)
        sidx = _np.array(globale_extent.start_n)
        locale_extents = [HaloIndexingExtent(start=sidx, stop=sidx) for i in range(num_locales)]
        locale_extent = locale_extents[inter_locale_rank]
        locale_extent.start_n = globale_extent.start_n
        locale_extent.stop_n = globale_extent.stop_n
        Distribution.__init__(
            self,
            globale_extent=globale_extent,
            locale_extents=locale_extents,
            halo=halo,
            inter_locale_rank_to_peer_rank=inter_locale_rank_to_peer_rank,
            globale_extent_type=self._globale_extent_type
        )


def calculate_split(shape, start, dims):
    """
    Splits an extent into blocks, as :meth:`array_split.ShapeSplitter.calculate_split` does.
    That method rejects an axis of length 0: along such an axis, every block is empty.

    :type shape: sequence of :obj:`int`
    :param shape: The shape of the extent.
    :type start: sequence of :obj:`int`
    :param start: The index of the first element of the extent, along each axis.
    :type dims: sequence of :obj:`int`
    :param dims: The number of blocks along each axis.
    :rtype: :obj:`numpy.ndarray`
    :return: An array of the shape :samp:`{dims}`. Each element holds the :obj:`slice` of a
       block along each axis.
    """
    shape, start, dims = (_np.asarray(a, dtype="int64") for a in (shape, start, dims))
    is_empty = (shape <= 0)
    if not _np.any(is_empty):
        return \
            _array_split.ShapeSplitter(
                array_shape=shape,
                array_start=start,
                axis=dims,
                halo=0
            ).calculate_split()

    # Split the other axes, then add an empty slice for each axis of length 0.
    split_axes = _np.flatnonzero(~is_empty)
    sub_split = None
    if len(split_axes) > 0:
        sub_split = \
            _array_split.ShapeSplitter(
                array_shape=shape[split_axes],
                array_start=start[split_axes],
                axis=dims[split_axes],
                halo=0
            ).calculate_split()
    ndim = len(shape)
    splt = _np.empty(tuple(dims), dtype=[(str(axis), "O") for axis in range(ndim)])
    for block in _np.ndindex(*splt.shape):
        slices = [slice(int(start[axis]), int(start[axis])) for axis in range(ndim)]
        if sub_split is not None:
            for axis, slc in zip(split_axes, sub_split[tuple(_np.asarray(block)[split_axes])]):
                slices[axis] = slc
        splt[block] = tuple(slices)
    return splt


def convert_slice_split_to_struct(splt, globale_extent, halo):
    """
    Converts a split of the globale array, such as one from
    :meth:`array_split.ShapeSplitter.calculate_split`, into a structured array. The array
    holds the start, stop and halo of each part, with the struct :obj:`numpy.dtype`
    of :obj:`mpi_array.indexing.HaloIndexingExtent`.

    The halo of a part is trimmed so that it doesn't extend beyond the halo
    of :samp:`{globale_extent}`. Empty parts have no halo.

    :type splt: :obj:`numpy.ndarray`
    :param splt: The split, an array of :obj:`tuple` of :obj:`slice` (one tuple for
       each tile, without the halo).
    :type globale_extent: :obj:`GlobaleExtent`
    :param globale_extent: The extent of the globale array.
    :type halo: :obj:`int`, sequence of :obj:`int` or :samp:`(ndim, 2)` shaped array
    :param halo: The halo of the tiles, see
       :func:`array_split.split.convert_halo_to_array_form`.
    :rtype: :obj:`numpy.ndarray`
    :return: The structured array, of the shape of :samp:`{splt}`.
    """
    LO = HaloIndexingExtent.LO
    HI = HaloIndexingExtent.HI

    START_N_STR = HaloIndexingExtent.START_N_STR
    STOP_N_STR = HaloIndexingExtent.STOP_N_STR
    HALO_STR = HaloIndexingExtent.HALO_STR

    ndim = len(splt.flatten()[0])
    dt = \
        HaloIndexingExtent.get_struct_dtype_from_ndim(
            HaloIndexingExtent,
            ndim=ndim
        )
    splt_ary = _np.zeros(splt.shape, dtype=dt)
    for i in range(splt.size):
        midx = _np.unravel_index(i, splt.shape)
        splt_ary[START_N_STR][midx] = tuple(slc.start for slc in splt[midx])
        splt_ary[STOP_N_STR][midx] = tuple(slc.stop for slc in splt[midx])

    ge_start_h = globale_extent.start_h
    ge_stop_h = globale_extent.stop_h

    halo = _convert_halo_to_array_form(halo, ndim)
    msk = splt_ary[STOP_N_STR] > splt_ary[START_N_STR]
    slice_lo = (slice(None),) * ndim + (slice(None), LO)
    splt_ary[HALO_STR][slice_lo] = \
        _np.maximum(
            0,
            _np.minimum(
                _np.where(msk, splt_ary[START_N_STR] - ge_start_h, 0),
                halo[:, LO]
            )
    )
    slice_hi = (slice(None),) * ndim + (slice(None), HI)
    splt_ary[HALO_STR][slice_hi] = \
        _np.maximum(
            0,
            _np.minimum(
                _np.where(msk, ge_stop_h - splt_ary[STOP_N_STR], 0),
                halo[:, HI]
            )
    )
    return splt_ary


class BlockPartition(Distribution):

    """
    Block partition of an array (shape) over locales.
    """

    #: The splits of globale extents (least recently used are removed).
    _split_cache = _LruCache(max_size=256)

    def __init__(
        self,
        globale_extent,
        dims,
        cart_coord_to_cart_rank,
        halo=0,
        order="C",
        inter_locale_rank_to_peer_rank=None
    ):
        """
        Creates a block-partitioning of :samp:`{shape}` over locales.

        :type globale_extent: :obj:`GlobaleExtent`
        :param globale_extent: The globale extent to be partitioned.
        :type dims: sequence of :obj:`int`
        :param dims: The number of partitions along each
            dimension, :samp:`len({dims}) == len({globale_extent}.shape_n)`
            and :samp:`num_locales = numpy.prod({dims})`.
        :type halo: :obj:`int`, sequence of :obj:`int` or :samp:`(len({shape}), 2)` shaped array.
        :param halo: Number of *ghost* elements added per axis
           (low-index number of ghost elements may differ to the
           number of high-index ghost elements).
        :type cart_coord_to_cart_rank: :obj:`dict`
        :param cart_coord_to_cart_rank: Mapping between cartesian
           communicator coordinate (:meth:`mpi4py.MPI.Cartcomm.Get_coords`)
           and cartesian communicator rank.
        """
        self._globale_extent_type = GlobaleExtent
        globale_extent = self.create_globale_extent(globale_extent, halo)
        self._dims = dims
        ndim = len(self._dims)
        halo = _convert_halo_to_array_form(halo, ndim)

        key = (globale_extent.to_tuple(), tuple(self._dims), tuple(tuple(row) for row in halo))
        splt = self._split_cache.get(key)
        if splt is None:
            splt = \
                convert_slice_split_to_struct(
                    calculate_split(globale_extent.shape_n, globale_extent.start_n, self._dims),
                    globale_extent,
                    halo
                )
            self._split_cache[key] = splt

        num_locales = splt.size

        if isinstance(cart_coord_to_cart_rank, dict):
            cc2cr = _np.zeros(self._dims, dtype="int64")
            for cart_coord in cart_coord_to_cart_rank.keys():
                cc2cr[cart_coord] = cart_coord_to_cart_rank[cart_coord]
            cart_coord_to_cart_rank = cc2cr
        self._cart_coord_to_cart_rank = cart_coord_to_cart_rank
        self._cart_rank_to_cart_coord_map = _np.zeros((num_locales, ndim), dtype="int64")
        cart_coords_idx = _np.unravel_index(_np.arange(num_locales), self._dims)
        cart_ranks = self._cart_coord_to_cart_rank[cart_coords_idx]
        self._cart_rank_to_cart_coord_map[cart_ranks] = _np.array(cart_coords_idx).T

        locale_extents = _np.empty(num_locales, dtype=splt.dtype)
        locale_extents[cart_ranks] = splt[cart_coords_idx]

        Distribution.__init__(
            self,
            globale_extent=globale_extent,
            locale_extents=locale_extents,
            inter_locale_rank_to_peer_rank=inter_locale_rank_to_peer_rank,
            halo=halo,
            locale_extent_type=CartLocaleExtent,
            globale_extent_type=self._globale_extent_type
        )

    @property
    def dims(self):
        """
        The number of blocks (locales) along each axis.
        """
        return self._dims

    def get_extent_for_cart_coord(self, cart_coord):
        """
        Returns the extent of the locale with the cartesian coordinate :samp:`{cart_coord}`
        (without creating the extents of the other locales).

        :type cart_coord: sequence of :obj:`int`
        :param cart_coord: The coordinate of the locale.
        :rtype: :obj:`CartLocaleExtent`
        :return: The extent of the locale.
        """
        return self.get_extent_for_rank(self._cart_coord_to_cart_rank[tuple(cart_coord)])

    def initialise_struct_locale_extents(self, struct_locale_extents, locale_extents_descr):
        """
        Extends :meth:`Distribution.initialise_struct_locale_extents` with the cartesian
        coordinate and shape of the locales.
        """
        Distribution.initialise_struct_locale_extents(
            self,
            struct_locale_extents,
            locale_extents_descr
        )
        num_locales = len(locale_extents_descr)
        CART_COORD_STR = self._locale_extent_type.CART_COORD_STR
        CART_SHAPE_STR = self._locale_extent_type.CART_SHAPE_STR
        if num_locales > 0:
            struct_locale_extents[CART_COORD_STR] = \
                self._cart_rank_to_cart_coord_map[_np.arange(num_locales)]
            struct_locale_extents[CART_SHAPE_STR] = self._dims

    def __str__(self):
        """
        Stringify.
        """
        s = [str(le) for le in self.locale_extents]
        return ", ".join(s)


__all__ = [s for s in dir() if not s.startswith('_')]
