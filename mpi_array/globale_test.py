"""
========================================
The :mod:`mpi_array.globale_test` Module
========================================

Module defining :mod:`mpi_array.globale` unit-tests.
Execute as::

   python -m mpi_array.globale_test

and with parallelism::

   mpirun -n  2 python -m mpi_array.globale_test
   mpirun -n  4 python -m mpi_array.globale_test
   mpirun -n 27 python -m mpi_array.globale_test


Classes
=======

.. autosummary::
   :toctree: generated/

   GndarrayTest - Tests for :obj:`mpi_array.globale.gndarray`.
   CommLoggerTest - Tests for :obj:`mpi_array.globale.CommLogger`.
   PackageTest - Tests for the names of the :mod:`mpi_array` package.


"""
from __future__ import absolute_import

import contextlib as _contextlib
import io as _io
import os.path as _os_path
import time as _time
import weakref as _weakref
import mpi4py.MPI as _mpi
import numpy as _np

from .license import license as _license, copyright as _copyright, version as _version
from . import globale as _globale
from . import locale as _locale
from .indexing import IndexingExtent as _IndexingExtent
from . import unittest as _unittest
from . import logging as _logging  # noqa: E402,F401
from .comms import create_distribution, LT_PROCESS, LT_NODE, DT_SLAB, DT_BLOCK, DT_CLONED
from .comms import DT_SINGLE_LOCALE
from . import comms as _comms
from . import globale_creation as _globale_creation

__author__ = "Shane J. Latham"
__license__ = _license()
__copyright__ = _copyright()
__version__ = _version()


class GndarrayTest(_unittest.TestCase):

    """
    :obj:`unittest.TestCase` for :obj:`mpi_array.globale.gndarray`.
    """

    def setUp(self):
        """
        """
        _np.random.seed(534219812)

    def test_attr(self):
        """
        Test various attributes of :obj:`mpi_array.globale.gndarray`.
        """
        halos = [0, 3]
        for halo in halos:
            gshape = (50, 17, 23)
            cand = create_distribution(gshape, locale_type=LT_PROCESS, halo=halo)
            locale_comms = cand.locale_comms
            with _globale_creation.zeros(gshape, comms_and_distrib=cand, dtype="int32") as gary:
                rank_val = locale_comms.peer_comm.rank + 1
                gary.rank_view_n[...] = rank_val

                self.assertEqual(gary.dtype, _np.dtype("int32"))
                self.assertSequenceEqual(list(gary.shape), list(gshape))
                self.assertTrue(gary.comms_and_distrib is not None)
                self.assertTrue(gary.lndarray_proxy is not None)
                self.assertTrue(isinstance(gary.lndarray_proxy, _locale.LndarrayProxy))
                self.assertEqual("C", gary.order)
                self.assertTrue(gary.rank_logger is not None)
                self.assertTrue(isinstance(gary.rank_logger, _logging.Logger))
                self.assertTrue(gary.root_logger is not None)
                self.assertTrue(isinstance(gary.root_logger, _logging.Logger))
                gary.rank_logger.info(
                    "halo=%s, gary.rank_view_n.shape=%s",
                    halo,
                    gary.rank_view_n.shape
                )
                gary.rank_logger.info(
                    "gary.rank_view_n=\n%s",
                    gary.rank_view_n
                )
                self.assertEqual(
                    _np.prod(gary.rank_view_n.shape),
                    _np.sum((gary.rank_view_n == rank_val).astype("uint32"), dtype="int64")
                )
                if _np.any(gary.rank_view_h.shape > gary.rank_view_n.shape):
                    cand.locale_comms.rank_logger.info(
                        "gary.rank_view_h = %s" %
                        (gary.rank_view_h,))
                    self.assertEqual(
                        0,
                        _np.sum(
                            _np.where(gary.rank_view_h == rank_val, 0, gary.rank_view_h),
                            dtype="int64"
                        )
                    )

    def test_construct_with_structured_array_dtype(self):
        """
        Construct a
        a :obj:`mpi_array.globale.gndarray`
        `structured array <https://docs.scipy.org/doc/numpy/user/basics.rec.html>`_.
        """
        gshape = (15, 20, 11, 7)
        dt = _np.dtype([('float64', 'f8'), ('u32str', 'U32'), ('int32', 'i4'), ('u1', 'u1')])
        with _globale_creation.empty(shape=gshape, dtype=dt) as gary:
            self.assertEqual(dt, gary.dtype)
            self.assertSequenceEqual(gshape, tuple(gary.shape))

    def do_test_construct_empty_locale_extent(self, locale_type=LT_PROCESS, halo=0):
        """
        Test constructing a :obj:`mpi_array.globale.gndarray` when locale extent is empty.
        """
        # test empty gndarray
        halo_1d = halo
        if _np.array(halo_1d).ndim > 1:
            halo_1d = halo[0]

        gshp = (0, )
        with \
                _globale_creation.empty(
                    shape=gshp, dtype="int32", locale_type=locale_type, halo=halo_1d
                ) as gary:

            self.assertSequenceEqual(gshp, tuple(gary.shape))
            self.assertEqual(0, _np.prod(gary.lndarray_proxy.locale_extent.shape_n))
            self.assertEqual(0, gary.lndarray_proxy.lndarray.size)
            self.assertEqual(0, gary.view_n.size)

        gshp = (15, 20, 11, 0)
        with \
                _globale_creation.empty(
                    shape=gshp,
                    dtype="int32",
                    locale_type=locale_type,
                    halo=halo
                ) \
                as gary:

            self.assertSequenceEqual(gshp, tuple(gary.shape))
            self.assertEqual(0, _np.prod(gary.lndarray_proxy.locale_extent.shape_n))
            self.assertEqual(0, gary.lndarray_proxy.lndarray.size)
            self.assertEqual(0, gary.view_n.size)

            num_locales = gary.locale_comms.num_locales

        # test non-empty gndarray but some empty locale extents
        if num_locales > 1:
            gshp = (15, 20, 11, num_locales // 2)
            dims = (1, 1, 1, 0)
            with \
                    _globale_creation.ones(
                        shape=gshp,
                        dtype="int32",
                        locale_type=locale_type,
                        distrib_type=DT_BLOCK,
                        dims=dims,
                        halo=halo
                    ) as gary:
                self.assertSequenceEqual(gshp, tuple(gary.shape))
                self.assertTrue(
                    _np.any(
                        _np.array(
                            tuple(
                                _np.prod(locale_extent.shape_n)
                                for locale_extent in gary.distribution.locale_extents
                            )
                        )
                    )
                )
                if _np.prod(gary.lndarray_proxy.locale_extent.shape_n) == 0:
                    gary.rank_logger.debug(
                        "gary.lndarray_proxy.locale_extent.shape_n=%s",
                        gary.lndarray_proxy.locale_extent.shape_n
                    )
                    gary.rank_logger.debug(
                        "gary.lndarray_proxy.locale_extent.start_n=%s",
                        gary.lndarray_proxy.locale_extent.start_n
                    )
                    gary.rank_logger.debug(
                        "gary.lndarray_proxy.locale_extent.stop_n=%s",
                        gary.lndarray_proxy.locale_extent.stop_n
                    )
                    gary.rank_logger.debug(
                        "gary.lndarray_proxy.locale_extent.shape_h=%s",
                        gary.lndarray_proxy.locale_extent.shape_h
                    )
                    gary.rank_logger.debug(
                        "gary.lndarray_proxy.locale_extent.start_h=%s",
                        gary.lndarray_proxy.locale_extent.start_h
                    )
                    gary.rank_logger.debug(
                        "gary.lndarray_proxy.locale_extent.stop_h=%s",
                        gary.lndarray_proxy.locale_extent.stop_h
                    )
                    gary.rank_logger.debug(
                        "gary.lndarray_proxy.locale_extent.halo=%s",
                        gary.lndarray_proxy.locale_extent.halo
                    )
                    self.assertTrue(_np.all(gary.lndarray_proxy.locale_extent.halo == 0))
                    self.assertSequenceEqual(
                        tuple(gary.lndarray_proxy.locale_extent.stop_h),
                        tuple(gary.lndarray_proxy.locale_extent.stop_n),
                    )
                    self.assertSequenceEqual(
                        tuple(gary.lndarray_proxy.locale_extent.start_h),
                        tuple(gary.lndarray_proxy.locale_extent.start_n),
                    )

                    self.assertEqual(0, gary.view_n.size)
                    self.assertEqual(0, gary.lndarray_proxy.lndarray.size)

    def test_construct_empty_locale_extent_locale_type_process(self):
        """
        Test constructing a :obj:`mpi_array.globale.gndarray` when locale extent is empty.
        """
        self.do_test_construct_empty_locale_extent(locale_type=LT_PROCESS, halo=0)
        self.do_test_construct_empty_locale_extent(
            locale_type=LT_PROCESS,
            halo=[[1, 2], [3, 4], [4, 3], [2, 1]]
        )

    def test_construct_empty_locale_extent_locale_type_node(self):
        """
        Test constructing a :obj:`mpi_array.globale.gndarray` when locale extent is empty.
        """
        self.do_test_construct_empty_locale_extent(locale_type=LT_NODE, halo=0)
        self.do_test_construct_empty_locale_extent(
            locale_type=LT_NODE,
            halo=[[1, 2], [3, 4], [4, 3], [2, 1]]
        )

    def test_zero_size(self):
        """
        Arrays with an axis of length 0 work in every distribution, as in NumPy: creating,
        updating, assigning, copying, ufuncs, reductions and indexing. Creating a block or
        slab one used to raise :obj:`ValueError`, and so did copying to any of them.
        """
        distrib_types = (DT_BLOCK, DT_SLAB, DT_CLONED, DT_SINGLE_LOCALE)
        for locale_type in (LT_PROCESS, LT_NODE):
            for shape in ((0, 4), (4, 0), (0,), (0, 0, 3)):
                for halo in (0, 1):
                    arrays = []
                    for distrib_type in distrib_types:
                        kwargs = \
                            dict(locale_type=locale_type, distrib_type=distrib_type, halo=halo)
                        arrays.append(_globale_creation.zeros(shape, dtype="int32", **kwargs))
                        arrays.append(
                            _globale_creation.array(_np.ones(shape, dtype="int32"), **kwargs)
                        )
                    for gary in arrays:
                        self.assertEqual(tuple(shape), gary.shape)
                        self.assertEqual(0, gary.view_h.size)
                        gary.update()
                        gary[...] = 5
                        for other in arrays:
                            _globale.copyto(other, gary)
                        with gary + gary as total:
                            self.assertEqual(tuple(shape), total.shape)
                        self.assertEqual((0, 1), (gary.sum(), gary.prod()))
                        self.assertEqual((False, True), (gary.any(), gary.all()))
                        with self.assertRaisesRegex(ValueError, "zero-size array"):
                            gary.max()
                        with self.assertRaises(IndexError):
                            gary[(0,) * len(shape)]
                    _globale.free_all(arrays)

    def test_copyto_empty_locales(self):
        """
        :func:`mpi_array.globale.copyto` copies to and from block arrays with more locales
        than elements, which leave some locales empty. Copying to one used to raise
        :obj:`ValueError` for the empty locales.
        """
        for locale_type in (LT_PROCESS, LT_NODE):
            for shape in ((1,), (2,), (2, 1)):
                for halo in (0, 1):
                    for distrib_type in (DT_BLOCK, DT_SLAB, DT_CLONED, DT_SINGLE_LOCALE):
                        with \
                                _globale_creation.zeros(
                                    shape, dtype="int32", locale_type=locale_type, halo=halo
                                ) as dst, \
                                _globale_creation.full(
                                    shape, 7, dtype="int32", locale_type=locale_type,
                                    distrib_type=distrib_type
                                ) as src:
                            _globale.copyto(dst, src)
                            dst.update()
                            # The parts and the halos of all the locales hold copies.
                            self.assertTrue(
                                dst.locale_comms.peer_comm.allreduce(
                                    bool(_np.all(dst.view_h == 7)),
                                    op=_mpi.LAND
                                )
                            )
                            src.fill(0)
                            _globale.copyto(src, dst)
                            self.assertEqual(7 * _np.prod(shape), src.sum())

    def test_get_item(self):
        """
        :meth:`mpi_array.globale.gndarray.__getitem__` with an integer for each axis returns
        the element of a :obj:`numpy.ndarray` with the same elements, on all processes. It
        reads the tile which holds the element, not a halo (the halos hold other values).
        Indices which select more than one element raise :obj:`NotImplementedError`, and
        the index errors of NumPy are raised on all processes.
        """
        shape = (12, 11, 13)
        distrib_kwargs = \
            (
                dict(distrib_type=DT_BLOCK, locale_type=LT_NODE),
                dict(distrib_type=DT_BLOCK, locale_type=LT_NODE, halo=((0, 1), (2, 0), (1, 1))),
                dict(distrib_type=DT_SLAB, locale_type=LT_NODE, axis=1, halo=2),
                dict(distrib_type=DT_BLOCK, locale_type=LT_PROCESS, halo=1),
                dict(distrib_type=DT_BLOCK, locale_type=LT_PROCESS, dims=(0, 1, 1), halo=2),
                dict(distrib_type=DT_CLONED, locale_type=LT_NODE),
                dict(distrib_type=DT_CLONED, locale_type=LT_PROCESS, halo=1),
                dict(distrib_type=DT_SINGLE_LOCALE, locale_type=LT_PROCESS, halo=1),
            )
        # The corners, and lines along each axis which cross the borders of the locales.
        indices = \
            [
                (i, j, k) for i in (0, -1) for j in (0, -1) for k in (0, -1)
            ] + [
                (i, 5, 6) for i in range(shape[0])
            ] + [
                (6, j, 6) for j in range(-shape[1], 0)
            ] + [
                (6, 5, k) for k in range(shape[2])
            ] + [
                (_np.int64(3), _np.int32(2), -13),
            ]
        world = _mpi.COMM_WORLD

        def is_true_on_all(value):
            return world.allreduce(bool(value), op=_mpi.LAND)

        def raises_on_all(error_type, func, *args):
            try:
                func(*args)
                raised = False
            except error_type:
                raised = True
            return is_true_on_all(raised)

        for kwargs in distrib_kwargs:
            npy_ary = _np.arange(int(_np.prod(shape)), dtype="int32").reshape(shape)
            with _globale_creation.array(npy_ary, **kwargs) as gary:
                if gary.locale_comms.intra_locale_comm.rank == 0:
                    gary.view_h[...] = -1
                gary.intra_locale_barrier()
                gary.rank_view_n[...] = npy_ary[gary.rank_globale_slice_n]
                gary.intra_locale_barrier()
                for index in indices:
                    value = gary[index]
                    expected = npy_ary[index]
                    all_values = world.allgather(value)
                    is_ok = \
                        (
                            (type(value) is type(expected))
                            and
                            (value == expected)
                            and
                            all(v == value for v in all_values)
                        )
                    self.assertTrue(is_true_on_all(is_ok), "kwargs=%s, index=%s" % (kwargs, index))
                # An element reads its new value after an assignment.
                gary[3, 4, 5] = 77
                self.assertTrue(is_true_on_all(gary[3, 4, 5] == 77))

                for index in ((12, 0, 0), (0, -12, 0), (0, 0, 0, 0), (1.0, 0, 0)):
                    self.assertTrue(raises_on_all(IndexError, gary.__getitem__, index))
                for index in (
                    (slice(1, 10), 2, 4),
                    Ellipsis,
                    (0, 0, Ellipsis),
                    0,
                    (None, 0),
                    ([1, 2], 0, 0),
                ):
                    self.assertTrue(raises_on_all(NotImplementedError, gary.__getitem__, index))

        for locale_type in (LT_NODE, LT_PROCESS):
            with _globale_creation.full((), 2.5, locale_type=locale_type) as zero_dim:
                value = zero_dim[()]
                self.assertTrue(is_true_on_all((type(value) is _np.float64) and (value == 2.5)))
                self.assertTrue(raises_on_all(IndexError, zero_dim.__getitem__, 0))
                self.assertTrue(raises_on_all(NotImplementedError, zero_dim.__getitem__, Ellipsis))

    def test_set_item(self):
        """
        :meth:`mpi_array.globale.gndarray.__setitem__` with basic indices gives the elements
        of a :obj:`numpy.ndarray` with the same assignments, halos included (without
        an update). It raises the errors which NumPy raises. Copied to one locale, the array
        has the same elements, so the other locales see the new elements.
        """
        shape = (12, 11, 13)
        distrib_kwargs = \
            (
                dict(distrib_type=DT_BLOCK, locale_type=LT_NODE),
                dict(distrib_type=DT_BLOCK, locale_type=LT_NODE, halo=((0, 1), (2, 0), (1, 1))),
                dict(distrib_type=DT_SLAB, locale_type=LT_NODE, axis=1, halo=2),
                dict(distrib_type=DT_BLOCK, locale_type=LT_PROCESS, halo=1),
                dict(distrib_type=DT_BLOCK, locale_type=LT_PROCESS, dims=(0, 1, 1), halo=2),
                dict(distrib_type=DT_CLONED, locale_type=LT_PROCESS, halo=1),
                dict(distrib_type=DT_SINGLE_LOCALE, locale_type=LT_PROCESS, halo=1),
            )
        # (index, value), and some of them raise.
        assignments = \
            (
                ((10, 10, 10), 1),
                (slice(2, 10), 5),
                ((slice(None, None, 3), Ellipsis, slice(1, None)), 7),
                ((Ellipsis, -1), _np.arange(11) * 100),
                ((slice(None, None, -2), 1), _np.arange(13)),
                ((slice(8, 1, -3), slice(None), slice(2, 3)), [[[9]]]),
                ((0, slice(9, None, -4), slice(-2, None, -5)), _np.arange(9).reshape(3, 3)),
                ((slice(None), 0, 0), _np.ones((1, 1, 12))),
                ((), 4),
                (Ellipsis, 3),
                (_np.int64(3), 2.75),
                ((1, 1, 1), -1.9),
                ((slice(5, 5),), 99),
                ((slice(0, 2),), _np.ones((2, 3))),
                ((slice(None), 0, 0), [[1] * 12]),
                ((slice(None), 0, 0), "x"),
                ((0, 0, 0), 2 ** 40),
                ((12,), 1),
                ((0, -14), 1),
                ((0, 0, 0, 0), 1),
                ((Ellipsis, 0, Ellipsis), 1),
                ((1.0,), 1),
            )
        for kwargs in distrib_kwargs:
            npy_ary = _np.arange(int(_np.prod(shape)), dtype="int32").reshape(shape)
            with _globale_creation.array(npy_ary, **kwargs) as gary:
                gary.update()
                peer_comm = gary.locale_comms.peer_comm
                for index, value in assignments:
                    expected_error = None
                    try:
                        npy_ary[index] = value
                    except Exception as e:
                        expected_error = type(e)
                    error = None
                    try:
                        gary[index] = value
                    except Exception as e:
                        error = type(e)
                    is_ok = \
                        (
                            (error is expected_error)
                            and
                            _np.array_equal(gary.rank_view_n, npy_ary[gary.rank_globale_slice_n])
                            and
                            _np.array_equal(gary.rank_view_h, npy_ary[gary.rank_globale_slice_h])
                        )
                    gary.rank_logger.debug(
                        "kwargs=%s, index=%r: error=%s, expected_error=%s, is_ok=%s",
                        kwargs, index, error, expected_error, is_ok
                    )
                    self.assertTrue(peer_comm.allreduce(is_ok, op=_mpi.LAND))
                with \
                        _globale_creation.empty(
                            shape, dtype="int32", distrib_type=DT_SINGLE_LOCALE
                        ) as copy:
                    _globale.copyto(copy, gary)
                    is_ok = _np.array_equal(copy.rank_view_n, npy_ary[copy.rank_globale_slice_n])
                    self.assertTrue(peer_comm.allreduce(is_ok, op=_mpi.LAND))

    def test_set_item_not_implemented(self):
        """
        :meth:`mpi_array.globale.gndarray.__setitem__` raises :obj:`NotImplementedError`
        for indices which aren't basic indices, and for a :obj:`mpi_array.globale.gndarray`
        value. The array is unchanged.
        """
        with \
                _globale_creation.zeros((20, 20, 20), dtype="int8") as gary, \
                _globale_creation.ones((20,), dtype="int8") as gary1:
            def setitem(index, value):
                gary[index] = value

            self.assertRaises(NotImplementedError, setitem, (None, 2), 22)
            self.assertRaises(NotImplementedError, setitem, [1, 2], 19)
            self.assertRaises(NotImplementedError, setitem, _np.array([1, 2]), 19)
            self.assertRaises(NotImplementedError, setitem, (Ellipsis, gary1 > 0), 19)
            self.assertRaises(NotImplementedError, setitem, True, 101)
            self.assertRaises(NotImplementedError, setitem, (0, 0), gary1)
            self.assertTrue((gary == 0).all())

    def test_set_item_0d(self):
        """
        :meth:`mpi_array.globale.gndarray.__setitem__` of a 0-d array, whose element every
        locale has (one process of the locale writes it).
        """
        for locale_type in (LT_NODE, LT_PROCESS):
            with _globale_creation.zeros((), dtype="float64", locale_type=locale_type) as gary:
                gary[()] = 5
                self.assertTrue((gary == 5).all())
                gary[...] = 6.5
                self.assertTrue((gary == 6.5).all())

                def setitem(index, value):
                    gary[index] = value

                self.assertRaises(IndexError, setitem, 0, 1)
                self.assertRaises(ValueError, setitem, (), [1, 2])
                self.assertTrue((gary == 6.5).all())

    def test_astype(self):
        """
        :meth:`mpi_array.globale.gndarray.astype` gives a copy with the dtype, distribution
        and halos of :meth:`numpy.ndarray.astype`. A cast which :samp:`casting` doesn't allow
        raises :obj:`TypeError` on all processes.
        """
        world = _mpi.COMM_WORLD
        npy_ary = _np.linspace(-3.0, 3.0, 9 * 7).reshape(9, 7)
        for kwargs in (
            dict(distrib_type=DT_BLOCK, locale_type=LT_NODE, halo=1),
            dict(distrib_type=DT_BLOCK, locale_type=LT_PROCESS, halo=((1, 0), (0, 2))),
            dict(distrib_type=DT_CLONED, locale_type=LT_PROCESS),
            dict(distrib_type=DT_SINGLE_LOCALE, locale_type=LT_NODE, halo=1),
        ):
            with _globale_creation.array(npy_ary, **kwargs) as gary:
                gary.update()
                casts = (("int16", "unsafe"), ("float32", "same_kind"), ("c16", "safe"))
                for dtype, casting in casts:
                    with gary.astype(dtype, casting=casting) as cast:
                        self.assertEqual(_np.dtype(dtype), cast.dtype)
                        self.assertTrue(cast.distribution is gary.distribution)
                        # The halos are cast too, as for each element of the locale array.
                        expected = gary.view_h.astype(dtype)
                        self.assertTrue(
                            world.allreduce(bool(_np.array_equal(cast.view_h, expected)), _mpi.LAND)
                        )
                for casting in ("safe", "same_kind", "no"):
                    try:
                        gary.astype("int32", casting=casting)
                        raised = False
                    except TypeError:
                        raised = True
                    self.assertTrue(world.allreduce(raised, op=_mpi.LAND))
                self.assertTrue(gary.astype("float64", copy=False) is gary)
                with gary.astype("float64") as same:
                    self.assertFalse(same is gary)
                    self.assertTrue((same == gary).all())

        with _globale_creation.full((), 2.75, locale_type=LT_NODE) as zero_dim:
            with zero_dim.astype("int8") as cast:
                self.assertEqual(_np.int8(2), cast[()])

    def run_doc_script(self, doc_path, script_name):
        """
        Runs the script of a Markdown page of the source tree: the first fenced code block
        after the paragraph which introduces it (as "the `{script_name}` script").
        Skips the test when the page isn't there, as for an installed package.

        :type doc_path: :obj:`str`
        :param doc_path: The path of the page, relative to the root of the source tree.
        :type script_name: :obj:`str`
        :param script_name: The name of the script, such as :samp:`"quickstart.py"`.
        :rtype: :obj:`tuple`
        :return: The :samp:`(code, output)` pair: the code of the script, and what it
           printed on this process.
        """
        file_name = \
            _os_path.realpath(_os_path.join(_os_path.dirname(__file__), "..", doc_path))
        if not _os_path.exists(file_name):
            self.skipTest("No %s at %s." % (doc_path, file_name))
        with open(file_name, "rt") as doc_file:
            lines = doc_file.read().split("\n")
        intro = [i for i in range(len(lines)) if ("`%s` script" % script_name) in lines[i]]
        self.assertTrue(len(intro) > 0)
        start = intro[0]
        while not lines[start].startswith("```"):
            start += 1
        code_lines = []
        for line in lines[start + 1:]:
            if line.startswith("```"):
                break
            code_lines.append(line)
        code = "\n".join(code_lines)
        output = _io.StringIO()
        with _contextlib.redirect_stdout(output):
            exec(compile(code, file_name + ":" + script_name, "exec"), dict())
        return code, output.getvalue()

    def test_array_function(self):
        """
        The NumPy functions of :meth:`mpi_array.globale.gndarray.__array_function__`. The
        reductions, :func:`numpy.shape`, :func:`numpy.ndim` and :func:`numpy.size` give the
        results of NumPy. The other functions raise :obj:`TypeError` on all processes.
        """
        npy_ary = _np.arange(6 * 8, dtype="float64").reshape(6, 8)
        reductions = \
            (
                _np.sum, _np.prod, _np.min, _np.max, _np.amin, _np.amax, _np.mean, _np.var,
                _np.std, _np.any, _np.all, _np.ptp
            )
        for kwargs in (
            dict(locale_type=LT_PROCESS, distrib_type=DT_BLOCK),
            dict(locale_type=LT_NODE, distrib_type=DT_CLONED),
        ):
            with _globale_creation.array(npy_ary, **kwargs) as gary:
                self.assertEqual(48, gary.size)
                self.assertEqual((6, 8), _np.shape(gary))
                self.assertEqual(2, _np.ndim(gary))
                self.assertEqual(48, _np.size(gary))
                self.assertEqual(8, _np.size(gary, 1))
                # The elements are integers, so the sums are exact in any order.
                for func in reductions:
                    self.assertEqual(func(npy_ary), func(gary), func.__name__)
                for func in (_np.mean, _np.ptp):
                    with func(gary, axis=0) as result:
                        expected = func(npy_ary, axis=0)[result.rank_globale_slice_n]
                        self.assertTrue(_np.array_equal(expected, result.rank_view_n))
                for func in (
                    lambda: _np.cumsum(gary),
                    lambda: _np.argmax(gary),
                    lambda: _np.reshape(gary, (8, 6)),
                    lambda: _np.concatenate((gary, gary)),
                    lambda: _np.dot(npy_ary.T, gary),
                ):
                    with self.assertRaises(TypeError):
                        func()

    def test_array_conversion(self):
        """
        :meth:`mpi_array.globale.gndarray.__array__` raises :obj:`TypeError` on all processes,
        so NumPy doesn't convert a :obj:`mpi_array.globale.gndarray` to a :obj:`numpy.ndarray`.
        The ufuncs still work with a :obj:`numpy.ndarray` input, as they don't convert the array.
        """
        npy_ary = _np.arange(6 * 8, dtype="float64").reshape(6, 8)
        for kwargs in (
            dict(locale_type=LT_PROCESS, distrib_type=DT_BLOCK),
            dict(locale_type=LT_NODE, distrib_type=DT_CLONED),
        ):
            with _globale_creation.array(npy_ary, **kwargs) as gary:
                for func in (
                    lambda: _np.asarray(gary),
                    lambda: _np.asarray(gary, dtype="float64"),
                    lambda: _np.asanyarray(gary),
                    lambda: _np.array(gary, copy=True),
                    lambda: _np.array([gary, gary]),
                    lambda: npy_ary.copy().__setitem__(Ellipsis, gary),
                ):
                    with self.assertRaises(TypeError):
                        func()
                self.assertTrue(_globale_creation.asarray(gary) is gary)
                with npy_ary + gary as total:
                    expected = (2 * npy_ary)[total.rank_globale_slice_n]
                    self.assertTrue(_np.array_equal(expected, total.rank_view_n))

    def test_bool(self):
        """
        :meth:`mpi_array.globale.gndarray.__bool__` raises :obj:`ValueError` on all processes,
        for many elements and for one, true or false. So :samp:`if {a} == {b}:` fails, where it
        was always true. The reductions :samp:`all` and :samp:`any` give the truth values.
        """
        for kwargs in (
            dict(locale_type=LT_PROCESS, distrib_type=DT_BLOCK),
            dict(locale_type=LT_NODE, distrib_type=DT_CLONED),
        ):
            with \
                    _globale_creation.zeros((6, 8), **kwargs) as gary, \
                    _globale_creation.full((), 2.5, locale_type=kwargs["locale_type"]) as zero_dim:
                for ary, value in ((gary, 0.0), (zero_dim, 2.5)):
                    with (ary == value) as is_value, (ary == 1) as is_one:
                        for func in (
                            lambda: bool(is_one),
                            lambda: not is_value,
                            lambda: 1 if is_value else 0,
                        ):
                            with self.assertRaises(ValueError):
                                func()
                        self.assertTrue(is_value.all())
                        self.assertFalse(is_one.any())

    def test_readme_quick_start(self):
        """
        Runs the ``quickstart.py`` code block from :samp:`README.md`
        (the code asserts the resulting element values).
        """
        code, output = self.run_doc_script("README.md", "quickstart.py")
        self.assertTrue("mpia.zeros" in code)

    def test_tutorial_smooth(self):
        """
        Runs the ``smooth.py`` script of the tutorial (:samp:`docs/source/tutorial/index.md`).
        Rank 0 prints whether its result matches NumPy, the other processes print nothing.
        """
        code, output = self.run_doc_script("docs/source/tutorial/index.md", "smooth.py")
        comm = _mpi.COMM_WORLD
        if comm.rank == 0:
            is_ok = \
                (
                    output.startswith("processes: %s," % comm.size)
                    and
                    output.endswith(", matches NumPy: True\n")
                )
        else:
            is_ok = (output == "")
        self.assertTrue(comm.allreduce(is_ok, op=_mpi.LAND))

    def test_copyto_permuted_cart_comm(self):
        """
        Block distribution with a :samp:`cart_comm` whose ranks are ordered differently
        from the :samp:`inter_locale_comm` ranks (as :samp:`Create_cart(reorder=True)`
        is allowed to do). The :samp:`peer_ranks_per_locale` table was in
        inter-locale rank order while the locale extents are in cart rank order,
        so :func:`mpi_array.globale.copyto` copied the wrong blocks.
        Tests single process locales and (if possible) two process locales.
        A default block array is created first, then arrays with new :samp:`cart_comm`
        objects which are only passed on the inter-locale processes, so the processes
        of a locale get different communicator cache hit/miss results (which must not
        deadlock).
        """
        world = _mpi.COMM_WORLD
        npy_ary = _np.arange(8 * world.size * 3, dtype="float64").reshape(8 * world.size, 3)
        intra_locale_comms = [_mpi.COMM_SELF, ]
        if (world.size % 2) == 0:
            intra_locale_comms.append(world.Split(world.rank // 2, world.rank))
        for intra_locale_comm in intra_locale_comms:
            kwargs = dict(peer_comm=world, intra_locale_comm=intra_locale_comm)
            inter_locale_comm = _comms.LocaleComms(**kwargs).inter_locale_comm
            with \
                    _globale_creation.zeros(
                        npy_ary.shape, distrib_type=DT_BLOCK, dims=(0, 1), **kwargs
                    ) as default_ary:
                for not_inter_locale_cart_comm in (_mpi.COMM_NULL, None):
                    cart_comm = not_inter_locale_cart_comm
                    if inter_locale_comm != _mpi.COMM_NULL:
                        # Reverse the rank order.
                        reversed_comm = \
                            inter_locale_comm.Split(
                                0,
                                inter_locale_comm.size - 1 - inter_locale_comm.rank
                            )
                        cart_comm = \
                            reversed_comm.Create_cart(
                                [reversed_comm.size, 1], [False, False], reorder=False
                            )
                        reversed_comm.Free()
                    with \
                            _globale_creation.asarray(
                                npy_ary, distrib_type=DT_BLOCK, dims=(0, 1), cart_comm=cart_comm,
                                **kwargs
                            ) as src, \
                            _globale_creation.zeros(
                                npy_ary.shape, distrib_type=DT_CLONED, **kwargs
                            ) as dst:

                        # This process belongs to the locale of its own locale extent.
                        self.assertTrue(
                            world.rank
                            in
                            src.distribution.peer_ranks_per_locale[src.this_locale[0]]
                        )
                        _globale.copyto(dst, src)
                        self.assertTrue(_np.all(dst.view_n == npy_ary))

                        _globale.copyto(default_ary, src)
                        _globale.copyto(dst, default_ary)
                        self.assertTrue(_np.all(dst.view_n == npy_ary))

                        with _globale_creation.zeros_like(src) as src_copy:
                            _globale.copyto(src_copy, dst)
                            self.assertTrue((src_copy == src).all())

    def test_copyto_padded_struct_dtype(self):
        """
        Redistribution (:func:`mpi_array.globale.copyto`) of an array with a structured
        dtype which has padding (MPI datatype extent used to be smaller than the itemsize).
        """
        # Packed fields (11 bytes) padded to an itemsize of 16 bytes.
        dtyp = \
            _np.dtype(
                {
                    "names": ["m0", "m1", "m2"],
                    "formats": ["int8", "float64", "int16"],
                    "offsets": [0, 1, 9],
                    "itemsize": 16
                }
            )
        npy_ary = _np.zeros((4 * _mpi.COMM_WORLD.size + 3, 5), dtype=dtyp)
        npy_ary["m0"] = (_np.arange(npy_ary.size) % 100).reshape(npy_ary.shape)
        npy_ary["m1"] = _np.arange(npy_ary.size).reshape(npy_ary.shape) + 0.5
        npy_ary["m2"] = -_np.arange(npy_ary.size).reshape(npy_ary.shape)
        for locale_type in (LT_PROCESS, LT_NODE):
            with \
                    _globale_creation.asarray(
                        npy_ary, locale_type=locale_type, distrib_type=DT_BLOCK
                    ) as src, \
                    _globale_creation.empty(
                        npy_ary.shape, dtype=dtyp, locale_type=locale_type, distrib_type=DT_CLONED
                    ) as dst:
                _globale.copyto(dst, src)
                self.assertSequenceEqual(npy_ary.tolist(), dst.view_n.tolist())

    def test_locales_of_different_sizes(self):
        """
        Locales with different numbers of processes (e.g. locales of 1 and 2 processes
        at 3 processes). Array creation used to deadlock: a single process locale
        allocated its memory with a collective over all processes, while the processes
        of the other locales allocated shared memory over their own locale.
        Tests creation, halo update, :func:`mpi_array.globale.copyto`, a ufunc
        which fetches remote input elements, and the functions which create an array
        like another one (they used to raise :obj:`ValueError`, the partitioning of each
        locale array was checked against the sizes of all locales).
        """
        world = _mpi.COMM_WORLD
        node_comm = world.Split_type(_mpi.COMM_TYPE_SHARED, key=world.rank)
        # Locale i of a node has (up to) i + 1 processes.
        locale_index = 0
        while ((locale_index + 1) * (locale_index + 2)) // 2 <= node_comm.rank:
            locale_index += 1
        intra_locale_comm = node_comm.Split(locale_index, node_comm.rank)
        node_comm.Free()
        kwargs = dict(peer_comm=world, intra_locale_comm=intra_locale_comm)

        npy_ary = _np.arange(10 * world.size + 3, dtype="float64")
        with \
                _globale_creation.zeros(
                    npy_ary.shape, distrib_type=DT_BLOCK, halo=1, **kwargs
                ) as blk, \
                _globale_creation.zeros(npy_ary.shape, distrib_type=DT_CLONED, **kwargs) as cln, \
                _globale_creation.asarray(
                    npy_ary, distrib_type=DT_SINGLE_LOCALE, **kwargs
                ) as sgl:

            lndarray_proxy = blk.lndarray_proxy
            locale_extent = lndarray_proxy.locale_extent
            if lndarray_proxy.rank_view_n.size > 0:
                rank_slice = \
                    locale_extent.locale_to_globale_slice_h(lndarray_proxy.rank_view_slice_n)
                blk.rank_view_n[...] = npy_ary[rank_slice]
            blk.update()
            ok = _np.all(lndarray_proxy.lndarray == npy_ary[locale_extent.to_slice_h()])

            _globale.copyto(cln, blk)
            ok = ok and _np.all(cln.view_n == npy_ary)

            # The result has the block distribution, the locales (except locale 0)
            # fetch their elements of sgl from locale 0.
            with (blk + sgl) as result:
                _globale.copyto(cln, result)
                ok = ok and _np.all(cln.view_n == 2 * npy_ary)

            with \
                    _globale_creation.zeros_like(blk) as zeros, \
                    blk.copy() as blk_copy, \
                    _globale_creation.array(blk, dtype="int32") as int_blk:
                ok = ok and (zeros == 0).all() and (blk_copy == blk).all()
                ok = ok and (int_blk == blk).all()
            mantissa, exponent = _np.frexp(blk)
            with mantissa, exponent:
                ok = ok and (_np.ldexp(mantissa, exponent) == blk).all()

            self.assertTrue(world.allreduce(bool(ok), op=_mpi.LAND))

    def test_exit_with_exception_skips_free(self):
        """
        Leaving a :samp:`with` block because of an exception skips the (collective) free.
        When only some processes raised, these processes used to wait in the collective
        free for processes which never reached it, so the job hung instead of the
        exception propagating.
        """
        world = _mpi.COMM_WORLD
        with _globale_creation.zeros((10 * world.size,), dtype="int32") as gary:
            gary.initialise_windows()
            rma_window_buffer = gary.rma_window_buffer

            with self.assertRaises(RuntimeError):
                with gary:
                    raise RuntimeError("Raised on all processes.")
            not_freed = \
                (gary.rma_window_buffer is rma_window_buffer) \
                and \
                (rma_window_buffer.peer_win != _mpi.WIN_NULL)
            self.assertTrue(world.allreduce(not_freed, op=_mpi.LAND))

            if world.rank == 0:
                with self.assertRaises(RuntimeError):
                    with gary:
                        raise RuntimeError("Raised on rank 0 only.")
            world.barrier()
            gary.fill(1)
            self.assertTrue((gary == 1).all())

        self.assertTrue(gary.rma_window_buffer is None)
        self.assertEqual(_mpi.WIN_NULL, rma_window_buffer.peer_win)

    def test_garbage_collection_defers_free(self):
        """
        Garbage collection of a gndarray doesn't free its windows (collective MPI calls):
        they are freed when the processes agree, after all of them have released it
        (:obj:`mpi_array.comms.DeferredFrees`), with a single process at once. They agree
        when they create arrays, every few arrays. The windows used to be freed collectively
        when the array was garbage collected, so a process which released it on its own (e.g.
        a temporary while an exception propagates on that process) waited for the others in
        the free, the job hung.
        """
        world = _mpi.COMM_WORLD
        shape = (10 * world.size,)
        deferred_frees = _comms.deferred_frees
        deferred_frees.free_agreed(world)
        gary = _globale_creation.zeros(shape, dtype="int32")
        gary.initialise_windows()
        rma_window_buffer = gary.rma_window_buffer
        ref = _weakref.ref(gary)
        is_ok = True
        if world.rank == 0:
            del gary
            is_ok = is_ok and (ref() is None)
        if world.size > 1:
            is_ok = is_ok and (rma_window_buffer.intra_locale_win != _mpi.WIN_NULL)
            deferred_frees.free_agreed(world)
            # The other processes hold the array.
            is_ok = is_ok and (rma_window_buffer.intra_locale_win != _mpi.WIN_NULL)
            if world.rank == 0:
                is_ok = is_ok and (deferred_frees.num_deferred(world) == 1)
        if world.rank != 0:
            del gary
        # The processes agree when they create arrays.
        for i in range(deferred_frees.max_allocations):
            with _globale_creation.zeros(shape) as other:
                other.fill(1)
        is_ok = \
            is_ok \
            and \
            (ref() is None) \
            and \
            (rma_window_buffer.intra_locale_win == _mpi.WIN_NULL) \
            and \
            (rma_window_buffer.peer_win == _mpi.WIN_NULL) \
            and \
            (deferred_frees.num_deferred(world) == 0)
        self.assertTrue(world.allreduce(bool(is_ok), op=_mpi.LAND))

    def test_fetched_region_free_deferred(self):
        """
        Garbage collection of a region fetched by :meth:`mpi_array.globale.gndarray.locale_get`
        (a :obj:`mpi_array.locale.win_lndarray` in the memory of a window of the processes of
        the locale) defers the free of its window: it is freed when the processes of the
        locale allocate after all of them have released it. It used to stay allocated
        until MPI was finalized.
        """
        world = _mpi.COMM_WORLD
        # Locales of two processes (one for the last locale of an odd number of processes).
        intra_locale_comm = world.Split(world.rank // 2, world.rank)
        shape = (10 * world.size,)

        def fetch(gary):
            gary.inter_locale_barrier()
            fetched = gary.locale_get(start=(0,), stop=shape)
            gary.inter_locale_barrier()
            gary.intra_locale_barrier()
            return fetched

        def free(fetched):
            if isinstance(fetched, _locale.win_lndarray):
                fetched.free()

        with \
                _globale_creation.ones(
                    shape,
                    peer_comm=world,
                    intra_locale_comm=intra_locale_comm
                ) as gary:
            gary.initialise_windows()
            fetched = fetch(gary)
            is_ok = bool(_np.all(fetched == 1))
            win = fetched.win if isinstance(fetched, _locale.win_lndarray) else None
            if intra_locale_comm.rank == 0:
                del fetched
            free(fetch(gary))
            _comms.deferred_frees.free_agreed(intra_locale_comm)
            if (win is not None) and (intra_locale_comm.size > 1):
                # The other process of the locale holds it.
                is_ok = is_ok and (win != _mpi.WIN_NULL)
            if intra_locale_comm.rank != 0:
                del fetched
            # The processes of the locale agree when they fetch.
            for i in range(_comms.deferred_frees.max_allocations):
                free(fetch(gary))
            is_ok = is_ok and ((win is None) or (win == _mpi.WIN_NULL))
            self.assertTrue(world.allreduce(bool(is_ok), op=_mpi.LAND))
        intra_locale_comm.Free()

    def test_temporaries_dont_accumulate(self):
        """
        The frees of temporaries are deferred (see :obj:`mpi_array.comms.DeferredFrees`),
        they are freed when the processes create arrays, every few arrays: the number of
        deferred arrays is bounded in a loop which creates temporaries in each iteration.
        """
        world = _mpi.COMM_WORLD
        deferred_frees = _comms.deferred_frees
        with _globale_creation.ones((100 * world.size,)) as gary:
            for i in range(5 * deferred_frees.max_allocations):
                result = (gary + 1) * 2
            # At most one temporary was released for each allocation since the processes
            # last agreed (checked before the comparison below creates another one).
            self.assertTrue(deferred_frees.num_deferred(world) <= deferred_frees.max_allocations)
            self.assertTrue((result == 4).all())
            del result
            deferred_frees.free_agreed(world)
            self.assertEqual(0, deferred_frees.num_deferred(world))

    def test_update(self):
        """
        Test for :meth:`mpi_array.globale.gndarray.update`, 1D and 2D shaped data
        with 1D distribution.
        """

        halo = 4
        for lshape in ((100,), (10, 20), ):
            gshape = (_mpi.COMM_WORLD.size * lshape[0],) + lshape[1:]
            cand_lt_process = \
                create_distribution(
                    shape=gshape,
                    distrib_type=DT_SLAB,
                    axis=0,
                    locale_type=LT_PROCESS,
                    halo=halo
                )

            gshape = (cand_lt_process.locale_comms.num_locales * lshape[0],) + lshape[1:]
            if len(lshape) > 1:
                lshape = (lshape[0],) + (cand_lt_process.locale_comms.num_locales * lshape[1],)

            halo = 4
            cand_lt_node = \
                create_distribution(
                    shape=gshape,
                    distrib_type=DT_SLAB,
                    axis=0,
                    locale_type=LT_NODE,
                    halo=halo
                )

            cand_list = [cand_lt_process, cand_lt_node]

            for cand in cand_list:
                with _globale_creation.empty(comms_and_distrib=cand, dtype="int32") as gary:
                    gary.rank_logger.debug("gary.shape=%s", gary.shape)
                    gary.rank_logger.debug(
                        "gary.locale_comms.num_locales=%s",
                        gary.locale_comms.num_locales
                    )
                    gary.rank_logger.debug(
                        "gary.locale_comms.dims=%s",
                        gary.locale_comms.dims
                    )

                    self.assertEqual(_np.dtype("int32"), gary.dtype)

                    if gary.locale_comms.have_valid_inter_locale_comm:
                        cart_rank_val = gary.locale_comms.cart_comm.rank + 1
                        gary.lndarray_proxy.view_h[...] = 0
                        gary.lndarray_proxy.view_n[...] = cart_rank_val

                        if gary.locale_comms.cart_comm.size > 1:
                            if gary.locale_comms.cart_comm.rank == 0:
                                self.assertTrue(_np.all(gary.lndarray_proxy[-halo:] == 0))
                            elif (
                                gary.locale_comms.inter_locale_comm.rank
                                ==
                                (gary.locale_comms.inter_locale_comm.size - 1)
                            ):
                                self.assertTrue(_np.all(gary.lndarray_proxy[0:halo] == 0))
                            else:
                                self.assertTrue(_np.all(gary.lndarray_proxy[0:halo] == 0))
                                self.assertTrue(_np.all(gary.lndarray_proxy[-halo:] == 0))

                    gary.update()

                    if gary.locale_comms.have_valid_inter_locale_comm:

                        self.assertTrue(_np.all(gary.lndarray_proxy.view_n[...] == cart_rank_val))

                        if gary.locale_comms.cart_comm.size > 1:
                            if gary.locale_comms.cart_comm.rank == 0:
                                self.assertTrue(
                                    _np.all(gary.lndarray_proxy[-halo:] == (cart_rank_val + 1))
                                )
                            elif (
                                gary.locale_comms.cart_comm.rank
                                ==
                                (gary.locale_comms.cart_comm.size - 1)
                            ):
                                self.assertTrue(
                                    _np.all(gary.lndarray_proxy[0:halo] == (cart_rank_val - 1))
                                )
                            else:
                                self.assertTrue(
                                    _np.all(
                                        gary.lndarray_proxy[0:halo]
                                        ==
                                        (cart_rank_val - 1)
                                    )
                                )
                                self.assertTrue(
                                    _np.all(
                                        gary.lndarray_proxy[-halo:]
                                        ==
                                        (cart_rank_val + 1)
                                    )
                                )
                    gary.locale_comms.intra_locale_comm.barrier()

    def test_update_block(self):
        """
        Test for :meth:`mpi_array.globale.gndarray.update`, block 2D distribution.
        """

        halo = (2, 0, 4)
        lshape = (10, 12, 8)
        shape_factor = max([1, int(_np.floor(_np.power(_mpi.COMM_WORLD.size, 1.0 / 3.0)))])
        gshape = \
            (
                shape_factor * lshape[0],
                shape_factor * lshape[1],
                shape_factor * lshape[2],
            )
        cand_lt_process = \
            create_distribution(
                shape=gshape,
                distrib_type=DT_BLOCK,
                locale_type=LT_PROCESS,
                halo=halo
            )
        with _globale_creation.zeros(comms_and_distrib=cand_lt_process, dtype="int32") as gary:
            if gary.locale_comms.have_valid_inter_locale_comm:
                inter_locale_rank_val = gary.locale_comms.inter_locale_comm.rank + 1
                gary.lndarray_proxy.view_n[...] = inter_locale_rank_val
            gary.locale_comms.peer_comm.barrier()

            gary.update()

            LO = gary.lndarray_proxy.LO
            HI = gary.lndarray_proxy.HI
            lhalo = gary.lndarray_proxy.locale_extent.halo
            for axis in range(gary.ndim):
                for dir in [LO, HI]:
                    halo_slab = gary.lndarray_proxy.locale_extent.halo_slab_extent(axis, dir)
                    halo_slab_num_elems = _np.prod(halo_slab.shape)
                    self.assertTrue((lhalo[axis, dir] == 0) or (halo_slab_num_elems > 0))
                    halo_slab = gary.lndarray_proxy.locale_extent.globale_to_locale_extent_h(
                        halo_slab)
                    self.assertTrue(
                        _np.all(
                            _np.logical_and(
                                gary.lndarray_proxy[halo_slab.to_slice()] != inter_locale_rank_val,
                                gary.lndarray_proxy[halo_slab.to_slice()] != 0
                            )
                        )
                    )

    def test_update_fetches_each_halo_once(self):
        """
        Test for :meth:`mpi_array.globale.gndarray.update` with block distributions
        over 2 and 3 dimensions. The halo elements (including those of the corners) must
        equal the elements of the neighbouring locales, and each halo slab is fetched
        with one RMA :samp:`Get`. The update of each axis used to fetch the halos of
        every axis.
        """

        class CountingWin(object):

            def __init__(self, win):
                self.win = win
                self.num_gets = 0

            @property
            def group(self):
                return self.win.group

            def Fence(self, *args, **kwargs):
                return self.win.Fence(*args, **kwargs)

            def Get(self, *args, **kwargs):
                self.num_gets += 1
                return self.win.Get(*args, **kwargs)

        halo = 2
        for ndim in (2, 3):
            # Each axis has at most size tiles, so tiles have at least halo elements.
            gshape = (max(12, halo * _mpi.COMM_WORLD.size),) * ndim
            npy_ary = _np.arange(_np.prod(gshape), dtype="int64").reshape(gshape)
            with \
                    _globale_creation.zeros(
                        gshape,
                        dtype="int64",
                        distrib_type=DT_BLOCK,
                        locale_type=LT_PROCESS,
                        halo=halo
                    ) as gary:
                extent = gary.lndarray_proxy.locale_extent
                slice_n = tuple(slice(extent.start_n[a], extent.stop_n[a]) for a in range(ndim))
                slice_h = tuple(slice(extent.start_h[a], extent.stop_h[a]) for a in range(ndim))
                gary.fill_h(-1)
                gary.lndarray_proxy.view_n[...] = npy_ary[slice_n]
                counting_win = CountingWin(gary.halo_updater._inter_locale_win)
                gary.halo_updater._inter_locale_win = counting_win

                gary.update()

                # The tiles are at least as big as the halo, so each halo slab
                # is a part of one neighbouring tile.
                num_halo_slabs = int(_np.sum(extent.halo > 0))
                is_ok = \
                    (
                        (min(extent.shape_n) >= halo)
                        and
                        _np.all(gary.lndarray_proxy.view_h == npy_ary[slice_h])
                        and
                        (counting_win.num_gets == num_halo_slabs)
                    )
                gary.rank_logger.debug(
                    "num_gets=%s, num_halo_slabs=%s", counting_win.num_gets, num_halo_slabs
                )
                self.assertTrue(gary.locale_comms.peer_comm.allreduce(is_ok, op=_mpi.LAND))

    def test_halo_updates_of_locale(self):
        """
        :obj:`mpi_array.globale.PerAxisRmaHaloUpdater` calculates the halo updates of its own
        locale, they are the updates :obj:`mpi_array.update.MpiHalosUpdate` calculates from
        the extents of all locales, and the extents of the other locales are not created.
        The axes with halo updates come from the distribution, so that all locales agree
        on them: they include every axis for which a locale has updates. The updates
        of every locale were calculated, the neighbours of each found in a map of all
        the extents.
        """
        from .distribution import BlockPartition
        from .update import MpiHalosUpdate

        LO = _globale.PerAxisRmaHaloUpdater.LO
        HI = _globale.PerAxisRmaHaloUpdater.HI

        def create_block_partition(dims, halo):
            num_locales = int(_np.prod(dims))
            return \
                BlockPartition(
                    tuple(6 * d for d in dims),
                    dims,
                    _np.arange(num_locales).reshape(dims),
                    halo=halo,
                    inter_locale_rank_to_peer_rank=_np.arange(num_locales)
                )

        def describe(updates):
            return \
                [
                    (
                        int(u.src_extent.cart_rank),
                        tuple(u.update_extent.start.tolist()),
                        tuple(u.update_extent.stop.tolist())
                    )
                    for u in updates
                ]

        for dims, halo in (((5, 5, 5), 2), ((5, 1, 5), ((1, 0), (2, 2), (0, 3))), ((1, 1, 1), 1)):
            num_locales = int(_np.prod(dims))
            reference_distrib = create_block_partition(dims, halo)
            references = \
                [MpiHalosUpdate(r, reference_distrib.locale_extents) for r in range(num_locales)]
            reference_have_axis_updates = \
                [
                    any(
                        (len(u.updates_per_axis[a][LO]) + len(u.updates_per_axis[a][HI])) > 0
                        for u in references
                    )
                    for a in range(3)
                ]
            for inter_locale_rank in (0, num_locales // 2, num_locales - 1):
                distrib = create_block_partition(dims, halo)
                halos_update, have_axis_updates = \
                    _globale.PerAxisRmaHaloUpdater(
                        distrib,
                        _np.dtype("float64"),
                        "C",
                        None,
                        None,
                        inter_locale_rank
                    ).calc_halo_updates()
                self.assertTrue(distrib._locale_extents is None)
                self.assertSequenceEqual(
                    [bool(d > 1) and _np.any(distrib.halo[a] > 0) for a, d in enumerate(dims)],
                    have_axis_updates.tolist()
                )
                for a in range(3):
                    self.assertTrue(have_axis_updates[a] or (not reference_have_axis_updates[a]))
                    if not have_axis_updates[a]:
                        self.assertTrue(
                            (halos_update is None) or (halos_update.updates_per_axis[a] is None)
                        )
                    else:
                        for dir in (LO, HI):
                            self.assertSequenceEqual(
                                describe(references[inter_locale_rank].updates_per_axis[a][dir]),
                                describe(halos_update.updates_per_axis[a][dir])
                            )
                self.assertEqual(not _np.any(have_axis_updates), halos_update is None)

    def test_update_of_cloned_and_single_locale_arrays(self):
        """
        :meth:`mpi_array.globale.gndarray.update` of cloned and single locale arrays with
        a halo does nothing, their locale extents have no halo (the whole array, or nothing).
        It used to raise :obj:`AttributeError` with more than one locale.
        """
        for distrib_type in (DT_CLONED, DT_SINGLE_LOCALE):
            for locale_type in (LT_PROCESS, LT_NODE):
                with \
                        _globale_creation.ones(
                            (10, 4),
                            distrib_type=distrib_type,
                            locale_type=locale_type,
                            halo=1
                        ) as gary:
                    gary.update()
                    self.assertTrue(
                        gary.locale_comms.peer_comm.allreduce(
                            bool(_np.all(gary.lndarray_proxy.view_h == 1)),
                            op=_mpi.LAND
                        )
                    )

    def test_update_waits_for_the_tiles(self):
        """
        :meth:`mpi_array.globale.gndarray.update` waits until every process has written its
        tile, also with a single locale. The halo of each tile then holds the elements of
        the neighbouring tiles. With one locale, it used to return at once: a process could
        read the halo of its tile before a neighbour had written it.
        """
        size = _mpi.COMM_WORLD.size
        for locale_type in (LT_NODE, LT_PROCESS):
            with \
                    _globale_creation.zeros(
                        (8 * size, 8 * size),
                        dtype="int32",
                        distrib_type=DT_BLOCK,
                        locale_type=locale_type,
                        halo=1
                    ) as gary:
                peer_comm = gary.locale_comms.peer_comm
                # The last process writes its tile late, its neighbours must wait for it.
                if peer_comm.rank == (peer_comm.size - 1):
                    _time.sleep(0.25)
                gary.rank_view_n[...] = 1
                gary.update()
                is_ok = bool(_np.all(gary.rank_view_h == 1))
                self.assertTrue(peer_comm.allreduce(is_ok, op=_mpi.LAND))

    def test_rank_globale_slices(self):
        """
        :attr:`mpi_array.globale.gndarray.rank_globale_slice_n` and
        :attr:`mpi_array.globale.gndarray.rank_globale_slice_h` are the globale indices
        of the elements of the views of the tile of a process (those of the halo once
        it is updated). Also for locales without elements, whose views have the shape
        of their empty locale array, and for a 0-d array.
        """
        size = _mpi.COMM_WORLD.size
        both = (LT_NODE, LT_PROCESS)
        cases = \
            [
                ((10 * size, 7), dict(distrib_type=DT_BLOCK, halo=1), both),
                # More locales than rows: locales without elements.
                ((2, 9), dict(distrib_type=DT_BLOCK, dims=(0, 1), halo=2), both),
                ((3, 4 * size, 4), dict(distrib_type=DT_SLAB, axis=1, halo=(0, 1, 2)), both),
                ((6, 8), dict(distrib_type=DT_CLONED, halo=1), both),
                ((6, 8), dict(distrib_type=DT_SINGLE_LOCALE, halo=1), both),
                ((), dict(distrib_type=DT_CLONED), both),
            ]
        if (size % 2) == 0:
            # Locales without elements, with a halo along axis 1: empty locale arrays of
            # shape (0, n) with n > 0.
            cases.append(
                ((1, 4 * size), dict(distrib_type=DT_BLOCK, dims=(2, size // 2), halo=1),
                 (LT_PROCESS,))
            )
        for shape, kwargs, locale_types in cases:
            npy_ary = _np.arange(int(_np.prod(shape)), dtype="int64").reshape(shape)
            for locale_type in locale_types:
                with _globale_creation.array(npy_ary, locale_type=locale_type, **kwargs) as gary:
                    gary.update()
                    slice_n = gary.rank_globale_slice_n
                    slice_h = gary.rank_globale_slice_h
                    is_ok = \
                        (
                            (len(slice_n) == len(shape))
                            and
                            (len(slice_h) == len(shape))
                            and
                            all(
                                (type(s.start) is int) and (type(s.stop) is int)
                                for s in slice_n + slice_h
                            )
                            and
                            _np.array_equal(gary.rank_view_n, npy_ary[slice_n])
                            and
                            _np.array_equal(gary.rank_view_h, npy_ary[slice_h])
                        )
                    gary.rank_logger.debug(
                        "shape=%s, kwargs=%s, locale_type=%s: slice_n=%s, slice_h=%s, is_ok=%s",
                        shape, kwargs, locale_type, slice_n, slice_h, is_ok
                    )
                    self.assertTrue(gary.locale_comms.peer_comm.allreduce(is_ok, op=_mpi.LAND))

    def test_get_outside_of_array(self):
        """
        :meth:`mpi_array.globale.gndarray.locale_get` and
        :meth:`mpi_array.globale.gndarray.peer_rank_get` of a region which is not
        within the array raise :obj:`ValueError` on every process, before allocating
        memory. They used to raise :obj:`AttributeError`, only on the inter-locale
        processes for :samp:`locale_get` (the other processes of a locale waited).
        """
        size = _mpi.COMM_WORLD.size
        for locale_type in (LT_PROCESS, LT_NODE):
            with \
                    _globale_creation.ones(
                        (10 * size,), locale_type=locale_type, distrib_type=DT_BLOCK
                    ) as gary:
                gary.initialise_windows()
                gary.inter_locale_barrier()
                for get in (gary.locale_get, gary.peer_rank_get):
                    self.assertRaises(ValueError, get, (slice(5, 10 * size + 5),))
                    self.assertRaises(ValueError, get, start=(-1,), stop=(5,))
                # A view of the locale array or fetched (win_lndarray) memory.
                locale_ary = gary.locale_get((slice(0, 10 * size),))
                self.assertTrue(_np.all(locale_ary == 1))
                gary.inter_locale_barrier()
                gary.intra_locale_barrier()
                locale_ary.free()

    def test_view_keeps_array_alive(self):
        """
        A view of the locale memory of a gndarray keeps the array (which frees the memory)
        alive, e.g. a view of a temporary, :samp:`(a + 1).view_n`. The temporary used to be freed
        (:meth:`mpi_array.globale.gndarray.__del__`) as soon as the view was made, and reading
        the view read freed memory (which could segfault). The array is freed when the last
        view is released. Empty views and copies (of the array type) keep it alive too:
        the size of a view, and whether NumPy makes a view or a copy, can differ between
        processes, and so would the point where the array is (collectively) freed.
        """
        def locale_get_locale_extent(gary):
            extent = gary.lndarray_proxy.locale_extent
            return gary.locale_get(start=extent.start_n, stop=extent.stop_n)

        # (view function, whether the view excludes the halo)
        get_views = \
            (
                (lambda gary: gary.view_n, True),
                (lambda gary: gary.view_h, False),
                (lambda gary: gary.rank_view_n, True),
                (lambda gary: gary.rank_view_h, False),
                (lambda gary: gary.lndarray_proxy.view_n, True),
                (lambda gary: gary.lndarray_proxy.rank_view_partition_h, False),
                (lambda gary: gary.lndarray_proxy[...], False),
                (lambda gary: gary.view_n[1:], True),
                (lambda gary: gary.view_n[5:5], True),
                (lambda gary: gary.lndarray_proxy[5:5], True),
                (lambda gary: _np.asarray(gary.view_n), True),
                (locale_get_locale_extent, True),
            )
        size = _mpi.COMM_WORLD.size
        for locale_type in (LT_PROCESS, LT_NODE):
            with \
                    _globale_creation.ones(
                        (100 * size,), locale_type=locale_type, distrib_type=DT_BLOCK, halo=2
                    ) as gary:
                peer_comm = gary.locale_comms.peer_comm
                for get_view, is_no_halo_view in get_views:
                    tmp_gary = gary + 1
                    tmp_gary_ref = _weakref.ref(tmp_gary)
                    rma_window_buffer = tmp_gary.rma_window_buffer
                    view = get_view(tmp_gary)
                    del tmp_gary
                    is_alive = \
                        (
                            (tmp_gary_ref() is not None)
                            and
                            (rma_window_buffer.intra_locale_win != _mpi.WIN_NULL)
                        )
                    self.assertTrue(peer_comm.allreduce(is_alive, op=_mpi.LAND))
                    if is_no_halo_view:
                        self.assertTrue(peer_comm.allreduce(bool(_np.all(view == 2)), op=_mpi.LAND))
                    sub_view = view[...]
                    del view
                    self.assertTrue(tmp_gary_ref() is not None)
                    del sub_view
                    # The last view is released, the array is garbage collected (no reference
                    # cycle), and its windows are freed when all processes have released it.
                    self.assertTrue(tmp_gary_ref() is None)
                    _comms.deferred_frees.free_agreed(peer_comm)
                    self.assertEqual(_mpi.WIN_NULL, rma_window_buffer.intra_locale_win)

                # Copies of the array type keep the array alive too (whether NumPy
                # makes a view or a copy can depend on the layout of a process's tile).
                # NumPy copies (numpy.ndarray) don't.
                tmp_gary = gary + 1
                tmp_gary_ref = _weakref.ref(tmp_gary)
                view_n = tmp_gary.view_n
                copies = \
                    (
                        view_n.copy(),
                        view_n + 1,
                        view_n.astype("int32"),
                        tmp_gary.lndarray_proxy[[2, 3]],  # advanced indexing copies
                    )
                npy_copies = (_np.array(view_n), view_n.tolist())
                del tmp_gary, view_n
                self.assertTrue(tmp_gary_ref() is not None)
                self.assertTrue(_np.all(copies[0] == 2))
                self.assertTrue(_np.all(copies[1] == 3))
                self.assertTrue(_np.all(copies[2] == 2))
                self.assertTrue(_np.all(copies[3] == 2))
                del copies
                self.assertTrue(tmp_gary_ref() is None)
                self.assertTrue(_np.all(npy_copies[0] == 2))

    def test_view_lifetime_on_all_processes(self):
        """
        A view which is empty on some processes (and not on others) keeps the array
        alive on every process, the array is then freed (collectively) at the same point
        on all of them. Views of views used to keep it alive only when not empty. And
        arrays derived from a view keep it alive whether NumPy makes them views or copies,
        which depends on the layout of a process's tile.
        """
        size = _mpi.COMM_WORLD.size
        with \
                _globale_creation.ones(
                    (2 * size + 1,), locale_type=LT_NODE, distrib_type=DT_BLOCK
                ) as gary:
            tmp_gary = gary + 1
            tmp_gary_ref = _weakref.ref(tmp_gary)
            rma_window_buffer = tmp_gary.rma_window_buffer
            # Empty on the processes whose tile has fewer than 3 elements.
            view = tmp_gary.rank_view_n[2:]
            del tmp_gary
            is_alive = \
                (
                    (tmp_gary_ref() is not None)
                    and
                    (rma_window_buffer.intra_locale_win != _mpi.WIN_NULL)
                )
            self.assertTrue(gary.locale_comms.peer_comm.allreduce(is_alive, op=_mpi.LAND))
            del view
            self.assertTrue(tmp_gary_ref() is None)

        # The tiles of a 2-D locale array have different layouts: ravel (and reshape) make a
        # view of a contiguous tile, and a copy of a non-contiguous one.
        with _globale_creation.ones((3, 4), locale_type=LT_NODE, distrib_type=DT_BLOCK) as gary:
            for derive in (lambda ary: ary.ravel(), lambda ary: ary.reshape(-1)):
                tmp_gary = gary + 1
                tmp_gary_ref = _weakref.ref(tmp_gary)
                derived = derive(tmp_gary.rank_view_n)
                del tmp_gary
                is_alive = tmp_gary_ref() is not None
                self.assertTrue(gary.locale_comms.peer_comm.allreduce(is_alive, op=_mpi.LAND))
                del derived
                self.assertTrue(tmp_gary_ref() is None)

    def test_get_keeps_array_alive_on_all_processes(self):
        """
        :meth:`mpi_array.globale.gndarray.locale_get` and
        :meth:`mpi_array.globale.gndarray.peer_rank_get` return a view on the processes
        whose locale has the region and fetched memory on the others. Both keep the
        array alive, also through arrays made from them (e.g. :samp:`numpy.asarray`), so
        that it is (collectively) freed at the same point on every process. The fetched
        memory didn't keep it alive, then :samp:`numpy.asarray` of it didn't, and the free
        mismatched (a hang).
        """
        size = _mpi.COMM_WORLD.size
        conversions = \
            (
                lambda ary: ary,
                lambda ary: _np.asarray(ary),
                lambda ary: ary.view(_np.ndarray),
                lambda ary: ary[1:],
            )
        with \
                _globale_creation.ones(
                    (8 * size,), locale_type=LT_PROCESS, distrib_type=DT_BLOCK
                ) as gary:
            peer_comm = gary.locale_comms.peer_comm
            for get_name in ("locale_get", "peer_rank_get"):
                for convert in conversions:
                    tmp_gary = gary + 1
                    tmp_gary.initialise_windows()
                    tmp_gary.inter_locale_barrier()
                    tmp_gary_ref = _weakref.ref(tmp_gary)
                    # The region is local on the process of the first locale only.
                    locale_ary = getattr(tmp_gary, get_name)((slice(0, 4),))
                    converted = convert(locale_ary)
                    # Remote processes have finished fetching before the arrays are freed.
                    peer_comm.barrier()
                    is_ok = bool(_np.all(converted == 2))
                    locale_ary.free()
                    del locale_ary, tmp_gary
                    is_ok = is_ok and (tmp_gary_ref() is not None)
                    self.assertTrue(peer_comm.allreduce(is_ok, op=_mpi.LAND))
                    del converted
                    self.assertTrue(tmp_gary_ref() is None)

    def test_all(self):
        """
        Tests for :meth:`mpi_array.globale.gndarray.all`.
        """
        lshape = (10,)
        gshape = (_mpi.COMM_WORLD.size * lshape[0],)

        with \
                _globale_creation.zeros(
                    shape=gshape, locale_type=LT_PROCESS, dtype="int64"
                ) as gary0, \
                _globale_creation.ones(
                    shape=gshape, locale_type=LT_PROCESS, dtype="int64"
                ) \
                as gary1:

            self.assertFalse((gary0 == gary1).all())

    def do_test_peer_rank_get(self, locale_type=LT_PROCESS):
        """
        Test for :meth:`mpi_array.globale.gndarray.peer_rank_get`.
        """
        lshape = (11, 12)
        f = int(_np.ceil(_np.sqrt(_mpi.COMM_WORLD.size)))
        gshape = (f * lshape[0] + 1, f * lshape[1] + 3)

        npy_ary = _np.random.uniform(low=1.5, high=2.9, size=gshape)
        with \
                _globale_creation.asarray(npy_ary, distrib_type=DT_BLOCK, locale_type=locale_type) \
                as gnd_ary:

            # Wait for all procs to finish copying.
            gnd_ary.initialise_windows()
            gnd_ary.locale_comms.peer_comm.barrier()

            num_locales = gnd_ary.distribution.num_locales

            fetch_extent = \
                gnd_ary.distribution.locale_extents[_np.random.randint(low=0, high=num_locales)]

            fetch_portion_start = \
                (fetch_extent.start_n + fetch_extent.stop_n) // 2 - fetch_extent.shape_n // 4
            fetch_portion_stop = fetch_portion_start + fetch_extent.shape_n // 2
            fetch_portion_extent = _IndexingExtent(
                start=fetch_portion_start, stop=fetch_portion_stop)
            fetch_portion_slice = fetch_portion_extent.to_slice()

            gnd_ary.rank_logger.debug("fetch_portion_extent=%s", fetch_portion_extent)
            fetch_ary = gnd_ary.peer_rank_get(slice=fetch_portion_slice)

            self.assertTrue(
                _np.all(fetch_ary == npy_ary[fetch_portion_slice])
            )
            # Wait for all procs to finish fetching.
            gnd_ary.locale_comms.peer_comm.barrier()

    def test_peer_rank_get_locale_type_process(self):
        """
        Test for :meth:`mpi_array.globale.gndarray.peer_rank_get`.
        """
        locale_type = LT_PROCESS
        self.do_test_peer_rank_get(locale_type=locale_type)

    def test_peer_rank_get_locale_type_node(self):
        """
        Test for :meth:`mpi_array.globale.gndarray.peer_rank_get`.
        """
        locale_type = LT_NODE
        self.do_test_peer_rank_get(locale_type=locale_type)

    def do_test_copyto_same_locale_types(
        self,
        halo=0,
        dst_dtype="int32",
        src_dtype="int32",
        locale_type=LT_PROCESS
    ):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        if (_mpi.COMM_WORLD.size > 128) and (locale_type == LT_PROCESS):
            # Skip testing for LT_PROCESS when have large number of processes, slow...
            return
        lshape = (16, 16)
        gshape = (_mpi.COMM_WORLD.size * lshape[0], _mpi.COMM_WORLD.size * lshape[1])
        cand_slab_ax0 = \
            create_distribution(
                shape=gshape,
                distrib_type=DT_SLAB,
                axis=0,
                locale_type=locale_type,
                halo=halo
            )

        cand_slb_ax1 = \
            create_distribution(
                shape=gshape,
                distrib_type=DT_SLAB,
                axis=1,
                locale_type=locale_type,
                halo=halo
            )

        with \
                _globale_creation.zeros(comms_and_distrib=cand_slab_ax0, dtype=src_dtype) \
                as gary_slb_ax0, \
                _globale_creation.zeros(comms_and_distrib=cand_slb_ax1, dtype=dst_dtype) \
                as gary_slb_ax1:

            rank_val = gary_slb_ax0.comms_and_distrib.this_locale.inter_locale_rank + 1
            gary_slb_ax0.rank_view_n[...] = rank_val

            self.assertTrue(_np.all(gary_slb_ax1.lndarray_proxy.lndarray[...] == 0))

            if gary_slb_ax0.locale_comms.num_locales <= 1:
                self.assertSequenceEqual(
                    gary_slb_ax0.lndarray_proxy.shape, gary_slb_ax1.lndarray_proxy.shape
                )
            else:
                self.assertTrue(
                    _np.any(
                        _np.array(gary_slb_ax0.lndarray_proxy.shape)
                        !=
                        gary_slb_ax1.lndarray_proxy.shape
                    )
                )

            _globale.copyto(gary_slb_ax1, gary_slb_ax0)
            with _globale_creation.zeros_like(gary_slb_ax0) as gary_slb_ax0_0:
                _globale.copyto(gary_slb_ax0_0, gary_slb_ax1)

                gary_slb_ax0.locale_comms.rank_logger.info(
                    "num diffs = %s",
                    _np.sum(
                        gary_slb_ax0.rank_view_n[...] != gary_slb_ax0_0.rank_view_n[...],
                        dtype="int64"
                    )
                )
                self.assertTrue(
                    _np.all(gary_slb_ax0.rank_view_n[...] == gary_slb_ax0_0.rank_view_n[...])
                )
        with \
            _globale_creation.zeros(comms_and_distrib=cand_slab_ax0, dtype=src_dtype)\
            as gary_slb_ax0, \
            _globale_creation.zeros(comms_and_distrib=cand_slb_ax1, dtype=dst_dtype) \
            as gary_slb_ax1: \

            rank_val = gary_slb_ax1.comms_and_distrib.this_locale.inter_locale_rank + 1
            gary_slb_ax1.rank_view_n[...] = rank_val

            _globale.copyto(gary_slb_ax0, gary_slb_ax1)
            with _globale_creation.zeros_like(gary_slb_ax1) as gary_slb_ax1_1:
                _globale.copyto(gary_slb_ax1_1, gary_slb_ax0)

                gary_slb_ax1.locale_comms.rank_logger.info(
                    "num diffs = %s",
                    _np.sum(
                        gary_slb_ax1.rank_view_n[...] != gary_slb_ax1_1.rank_view_n[...],
                        dtype="int64"
                    )
                )
                self.assertTrue(
                    _np.all(gary_slb_ax1.rank_view_n[...] == gary_slb_ax1_1.rank_view_n[...])
                )

    def test_copyto_same_node_locale_types_no_halo_same_dtype(self):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        self.do_test_copyto_same_locale_types(halo=0, locale_type=LT_NODE)

    def test_copyto_same_node_locale_types_wt_halo_same_dtype(self):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        self.do_test_copyto_same_locale_types(halo=4, locale_type=LT_NODE)

    def test_copyto_same_process_locale_types_no_halo_same_dtype(self):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        self.do_test_copyto_same_locale_types(halo=0, locale_type=LT_PROCESS)

    def test_copyto_same_process_locale_types_wt_halo_same_dtype(self):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        self.do_test_copyto_same_locale_types(halo=4, locale_type=LT_PROCESS)

    def do_test_copyto_diff_locale_types(
        self,
        halo=0,
        node_slab_dtype="int32",
        proc_blok_dtype="int32"
    ):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        lshape = (16, 16)
        gshape = (_mpi.COMM_WORLD.size * lshape[0], _mpi.COMM_WORLD.size * lshape[1])

        cand_node_slab = \
            create_distribution(
                shape=gshape,
                distrib_type=DT_SLAB,
                axis=0,
                locale_type=LT_NODE,
                halo=halo
            )

        cand_proc_blok = \
            create_distribution(
                shape=gshape,
                distrib_type=DT_BLOCK,
                locale_type=LT_PROCESS,
                halo=halo
            )

        with \
                _globale_creation.zeros(comms_and_distrib=cand_node_slab, dtype=node_slab_dtype)\
                as gary_node_slab, \
                _globale_creation.zeros(comms_and_distrib=cand_proc_blok, dtype=proc_blok_dtype)\
                as gary_proc_blok:

            rank_val = gary_node_slab.comms_and_distrib.this_locale.inter_locale_rank + 1
            gary_node_slab.rank_view_n[...] = rank_val
            # gary_node_slab.update()

            _globale.copyto(gary_proc_blok, gary_node_slab, casting="unsafe")
            with _globale_creation.zeros_like(gary_node_slab) as gary_node_slab0:
                gary_proc_blok.rank_logger.debug('*' * 60)
                _globale.copyto(gary_node_slab0, gary_proc_blok, casting="unsafe")

                # gary_node_slab0.update()

                diff_msk = gary_node_slab.view_n[...] != gary_node_slab0.view_n[...]
                num_diffs = int(_np.sum(diff_msk, dtype="int64"))
                if num_diffs > 0:
                    max_elem_at_diffs = _np.max(gary_node_slab0.view_n[diff_msk])
                    min_elem_at_diffs = _np.min(gary_node_slab0.view_n[diff_msk])
                else:
                    max_elem_at_diffs = None
                    min_elem_at_diffs = None
                gary_proc_blok.locale_comms.rank_logger.info(
                    "num diffs = %s", (num_diffs,)
                )
                self.assertEqual(
                    0,
                    num_diffs,
                    msg=(
                        (
                            "gary_node_slab.view_n[...] != gary_node_slab0.view_n[...], "
                            +
                            "num different elements = %s, gary_node_slab.view_n[...].shape=%s"
                            +
                            ", min_elem_at_diffs=%s, max_elem_at_diffs=%s"
                        )
                        %
                        (
                            num_diffs,
                            gary_node_slab.view_n[...].shape,
                            min_elem_at_diffs,
                            max_elem_at_diffs
                        )
                    )
                )

        # Try in copyto in opposite order
        with \
                _globale_creation.zeros(comms_and_distrib=cand_node_slab, dtype=node_slab_dtype)\
                as gary_node_slab, \
                _globale_creation.zeros(comms_and_distrib=cand_proc_blok, dtype=proc_blok_dtype)\
                as gary_proc_blok:

            rank_val = gary_proc_blok.comms_and_distrib.this_locale.inter_locale_rank + 1
            gary_proc_blok.rank_view_n[...] = rank_val
            # gary_proc_blok.update()

            _globale.copyto(gary_node_slab, gary_proc_blok, casting="unsafe")

            with _globale_creation.zeros_like(gary_proc_blok) as gary_proc_blok0:
                _globale.copyto(gary_proc_blok0, gary_node_slab, casting="unsafe")

                # gary_proc_blok0.update()

                diff_msk = gary_proc_blok.view_n[...] != gary_proc_blok0.view_n[...]
                num_diffs = int(_np.sum(diff_msk, dtype="int64"))
                if num_diffs > 0:
                    max_elem_at_diffs = _np.max(gary_proc_blok0.view_n[diff_msk])
                    min_elem_at_diffs = _np.min(gary_proc_blok0.view_n[diff_msk])
                else:
                    max_elem_at_diffs = None
                    min_elem_at_diffs = None
                gary_proc_blok.locale_comms.rank_logger.info(
                    "num diffs = %s", num_diffs
                )
                self.assertEqual(
                    0,
                    num_diffs,
                    msg=(
                        (
                            "gary_proc_blok.view_n[...] != gary_proc_blok0.view_n[...], "
                            +
                            "num different elements = %s, gary_proc_blok.view_n[...].shape=%s"
                            +
                            ", min_elem_at_diffs=%s, max_elem_at_diffs=%s"
                        )
                        %
                        (
                            num_diffs,
                            gary_proc_blok.view_n[...].shape,
                            min_elem_at_diffs, max_elem_at_diffs
                        )
                    )
                )

                self.assertTrue(
                    _np.all(gary_proc_blok.rank_view_n[...] == gary_proc_blok0.rank_view_n[...])
                )

    def test_copyto_diff_locale_types_no_halo_same_dtype(self):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        self.do_test_copyto_diff_locale_types(
            halo=0,
            node_slab_dtype="int32",
            proc_blok_dtype="int32"
        )

    def test_copyto_diff_locale_types_wt_halo_same_dtype(self):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        self.do_test_copyto_diff_locale_types(
            halo=4,
            node_slab_dtype="int32",
            proc_blok_dtype="int32"
        )

    def test_copyto_diff_locale_types_no_halo_diff_dtype(self):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        self.do_test_copyto_diff_locale_types(
            halo=0,
            node_slab_dtype="uint16",
            proc_blok_dtype="int64"
        )

    def test_copyto_diff_locale_types_wt_halo_diff_dtype(self):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        self.do_test_copyto_diff_locale_types(
            halo=8,
            node_slab_dtype="float32",
            proc_blok_dtype="uint64"
        )

    def test_copyto_arg_check(self):
        """
        Tests for :func:`mpi_array.globale.copyto`.
        """
        with _globale_creation.zeros(shape=(10, 10, 10), dtype="uint64") as gary:

            self.assertRaises(ValueError, _globale.copyto, gary, [1, ])
            self.assertRaises(ValueError, _globale.copyto, [1, ], gary)
            self.assertRaises(ValueError, _globale.copyto, [1, ], [1, ])

    def test_copyto_synchronises_twice(self):
        """
        :func:`mpi_array.globale.copyto` synchronises the processes twice (barriers),
        before the source is read and after the destination is written, and copies
        the elements. It used to synchronise three times, also between the copies
        within locales and the fetches from other locales.
        """
        updater_type = _globale.RmaRedistributeUpdater
        barrier = updater_type.barrier
        num_barriers = []

        def counting_barrier(updater, *args):
            num_barriers.append(1)
            return barrier(updater, *args)

        shape = (8 * _mpi.COMM_WORLD.size, 8)
        for locale_type in (LT_PROCESS, LT_NODE):
            with \
                    _globale_creation.empty(shape, locale_type=locale_type, dims=(0, 1)) \
                    as dst, \
                    _globale_creation.empty(shape, locale_type=locale_type, dims=(1, 0)) \
                    as src:
                src.rank_view_n[...] = src.this_locale.inter_locale_rank + 1
                src.intra_locale_barrier()
                del num_barriers[:]
                updater_type.barrier = counting_barrier
                try:
                    _globale.copyto(dst, src)
                finally:
                    updater_type.barrier = barrier
                self.assertEqual(2, len(num_barriers))
                expected = _np.zeros(shape)
                for extent in src.distribution.locale_extents:
                    expected[extent.to_slice_n()] = extent.inter_locale_rank + 1
                self.assertTrue(
                    dst.locale_comms.peer_comm.allreduce(
                        bool(
                            _np.all(
                                dst.view_n
                                ==
                                expected[dst.lndarray_proxy.locale_extent.to_slice_n()]
                            )
                        ),
                        op=_mpi.LAND
                    )
                )

    def test_copyto_fetches_from_each_target_in_turn(self):
        """
        :func:`mpi_array.globale.copyto` fetches the elements of each remote source locale
        in a passive target epoch of its own (a shared lock, :samp:`Get` and the unlock),
        without getting the group of the window.
        """
        class RecordingWin(object):

            def __init__(self, win):
                self.win = win
                self.calls = []

            def __getattr__(self, name):
                attr = getattr(self.win, name)
                if callable(attr):
                    def recorded(*args, **kwargs):
                        target_index = 1 if name in ("Get", "Rget") else 0
                        self.calls.append((name,) + tuple(args[target_index:target_index + 1]))
                        return attr(*args, **kwargs)
                    return recorded
                self.calls.append((name,))
                return attr

        executor_type = _globale._RmaUpdateExecutor
        wins = []

        class RecordingExecutor(executor_type):

            def __init__(self, inter_win, *args, **kwargs):
                if (inter_win is not None) and (inter_win != _mpi.WIN_NULL):
                    inter_win = RecordingWin(inter_win)
                    wins.append(inter_win)
                executor_type.__init__(self, inter_win, *args, **kwargs)

        size = _mpi.COMM_WORLD.size
        shape = (4 * size, 4 * size)
        for dtype in ("float64", "int32"):
            with \
                    _globale_creation.zeros(shape, locale_type=LT_PROCESS, dims=(0, 1)) as dst, \
                    _globale_creation.empty(
                        shape,
                        dtype=dtype,
                        locale_type=LT_PROCESS,
                        dims=(1, 0)
                    ) as src:
                src.rank_view_n[...] = src.this_locale.inter_locale_rank + 1
                del wins[:]
                _globale._RmaUpdateExecutor = RecordingExecutor
                try:
                    _globale.copyto(dst, src)
                finally:
                    _globale._RmaUpdateExecutor = executor_type
                expected = _np.zeros(shape)
                for extent in src.distribution.locale_extents:
                    expected[extent.to_slice_n()] = extent.inter_locale_rank + 1
                is_ok = \
                    _np.all(
                        dst.view_n == expected[dst.lndarray_proxy.locale_extent.to_slice_n()]
                    )
                calls = sum((win.calls for win in wins), [])
                # Every process fetches from each of the other processes (locales), in turn.
                targets = [call[1] for call in calls[0::3]]
                expected_calls = \
                    sum(
                        (
                            [("Lock", target), ("Get", target), ("Unlock", target)]
                            for target in targets
                        ),
                        []
                    )
                rank = dst.locale_comms.peer_comm.rank
                is_ok = \
                    is_ok \
                    and \
                    (calls == expected_calls) \
                    and \
                    (sorted(targets) == [r for r in range(size) if r != rank])
                self.assertTrue(
                    dst.locale_comms.peer_comm.allreduce(bool(is_ok), op=_mpi.LAND)
                )

    def test_copyto_shares_work_within_locales(self):
        """
        The processes of a locale share the work of :func:`mpi_array.globale.copyto`:
        the regions fetched from the remote locales, and the regions copied from the source
        locale they are processes of, are split into pieces of at least 64 KiB, which are dealt
        to the processes in turn (small regions are not split). One process of each locale
        did all of it.
        """
        world = _mpi.COMM_WORLD
        # Locales of two processes (one for the last locale of an odd number of processes).
        intra_locale_comm = world.Split(world.rank // 2, world.rank)
        num_locales = (world.size + 1) // 2
        kwargs = dict(peer_comm=world, intra_locale_comm=intra_locale_comm)
        # Each locale gets a region from each source locale: 256 x 256 elements (512 KiB,
        # split), or 8 x 8 elements (not split).
        for n, is_split in ((256, True), (8, False)):
            shape = (n * num_locales, n * num_locales)
            for dtype in ("float64", "int32"):
                with \
                        _globale_creation.zeros(shape, dims=(0, 1), **kwargs) as dst, \
                        _globale_creation.empty(shape, dtype=dtype, dims=(1, 0), **kwargs) as src:
                    if src.rank_view_n.size > 0:
                        src.rank_view_n[...] = src.this_locale.inter_locale_rank + 1
                    updater = dst.calculate_copyfrom_updates(src)
                    updates = updater.updates
                    updater.do_update()

                    # The expected elements of this locale (not of the globale array, which
                    # grows with the square of the number of locales).
                    locale_extent = dst.lndarray_proxy.locale_extent
                    start, stop = locale_extent.start_n, locale_extent.stop_n
                    expected = _np.zeros(tuple(stop - start))
                    for extent in src.distribution.locale_extents:
                        lo = _np.maximum(extent.start_n, start)
                        hi = _np.minimum(extent.stop_n, stop)
                        if _np.all(hi > lo):
                            expected[tuple(slice(a, b) for a, b in zip(lo - start, hi - start))] = \
                                extent.inter_locale_rank + 1
                    is_ok = _np.all(dst.view_n == expected)

                    def num_elements(updates):
                        return sum(int(_np.prod(u.dst_update_extent.shape)) for u in updates)

                    counts = \
                        intra_locale_comm.allgather(
                            (
                                num_elements(updates.cpy2_updates),
                                num_elements(updates.rget_updates),
                                len(updates.cpy2_updates),
                                len(updates.rget_updates)
                            )
                        )
                    is_ok = \
                        is_ok \
                        and \
                        (sum(c[0] + c[1] for c in counts) == locale_extent.size_n)
                    if is_split:
                        for count in counts:
                            is_ok = is_ok and (count[0] > 0)
                            if dst.num_locales > 1:
                                is_ok = is_ok and (count[1] > 0)
                    else:
                        # The regions are dealt whole, one from each source locale.
                        is_ok = \
                            is_ok \
                            and \
                            (sum(c[2] for c in counts) == 1) \
                            and \
                            (sum(c[3] for c in counts) == (dst.num_locales - 1))
                    self.assertTrue(world.allreduce(bool(is_ok), op=_mpi.LAND))
        intra_locale_comm.Free()

    def test_copyto_destination_not_in_source(self):
        """
        :func:`mpi_array.globale.copyto` to an array with elements which are not in
        the source array raises :obj:`ValueError` on every process, and copies nothing.
        Each process calculates the updates of its own locale, only the locales which have
        such elements find them.
        """
        size = _mpi.COMM_WORLD.size
        for locale_type in (LT_PROCESS, LT_NODE):
            with \
                    _globale_creation.zeros((10 * size + 5,), locale_type=locale_type) as dst, \
                    _globale_creation.ones((10 * size,), locale_type=locale_type) as src:
                with self.assertRaisesRegex(ValueError, "not in the source distribution"):
                    _globale.copyto(dst, src)
                self.assertTrue(
                    dst.locale_comms.peer_comm.allreduce(
                        bool(_np.all(dst.view_n == 0)),
                        op=_mpi.LAND
                    )
                )
                with _globale_creation.zeros_like(src) as dst:
                    _globale.copyto(dst, src)
                    self.assertTrue(
                        dst.locale_comms.peer_comm.allreduce(
                            bool(_np.all(dst.view_n == 1)),
                            op=_mpi.LAND
                        )
                    )

    def test_copyto_reuses_updates(self):
        """
        Repeated copies between arrays of the same distributions, element types and orders
        use the updates calculated for the first copy, they used to be calculated for every
        copy. Copies with another element type or casting calculate their own updates.
        """
        updater_type = _globale.RmaRedistributeUpdater
        calc_updates = updater_type.calc_updates
        num_calcs = []

        def counting_calc_updates(updater):
            num_calcs.append(1)
            return calc_updates(updater)

        shape = (8 * _mpi.COMM_WORLD.size, 8)
        for locale_type in (LT_PROCESS, LT_NODE):
            with \
                    _globale_creation.zeros(shape, locale_type=locale_type, dims=(0, 1)) \
                    as dst, \
                    _globale_creation.empty(shape, locale_type=locale_type, dims=(1, 0)) \
                    as src, \
                    _globale_creation.empty_like(src, dtype="int32") as int_src:
                del num_calcs[:]
                updater_type.calc_updates = counting_calc_updates
                try:
                    for value in (1, 2):
                        src.fill(value)
                        _globale.copyto(dst, src)
                        self.assertEqual(1, len(num_calcs))
                        self.assertTrue(
                            dst.locale_comms.peer_comm.allreduce(
                                bool(_np.all(dst.view_n == value)),
                                op=_mpi.LAND
                            )
                        )
                    with _globale_creation.empty_like(dst) as dst_like:
                        _globale.copyto(dst_like, src)
                    self.assertEqual(1, len(num_calcs))
                    int_src.fill(3)
                    for i in range(2):
                        _globale.copyto(dst, int_src)
                        self.assertEqual(2, len(num_calcs))
                    _globale.copyto(dst, src, casting="unsafe")
                    self.assertEqual(3, len(num_calcs))
                finally:
                    updater_type.calc_updates = calc_updates
                self.assertTrue(
                    dst.locale_comms.peer_comm.allreduce(
                        bool(_np.all(dst.view_n == 2)),
                        op=_mpi.LAND
                    )
                )

    def test_redistribute_updates_cache(self):
        """
        Tests for :obj:`mpi_array.globale.RedistributeUpdatesCache`, the least recently
        used entry is removed, the distributions are weakly referenced and their entries
        are removed when they are deleted.
        """
        class Distrib(object):
            pass

        cache = _globale.RedistributeUpdatesCache(max_size=2)
        d0, d1, d2 = Distrib(), Distrib(), Distrib()
        self.assertEqual("u01", cache.get(d0, d1, ("k",), lambda: "u01"))
        self.assertEqual("u01", cache.get(d0, d1, ("k",), lambda: "x"))
        self.assertEqual("u01k", cache.get(d0, d1, ("k", 1), lambda: "u01k"))
        self.assertEqual("u01", cache.get(d0, d1, ("k",), lambda: "x"))
        self.assertEqual("u02", cache.get(d0, d2, ("k",), lambda: "u02"))
        self.assertEqual(2, len(cache))
        self.assertEqual("y", cache.get(d0, d1, ("k", 1), lambda: "y"))
        self.assertEqual("u02", cache.get(d0, d2, ("k",), lambda: "x"))

        ref = _weakref.ref(d2)
        del d2
        self.assertTrue(ref() is None)
        self.assertEqual(1, len(cache))
        self.assertEqual("y", cache.get(d0, d1, ("k", 1), lambda: "x"))
        cache.clear()
        self.assertEqual(0, len(cache))


class CommLoggerTest(_unittest.TestCase):

    """
    :obj:`unittest.TestCase` for :obj:`mpi_array.globale.CommLogger`.
    """

    def test_construct(self):
        """
        The :obj:`mpi_array.globale.CommLogger` constructor arguments set the loggers,
        they used to be ignored.
        """
        rank_logger = _logging.get_rank_logger(self.id())
        root_logger = _logging.get_root_logger(self.id())
        comm_logger = _globale.CommLogger(rank_logger=rank_logger, root_logger=root_logger)
        self.assertTrue(comm_logger.rank_logger is rank_logger)
        self.assertTrue(comm_logger.root_logger is root_logger)
        comm_logger = _globale.CommLogger()
        self.assertTrue(comm_logger.rank_logger is None)
        self.assertTrue(comm_logger.root_logger is None)


class PackageTest(_unittest.TestCase):

    """
    :obj:`unittest.TestCase` for the names of the :mod:`mpi_array` package.
    """

    def test_names(self):
        """
        The :mod:`mpi_array` package has :func:`mpi_array.globale.copyto`, and its
        :samp:`__all__` lists the public functions, classes and ufuncs. It used to
        miss :samp:`copyto`, and to list the loop variable :samp:`s`, :samp:`absolute_import`
        and the sub-modules.
        """
        import mpi_array
        self.assertTrue(mpi_array.copyto is _globale.copyto)
        self.assertTrue(mpi_array.add is _np.add)
        for name in ("s", "absolute_import"):
            self.assertFalse(hasattr(mpi_array, name))
        for name in \
                (
                    "gndarray", "free_all", "copyto", "dtype", "empty", "empty_like", "zeros",
                    "zeros_like", "ones", "ones_like", "full", "full_like", "eye", "identity",
                    "array", "asarray", "asanyarray", "copy", "add", "multiply", "frexp"
                ):
            self.assertIn(name, mpi_array.__all__)
        for name in ("globale", "comms", "locale", "logging"):
            self.assertNotIn(name, mpi_array.__all__)
        self.assertEqual(len(set(mpi_array.__all__)), len(mpi_array.__all__))
        for name in mpi_array.__all__:
            self.assertTrue(hasattr(mpi_array, name), name)


_unittest.main(__name__)


__all__ = [s for s in dir() if not s.startswith('_')]
