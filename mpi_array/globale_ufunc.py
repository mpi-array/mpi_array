"""
=========================================
The :mod:`mpi_array.globale_ufunc` Module
=========================================

Defines :obj:`numpy.ufunc` functions for :obj:`mpi_array.globale.gndarray`.

Classes
=======

.. autosummary::
   :toctree: generated/

   GndarrayArrayUfuncExecutor - Creates :obj:`gndarray` outputs and forwards to `numpy.ufunc`.

Functions
=========

.. autosummary::
   :toctree: generated/

   get_dtype_and_ndim - Return :obj:`numpy.dtype` and :samp:`ndim` properties for an object.
   ufunc_result_type - Like :func:`numpy.result_type`.
   broadcast_shape - Calculates broadcast shape from sequence of shape arguments.
   shape_extend_dims - Prepend ones to 1D *shape* sequence to make it a specified dimension.
   gndarray_array_ufunc - The :samp:`__array_ufunc__` implementation of :obj:`gndarray`.
   get_extents - The locale and globale extents of a ufunc argument.
   calc_matching_locale_slices - The parts of the inputs for a locale of the output.
   calc_matching_peer_rank_slices - The parts of the inputs for a tile of the output.
   check_equivalent_inter_locale_comms - Checks the inter-locale communicators of arrays.
   convert_to_array_like - Converts the ufunc arguments which aren't arrays.
   is_python_scalar - Whether an object is a Python scalar.
   set_numpy_ufuncs_as_module_attr - Sets the NumPy ufuncs as attributes of a module.

Attributes
==========

.. autodata:: gndarray_ufunc_executor_factory

"""

from __future__ import absolute_import

import sys as _sys
import weakref as _weakref
import numpy as _np
from numpy.lib.array_utils import normalize_axis_tuple as _normalize_axis_tuple
import mpi4py.MPI as _mpi

from .license import license as _license, copyright as _copyright, version as _version
from . import logging as _logging  # noqa: E402,F401
from . import globale_creation as _globale_creation
from . import comms as _comms
from .comms import agree_on_error  # noqa: F401
from .locale import win_lndarray as _win_lndarray
from .distribution import ScalarLocaleExtent, ScalarGlobaleExtent, LocaleExtent, GlobaleExtent

__author__ = "Shane J. Latham"
__license__ = _license()
__copyright__ = _copyright()
__version__ = _version()


def get_dtype_and_ndim(array_like):
    """
    Returns :samp:`(dtype, ndim)` pair for the given :samp:`{array_like}` argument.
    If the :samp:`{array_like}` has *both* :samp:`"dtype"` and :samp:`"ndim"`
    attributes, then the return tuple is :samp:`({array_like}.dtype, {array_like}.ndim)`.
    Otherwise,
    returns :samp:`(numpy.asanyarray({array_like}).dtype, numpy.asanyarray({array_like}).ndim)`.

    :type array_like: castable to :obj:`numpy.ndarray`
    :param array_like: Returns dtype and ndim for this object.
    :rtype: two element :obj:`tuple`
    :return: The :obj:`numpy.dtype` and integer :samp:`ndim` properties for :samp:`{array_like}`.

    Example::

       >>> get_dtype_and_ndim(1.0)
       (dtype('float64'), 0)
       >>> get_dtype_and_ndim((1.0, 2.0, 3.0, 4.0))
       (dtype('float64'), 1)
       >>> get_dtype_and_ndim([(1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)])
       (dtype('float64'), 2)
    """
    dt, nd = None, None
    if not ((hasattr(array_like, "dtype") and hasattr(array_like, "ndim"))):
        array_like = _np.asanyarray(array_like)

    dt, nd = array_like.dtype, array_like.ndim

    return dt, nd


def is_python_scalar(obj):
    """
    Returns :samp:`True` if :samp:`{obj}` is a Python :obj:`bool`, :obj:`int`, :obj:`float`
    or :obj:`complex`. A :obj:`numpy.generic` scalar isn't a Python scalar.
    Under `NEP 50 <https://numpy.org/neps/nep-0050-scalar-promotion.html>`_
    these Python scalars are *weakly* typed in :obj:`numpy.ufunc` calls,
    e.g. :samp:`uint16_array + 1` stays :samp:`uint16`.

    :type obj: :obj:`object`
    :param obj: Object to check.
    :rtype: :obj:`bool`
    :return: :samp:`True` if :samp:`{obj}` is a Python scalar.

    Example::

       >>> import numpy as np
       >>> is_python_scalar(2), is_python_scalar(2.0), is_python_scalar(np.float64(2.0))
       (True, True, False)
    """
    return isinstance(obj, (int, float, complex)) and not isinstance(obj, _np.generic)


def _output_dtype(output):
    """
    Returns the :obj:`numpy.dtype` of a ufunc output (:samp:`None` if :samp:`{output}` is None).
    """
    if output is None:
        return None
    return output.dtype if hasattr(output, "dtype") else _np.asarray(output).dtype


def ufunc_result_type(
    ufunc_types,
    inputs,
    outputs=None,
    casting="safe",
    input_match_casting="safe",
    signature=None
):
    """
    Attempts to calculate the result type from given ufunc :samp:`{inputs}`
    and ufunc types (:attr:`numpy.ufunc.types`).
    Like :obj:`numpy.result_type`, but
    handles :obj:`mpi_array.globale.gndarray` in the :samp:`{inputs}`
    and handles multiple :samp:`{outputs}` cases.

    Python scalars in :samp:`{inputs}` are treated as weakly typed
    (`NEP 50 <https://numpy.org/neps/nep-0050-scalar-promotion.html>`_),
    the result types never depend on scalar values.

    :type ufunc_types: :obj:`numpy.ufunc` or sequence of `str`
    :param ufunc_types: Either the :obj:`numpy.ufunc` itself, or its
       :attr:`numpy.ufunc.types` attribute, such as
       :samp:`['??->?', 'bb->b', 'BB->B', 'hh->h', ..., 'mm->m', 'mM->M', 'OO->O']`.

       For a :obj:`numpy.ufunc`, the types come from a call of it on zero-size arrays.
       The arrays have the dtypes of the inputs and outputs, and the Python scalars are
       passed as they are. So NumPy computes the types and raises its exceptions, such
       as :obj:`OverflowError` for an out-of-range :obj:`int`.

       For :attr:`numpy.ufunc.types`, the first loop matching the input types is chosen.
       A Python scalar input is matched as
       type :samp:`numpy.result_type(*other_input_dtypes, *python_scalars)`.

       This doesn't model the type resolution of particular ufuncs, such
       as :obj:`numpy.true_divide` giving :samp:`float64` for integer inputs. Pass
       the :obj:`numpy.ufunc` for that.
    :type inputs: sequence of :obj:`object`
    :param inputs: The inputs (e.g. :obj:`numpy.ndarray`, scalars
       or :obj:`mpi_array.globale.gndarray`) to a :obj:`numpy.ufunc` call.
    :type outputs: :samp:`None` or sequence of :obj:`object`
    :param outputs: The output arrays these are explicitly checked casting correctness.
       :samp:`None` elements indicate outputs which are not specified.
    :type casting: :obj:`str` :samp:`{'no', 'equiv', 'safe', 'same_kind', 'unsafe'}`
    :param casting: Casting mode applied to outputs. See :func:`numpy.can_cast`.
    :type input_match_casting: :obj:`str` :samp:`{'no', 'equiv', 'safe', 'same_kind', 'unsafe'}`
    :param input_match_casting: Casting mode applied to match :samp:`{ufunc_types}` inputs
       with the :samp:`{inputs}`. See :func:`numpy.can_cast`. Not used
       when :samp:`{ufunc_types}` is a :obj:`numpy.ufunc`.
    :type signature: :samp:`None` or sequence
    :param signature: Only used when :samp:`{ufunc_types}` is a :obj:`numpy.ufunc`,
       the :samp:`signature` argument for the :obj:`numpy.ufunc` call.
    :rtype: :obj:`tuple` of :obj:`numpy.dtype`
    :return: A tuple of :obj:`numpy.dtype` indicating the output types produced for
       the given inputs. For specified outputs, the type is that of the output.
    :raises ValueError: If the the inputs (and outputs) cannot be cast to an
       appropriate element of :samp:`{ufunc_types}` (sequence of :obj:`str`).
    :raises TypeError: (:obj:`numpy.ufunc`) As raised by the :obj:`numpy.ufunc` call,
       e.g. if no loop matches or an output cannot be cast.
    :raises OverflowError: (:obj:`numpy.ufunc`) As raised by the :obj:`numpy.ufunc` call,
       for a Python :obj:`int` input which is out of range for the loop type.

    Example::

        >>> import numpy as np
        >>> import mpi_array as mpia
        >>> inp = (
        ... np.zeros((10,10,10), dtype='float16'),
        ... 16.0,
        ... mpia.zeros((10,10,10), dtype='float32'),
        ... )
        >>> ufunc_result_type(['eee->e?', 'fff->f?', 'ddd->d?'], inputs=inp)
        (dtype('float32'), dtype('bool'))
        >>> out = (mpia.zeros((10,10,10), dtype="float64"),)
        >>> ufunc_result_type(['eee->e?', 'fff->f?', 'ddd->d?'], inputs=inp, outputs=out)
        (dtype('float64'), dtype('bool'))
        >>> out += (mpia.zeros((10, 10, 10), dtype="uint16"),)
        >>> ufunc_result_type(['eee->e?', 'fff->f?', 'ddd->d?'], inputs=inp, outputs=out)
        (dtype('float64'), dtype('uint16'))
        >>> ufunc_result_type(np.add, inputs=(np.zeros((4,), dtype='uint16'), 1))
        (dtype('uint16'),)
        >>> mpia.free_all(inp + out)
    """
    if isinstance(ufunc_types, _np.ufunc):
        return \
            _resolve_ufunc_result_types(
                ufunc_types,
                inputs,
                outputs=outputs,
                casting=casting,
                signature=signature
            )

    logger = _logging.get_rank_logger(__name__)
    ufunc_in_dtypes = \
        tuple(
            tuple(_np.dtype(c) for c in in2out_str.split("->")[0])
            for in2out_str in ufunc_types
        )
    ufunc_out_dtypes = \
        tuple(
            tuple(_np.dtype(c) for c in in2out_str.split("->")[1])
            for in2out_str in ufunc_types
        )

    # A (weakly typed) Python scalar is matched as the NEP 50 promotion
    # of the other input types and the Python scalars.
    is_weak = tuple(is_python_scalar(input) for input in inputs)
    strong_dtypes = \
        tuple(get_dtype_and_ndim(inputs[j])[0] for j in range(len(inputs)) if not is_weak[j])
    if any(is_weak):
        weak_dtype = \
            _np.result_type(
                *(strong_dtypes + tuple(inputs[j] for j in range(len(inputs)) if is_weak[j]))
            )
    in_dtypes = \
        tuple(
            weak_dtype if is_weak[j] else get_dtype_and_ndim(inputs[j])[0]
            for j in range(len(inputs))
        )

    logger.debug("inputs=%s", inputs)
    logger.debug("in_dtypes=%s", in_dtypes)
    logger.debug("ufunc_in_dtypes=%s", ufunc_in_dtypes)

    out_dtypes = ()
    if outputs is not None:
        out_dtypes = tuple(_output_dtype(output) for output in outputs)

    def loop_matches(loop_in_dtypes, dtype_matches):
        return \
            (
                (len(loop_in_dtypes) == len(inputs))
                and
                all(
                    dtype_matches(in_dtypes[j], loop_in_dtypes[j])
                    for j in range(len(inputs))
                )
            )

    # Prefer a loop which exactly matches the input types,
    # otherwise take the first loop to which the inputs can be cast.
    idx = None
    for dtype_matches in (
        lambda dt, loop_dt: dt == loop_dt,
        lambda dt, loop_dt: _np.can_cast(dt, loop_dt, casting=input_match_casting)
    ):
        idxs = \
            tuple(
                i for i in range(len(ufunc_in_dtypes))
                if loop_matches(ufunc_in_dtypes[i], dtype_matches)
            )
        if len(idxs) > 0:
            idx = idxs[0]
            break

    if idx is None:
        raise ValueError(
            "Could not cast (with input_match_casting='%s') inputs types = %s to ufunc types=\n%s"
            %
            (input_match_casting, in_dtypes, ufunc_in_dtypes, )
        )

    ufunc_out_dtypes_for_in = ufunc_out_dtypes[idx]
    if len(out_dtypes) > len(ufunc_out_dtypes_for_in):
        raise ValueError(
            "Got %s outputs, but ufunc loop %s only has %s outputs."
            %
            (len(out_dtypes), ufunc_types[idx], len(ufunc_out_dtypes_for_in))
        )
    for i in range(len(out_dtypes)):
        if (
            (out_dtypes[i] is not None)
            and
            (out_dtypes[i] != ufunc_out_dtypes_for_in[i])
            and
            (not _np.can_cast(ufunc_out_dtypes_for_in[i], out_dtypes[i], casting=casting))
        ):
            raise ValueError(
                "Could not cast ufunc-output-types %s to desired output-types = %s."
                %
                (
                    tuple(ufunc_out_dtypes_for_in),
                    out_dtypes
                )
            )

    return \
        tuple(
            out_dtypes[i]
            if (i < len(out_dtypes)) and (out_dtypes[i] is not None) else
            ufunc_out_dtypes_for_in[i]
            for i in range(len(ufunc_out_dtypes_for_in))
        )


def _resolve_ufunc_result_types(ufunc, inputs, outputs=None, casting="same_kind", signature=None):
    """
    Returns the output :obj:`numpy.dtype` elements for a :samp:`{ufunc}` call.
    The types come from a :samp:`{ufunc}` call on zero-size arrays with the dtypes of
    the :samp:`{inputs}` and :samp:`{outputs}`. Python scalars are passed unchanged.

    So NumPy promotion (Python scalars are weakly typed), casting checks and range
    checks of Python :obj:`int` inputs (:obj:`OverflowError`) all apply. The trial does not
    depend on array elements, so it raises the same exception on every process. The
    per-tile calls differ: processes with empty tiles skip them.

    For specified outputs, the type is that of the output.
    """
    if len(inputs) != ufunc.nin:
        raise TypeError(
            "%s takes %s inputs, got %s." % (ufunc.__name__, ufunc.nin, len(inputs))
        )
    out_dtypes = [None, ] * ufunc.nout
    if outputs is not None:
        if len(outputs) > ufunc.nout:
            raise TypeError(
                "%s has %s outputs, got %s." % (ufunc.__name__, ufunc.nout, len(outputs))
            )
        for i in range(len(outputs)):
            out_dtypes[i] = _output_dtype(outputs[i])

    trial_inputs = \
        tuple(
            input if is_python_scalar(input) else
            _np.empty((0,), dtype=get_dtype_and_ndim(input)[0])
            for input in inputs
        )
    trial_outputs = \
        tuple(None if dtype is None else _np.empty((0,), dtype=dtype) for dtype in out_dtypes)
    kwargs = dict(casting=casting)
    if signature is not None:
        kwargs["signature"] = signature
    with _np.errstate(all="ignore"):
        results = ufunc(*trial_inputs, out=trial_outputs, **kwargs)
    if ufunc.nout == 1:
        results = (results,)

    return tuple(result.dtype for result in results)


def broadcast_shape(*shape_args):
    """
    Returns
    the :mod:`numpy` `broadcast <https://numpy.org/doc/stable/user/basics.broadcasting.html>`_
    shape for the give shape arguments (see :func:`numpy.broadcast_shapes`).

    :type shape_args: sequence of :obj:`int`
    :param shape_args: Array shapes to be broadcast.
    :rtype: :obj:`tuple` of :obj:`int`
    :return: The broadcast shape.
    :raises ValueError: If the shapes cannot be broadcast together.

    Examples::

        >>> broadcast_shape((4,), (4,))
        (4,)
        >>> broadcast_shape((4, 1), (1, 5))
        (4, 5)
        >>> broadcast_shape((4, 1, 3, 7), (1, 8, 1, 7))
        (4, 8, 3, 7)
        >>> broadcast_shape((3, 7), ())
        (3, 7)
        >>> broadcast_shape((0,), (1,))
        (0,)
    """
    return tuple(int(s) for s in _np.broadcast_shapes(*(tuple(shape) for shape in shape_args)))


def shape_extend_dims(ndim, shape):
    """
    Returns :samp:`{shape}` prepended with ones so returned 1D array has length :samp:`{ndim}`.

    :type ndim: :obj:`int`
    :param ndim: Length of returned 1D sequence.
    :type shape: sequence of :obj:`object`
    :param shape: Length of returned 1D sequence.
    :rtype: :obj:`tuple`
    :return: Sequence pre-pended with one elements so that sequence length equals :samp:`{ndim}`.

    Example::

        >>> shape_extend_dims(5, (3, 1, 5))
        (1, 1, 3, 1, 5)
        >>> shape_extend_dims(3, (3, 1, 5))
        (3, 1, 5)
        >>> shape_extend_dims(1, (3, 1, 5))
        (3, 1, 5)

    """
    return (1,) * (ndim - len(shape)) + tuple(shape)


def get_extents(input, locale_info):
    """
    Returns a :samp:`(locale_extent, globale_extent)` pair for the given :samp:`input`.
    The :samp:`locale_extent` is a :obj:`mpi_array.distribution.LocaleExtent`,
    and :samp:`globale_extent` a :obj:`mpi_array.distribution.GlobaleExtent`.

    :type input: scalar, array like or :obj:`mpi_array.globale.gndarray`
    :param input: Return extents for this input.
    :type locale_info: :obj:`mpi_array.comms.ThisLocaleInfo`
    :param locale_info: The rank info required for constructing
        a :obj:`mpi_array.distribution.LocaleExtent` instance
        for :samp:`input` types which are not :obj:`mpi_array.globale.gndarray`.
    :rtype: :obj:`tuple`
    :return: A :samp:`(locale_extent, globale_extent)` pair indicating the
       extents of the :samp:`{input}` array-like.
    """
    locale_extent = None
    globale_extent = None
    if not (hasattr(input, "shape") and hasattr(input, "ndim")):
        input = _np.asanyarray(input)
    if hasattr(input, "lndarray_proxy") and hasattr(input, "distribution"):
        locale_extent = input.lndarray_proxy.locale_extent
        globale_extent = input.distribution.globale_extent
    elif input.ndim > 0:
        start = (0,) * input.ndim
        globale_extent = GlobaleExtent(start=start, stop=input.shape)
        locale_extent = \
            LocaleExtent(
                peer_rank=locale_info.peer_rank,
                inter_locale_rank=locale_info.inter_locale_rank,
                globale_extent=globale_extent,
                start=start,
                stop=input.shape
            )
    else:
        locale_extent = \
            ScalarLocaleExtent(
                peer_rank=locale_info.peer_rank,
                inter_locale_rank=locale_info.inter_locale_rank
            )
        globale_extent = ScalarGlobaleExtent()

    return (locale_extent, globale_extent)


def calc_matching_locale_slices(out_locale_extent, out_globale_extent, inp_locale_extents):
    """
    Returns :obj:`tuple` of :obj:`slice` (one tuple for each pair-element
    in :samp:`{inp_locale_extents}`). The returned *slices* indicate the
    portion of the corresponding input extent which broadcasts
    to the output extent :samp:`{out_locale_extent}`.

    Assumes :samp:`{out_locale_extent}.ndim >= {inp_locale_extents}[i].ndim`
    for :samp:`i in range(0, len({inp_locale_extents})`.

    :type out_locale_extent: :obj:`mpi_array.distribution.LocaleExtent`
    :param out_locale_extent: A locale extent of the output array.
    :type out_globale_extent: :obj:`mpi_array.distribution.GlobaleExtent`
    :param out_globale_extent: The globale extent of the output :obj:`mpi_array.globale.gndarray`.
    :type inp_locale_extents: sequence of :obj:`tuple`
    :param inp_locale_extents: This is the sequence
       of :samp:`(inp_locale_extent, inp_globale_extent)` pairs, one pair for
       each ufunc input.
    :rtype: :obj:`tuple` of :obj:`tuple` elements
    :return: For each pair :samp:`(inp_locale_extent, inp_globale_extent)`
       in :samp:`{inp_locale_extents}` returns a :obj:`tuple`-of-:obj:`slice`
       indicating the portion of :samp:`inp_locale_extent` which is to be broadcast
       with :samp:`{out_locale_extent}`. Tuple indices are globale.
    """
    slice_list = []
    out_loc_start = out_locale_extent.start
    out_loc_shape = out_locale_extent.shape
    for inp_loc, inp_glb in inp_locale_extents:
        slc_tuple = None
        if inp_glb.ndim >= 1:
            inp_glb_shape = inp_glb.shape
            inp_loc_start = inp_loc.start
            inp_loc_shape = inp_loc.shape
            inp_slc_start = _np.zeros_like(inp_loc_start)
            inp_slc_shape = inp_loc_shape.copy()

            slc_tuple = []
            for a in range(-1, -(len(inp_loc_shape) + 1), -1):
                if inp_glb_shape[a] == 1:
                    inp_slc_start[a] = 0
                    inp_slc_shape[a] = 1
                else:
                    inp_slc_start[a] = out_loc_start[a]
                    inp_slc_shape[a] = out_loc_shape[a]
                slc = slice(inp_slc_start[a], inp_slc_start[a] + inp_slc_shape[a])
                slc_tuple.insert(0, slc)
            slc_tuple = tuple(slc_tuple)
        slice_list.append(slc_tuple)

    return tuple(slice_list)


def calc_matching_peer_rank_slices(out_slice, inp_arys):
    """
    For each input array in :samp:`{inp_arys}`, calculates the portion
    which broadcasts to the :samp:`{out_slice}`.
    Returns :obj:`tuple` of :obj:`slice` (one tuple for each array/scalar element
    in :samp:`{inp_arys}`). The returned *slices* indicate the
    portion of the input which matches the specified :samp:`{out_slice}`
    for broadcasting.

    Assumes :samp:`len({out_slice}) >= {inp_arys}[i].ndim`
    for :samp:`i in range(0, len({inp_arys})`.

    :type out_slice: :obj:`tuple` of :obj:`slice`
    :param out_slice: Slice indicating a portion (sub-array) of an output array.
    :type inp_arys: Sequence of :obj:`numpy.ndarray`
    :param inp_arys: The ufunc input arrays.
    """
    slice_list = []
    for inp_ary in inp_arys:
        slc_tuple = None
        if hasattr(inp_ary, "ndim") and (inp_ary.ndim >= 1):
            inp_shape = _np.array(inp_ary.shape)
            inp_slc_start = _np.zeros_like(inp_shape)
            inp_slc_stop = inp_slc_start + inp_shape

            slc_tuple = []
            for a in range(-1, -(len(inp_shape) + 1), -1):
                if inp_shape[a] == 1:
                    inp_slc_start[a] = 0
                    inp_slc_stop[a] = 1
                else:
                    inp_slc_start[a] = out_slice[a].start
                    inp_slc_stop[a] = out_slice[a].stop
                slc = slice(inp_slc_start[a], inp_slc_stop[a])
                slc_tuple.insert(0, slc)
            slc_tuple = tuple(slc_tuple)
        slice_list.append(slc_tuple)

    return tuple(slice_list)


def convert_to_array_like(inputs):
    """
    Uses :obj:`numpy.asanyarray` to convert input ufunc arguments
    to array-like objects. Python scalars (see :func:`is_python_scalar`) are
    not converted, because NumPy treats them as weakly typed
    (`NEP 50 <https://numpy.org/neps/nep-0050-scalar-promotion.html>`_).
    For example, :samp:`uint16_array + 1` stays :samp:`uint16`,
    but :samp:`uint16_array + numpy.asarray(1)` becomes :samp:`int64`.

    :type inputs: sequence of :obj:`object`
    :param inputs: Elements of this sequence which are not Python scalars and which
       do not have both :samp:`"shape"` and :samp:`"ndim"` attributes are converted to
       a new object using :obj:`numpy.asanyarray`.
    :rtype: sequence of :obj:`object`
    :return: Sequence where elements of :samp:`{inputs}` have been converted to array-like objects.

    Example::

        >>> import numpy as np
        >>> inputs = (np.array([1, 2, 3, 4], dtype="uint8"), 32.0, [[1, 2], [3, 4], [5, 6]])
        >>> convert_to_array_like(inputs)
        (array([1, 2, 3, 4], dtype=uint8), 32.0, array([[1, 2],
               [3, 4],
               [5, 6]]))
        >>> converted = convert_to_array_like(inputs)
        >>> converted[0] is inputs[0]
        True
        >>> converted[1] is inputs[1]
        True
        >>> converted[2] is inputs[2]
        False
    """
    return \
        tuple(
            input
            if (
                is_python_scalar(input)
                or
                (hasattr(input, "shape") and hasattr(input, "ndim"))
            ) else
            _np.asanyarray(input)
            for input in inputs
        )


def check_equivalent_inter_locale_comms(
    gndarrays,
    equivalent_compare=(_mpi.IDENT, _mpi.CONGRUENT)
):
    """
    Checks that all the :obj:`mpi_array.globale.gndarray` elements
    of :samp:`{gndarrays}` have equivalent inter-locale communicators.

    On processes which are not inter-locale processes, the communicators are
    all :obj:`mpi4py.MPI.COMM_NULL`, so there is nothing to compare. For two or more
    arrays, this is collective over the intra-locale communicator
    of :samp:`{gndarrays}[0]`. So all processes of a locale raise if any does.

    :raises ValueError: if the arrays do not have equivalent inter-locale communicators.
    """
    if (gndarrays is not None) and (len(gndarrays) > 1):
        error = None
        inter_locale_comm0 = gndarrays[0].locale_comms.inter_locale_comm
        for c in (gndary.locale_comms.inter_locale_comm for gndary in gndarrays[1:]):
            if (c == _mpi.COMM_NULL) and (inter_locale_comm0 == _mpi.COMM_NULL):
                continue
            if (
                (
                    (c == _mpi.COMM_NULL)
                    and
                    (inter_locale_comm0 != _mpi.COMM_NULL)
                )
                or
                (
                    (c != _mpi.COMM_NULL)
                    and
                    (inter_locale_comm0 == _mpi.COMM_NULL)
                )
                or
                _mpi.Comm.Compare(inter_locale_comm0, c) not in equivalent_compare
            ):
                error = \
                    (
                        (
                            "Got inter_locale_comm=%s (name=%s) non-congruent with"
                            +
                            " inter_locale_comm=%s (name=%s)."
                        )
                        %
                        (
                            inter_locale_comm0,
                            inter_locale_comm0.name if inter_locale_comm0 != _mpi.COMM_NULL else "",
                            c,
                            c.name if c != _mpi.COMM_NULL else ""
                        )
                    )
                break
        errors = gndarrays[0].locale_comms.intra_locale_comm.allgather(error)
        errors = tuple(e for e in errors if e is not None)
        if len(errors) > 0:
            raise ValueError(errors[0])


#: The tags of the messages of reductions along axes, on the communicator
#: of :func:`mpi_array.comms.get_exchange_comm`.
_REDUCE_TAG, _BCAST_TAG = 1, 2


class _AxisReduction(object):

    """
    How the locales of a distribution reduce along some of the axes. The result has the
    distribution :meth:`mpi_array.distribution.Distribution.reduced`. The locales with the
    same part of the result form a group. The group exchanges nothing when its locales hold
    the same part of the input, and have as many processes. Each locale then reduces its own
    elements, and computes the same bits.

    Otherwise, the counted locales with elements reduce their partial results to the first
    of them (see :attr:`mpi_array.distribution.Distribution.counted_locales`). It sends the
    result to the group. So all the copies have the same bits. The processes of a locale
    split its part of the result between them, which sets the order of a sum.

    The attributes describe the group of one locale. Makes no MPI calls.
    """

    def __init__(self, distribution, axes, keepdims, inter_locale_rank, locale_sizes):
        """
        Initialise.

        :type distribution: :obj:`mpi_array.distribution.Distribution`
        :param distribution: The distribution of the input.
        :type axes: :obj:`tuple` of :obj:`int`
        :param axes: The reduced axes, sorted.
        :type keepdims: :obj:`bool`
        :param keepdims: Whether the result keeps the reduced axes, with length 1.
        :type inter_locale_rank: :obj:`int`
        :param inter_locale_rank: The locale whose group the attributes describe.
        :type locale_sizes: sequence of :obj:`int`
        :param locale_sizes: The number of processes of each locale.
        :raises NotImplementedError: When parts of the result overlap without being the
           same, which a grid of locales never gives.
        """
        res_distrib = distribution.reduced(axes, keepdims)
        ndim = distribution.globale_extent.ndim
        res_ndim = res_distrib.globale_extent.ndim
        s = distribution.struct_locale_extents
        res_s = res_distrib.struct_locale_extents
        num_locales = len(s)
        start = s[LocaleExtent.START_N_STR].reshape(num_locales, ndim)
        stop = s[LocaleExtent.STOP_N_STR].reshape(num_locales, ndim)
        res_extents = \
            _np.hstack(
                (
                    res_s[LocaleExtent.START_N_STR].reshape(num_locales, res_ndim),
                    res_s[LocaleExtent.STOP_N_STR].reshape(num_locales, res_ndim)
                )
            )
        has_part = _np.all(res_extents[:, res_ndim:] > res_extents[:, :res_ndim], axis=1)
        has_elements = _np.all(stop > start, axis=1)
        counted = distribution.counted_locales & has_part

        # The parts of the result are the same or don't overlap: their volumes add up to
        # that of the result.
        parts = res_extents[has_part]
        if len(parts) > 0:
            parts = _np.unique(parts, axis=0)
        volume = int(_np.sum(_np.prod(parts[:, res_ndim:] - parts[:, :res_ndim], axis=1)))
        if volume != int(_np.prod(res_distrib.globale_extent.shape_n)):
            raise NotImplementedError(
                "A reduction along axes %s is not implemented for this distribution: the"
                " parts of the result which its locales would hold overlap." % (axes,)
            )

        # The group of each locale, by its part of the result. For each group: the number
        # of different input parts and locale sizes, and of counted members.
        group = _np.unique(res_extents, axis=0, return_inverse=True)[1].reshape(num_locales)
        input_part = \
            _np.unique(_np.hstack((start, stop)), axis=0, return_inverse=True)[1]
        input_part = input_part.reshape(num_locales)
        num_groups = int(_np.max(group)) + 1

        def num_values(values):
            """
            The number of different values in each group, of the locales with a part.
            """
            pairs = _np.unique(_np.stack((group[has_part], values[has_part]), axis=1), axis=0)
            return _np.bincount(pairs[:, 0], minlength=num_groups)

        num_input_parts = num_values(input_part)
        num_sizes = num_values(_np.asarray(locale_sizes, dtype="int64").reshape(num_locales))
        num_counted = _np.bincount(group[counted], minlength=num_groups)
        exchanges = ((num_input_parts > 1) | (num_sizes > 1)) & (num_counted > 0)

        me = int(inter_locale_rank)
        my_group = group[me]
        in_my_group = has_part & (group == my_group)

        #: The distribution of the result.
        self.distribution = res_distrib
        #: The axes which the result keeps.
        self.kept = tuple(a for a in range(ndim) if a not in axes)
        #: Whether any group exchanges partial results, the same on all processes.
        self.any_exchange = bool(_np.any(exchanges))
        #: Whether the locale holds a part of the result.
        self.has_part = bool(has_part[me])
        #: Whether the group exchanges partial results.
        self.exchanges = self.has_part and bool(exchanges[my_group])
        #: Whether the locale reduces its own elements.
        self.reduces = \
            self.has_part and bool(has_elements[me]) and ((not self.exchanges) or bool(counted[me]))
        #: Whether no locale of the group has elements: the result is the identity
        #: (or :samp:`initial`).
        self.fills = self.has_part and bool(num_counted[my_group] == 0)
        #: The inter-locale ranks of the locales of the group, and of those which reduce.
        self.members = _np.flatnonzero(in_my_group)
        self.contributors = _np.flatnonzero(in_my_group & counted)


#: The :obj:`_AxisReduction` objects, cached by distribution, then by axes, keepdims and
#: inter-locale rank. A distribution never changes.
_axis_reductions = _weakref.WeakKeyDictionary()


def _get_axis_reduction(ary, axes, keepdims):
    """
    Returns the :obj:`_AxisReduction` of the locale of this process, for a reduction
    of :samp:`{ary}` along :samp:`{axes}`. It is created when first asked for.
    """
    distribution = ary.distribution
    reductions = _axis_reductions.get(distribution, None)
    if reductions is None:
        reductions = dict()
        _axis_reductions[distribution] = reductions
    inter_locale_rank = int(ary.this_locale.inter_locale_rank)
    key = (axes, bool(keepdims), inter_locale_rank)
    reduction = reductions.get(key, None)
    if reduction is None:
        peer_ranks_per_locale = ary.locale_comms.peer_ranks_per_locale
        locale_sizes = [len(peer_ranks_per_locale[i]) for i in range(len(peer_ranks_per_locale))]
        reduction = \
            _AxisReduction(distribution, axes, keepdims, inter_locale_rank, locale_sizes)
        reductions[key] = reduction
    return reduction


#: The results of the probe reductions of :func:`_probe_reduce`, by probe, ufunc, dtype of
#: the input and dtype argument.
_reduce_probes = dict()


def _probe_reduce(probe, ufunc, in_dtype, dtype):
    """
    Returns the result of a reduction of a small array of zeros, cached when it succeeds.

    The :samp:`"dtype"` probe reduces one element. It returns the dtype of the result, or raises
    NumPy's error for a dtype without a loop. The :samp:`"reorderable"` probe reduces
    a 2-d array along both axes. NumPy raises :obj:`ValueError` there for a ufunc which
    isn't reorderable, such as :obj:`numpy.subtract`.
    """
    key = (probe, ufunc, in_dtype, dtype)
    try:
        return _reduce_probes[key]
    except KeyError:
        pass
    except TypeError:
        # An unhashable dtype argument isn't cached.
        key = None
    if probe == "dtype":
        value = ufunc.reduce(_np.zeros((1,), dtype=in_dtype), axis=0, dtype=dtype)
        result = value.dtype if isinstance(value, _np.generic) else _np.dtype(object)
    else:
        ufunc.reduce(_np.zeros((1, 1), dtype=in_dtype), axis=None, dtype=dtype)
        result = True
    if key is not None:
        if len(_reduce_probes) >= 1024:
            # Ufuncs from numpy.frompyfunc are new objects, which shouldn't accumulate.
            _reduce_probes.clear()
        _reduce_probes[key] = result
    return result


def _as_bytes(ary):
    """
    Returns the C-contiguous :samp:`{ary}` as a 1-d array of bytes, a view, for messages of
    any dtype.
    """
    return _np.asarray(ary).reshape(-1).view(_np.uint8)


def _tree_reduce(comm, ranks, acc, ufunc, error):
    """
    Reduces the arrays :samp:`{acc}` of the processes of :samp:`{ranks}` to the first of them,
    over a binomial tree. Each process combines its array with those it receives, the lower
    ranks first: :samp:`{ufunc}({acc}, received, out={acc})`. So the result doesn't depend on
    the timing. Collective over :samp:`{ranks}`.

    An error of the ufunc is recorded: the process still sends its array, so the others
    don't wait for ever.

    :type comm: :obj:`mpi4py.MPI.Comm`
    :param comm: The communicator of the messages.
    :type ranks: :obj:`numpy.ndarray`
    :param ranks: The ranks of the processes in :samp:`{comm}`, sorted.
    :type acc: :obj:`numpy.ndarray`
    :param acc: The C-contiguous array of this process, the result on the first process.
    :type ufunc: :obj:`numpy.ufunc`
    :param ufunc: The ufunc which combines two arrays.
    :type error: :samp:`None` or :obj:`Exception`
    :param error: The error of this process so far.
    :rtype: :samp:`None` or :obj:`Exception`
    :return: The error of this process.
    """
    num = len(ranks)
    index = int(_np.searchsorted(ranks, comm.rank))
    received = None
    step = 1
    while step < num:
        if index % (2 * step) == step:
            comm.Send([_as_bytes(acc), _mpi.BYTE], dest=int(ranks[index - step]), tag=_REDUCE_TAG)
            break
        if index + step < num:
            if received is None:
                received = _np.empty(acc.shape, dtype=acc.dtype)
            comm.Recv(
                [_as_bytes(received), _mpi.BYTE],
                source=int(ranks[index + step]),
                tag=_REDUCE_TAG
            )
            if error is None:
                try:
                    ufunc(acc, received, out=acc)
                except Exception as e:
                    error = e
        step *= 2
    return error


def _tree_bcast(comm, ranks, root_index, acc):
    """
    Sends the array :samp:`{acc}` of the process :samp:`{ranks}[{root_index}]` to the other
    processes of :samp:`{ranks}`, over a binomial tree. They receive it into
    their :samp:`{acc}`. Collective over :samp:`{ranks}`.

    :type comm: :obj:`mpi4py.MPI.Comm`
    :param comm: The communicator of the messages.
    :type ranks: :obj:`numpy.ndarray`
    :param ranks: The ranks of the processes in :samp:`{comm}`, sorted.
    :type root_index: :obj:`int`
    :param root_index: The index in :samp:`{ranks}` of the process which sends.
    :type acc: :obj:`numpy.ndarray`
    :param acc: A C-contiguous array of the same shape and dtype on all the processes.
    """
    num = len(ranks)
    relative = (int(_np.searchsorted(ranks, comm.rank)) - root_index) % num
    step = 1
    while step < num:
        if relative < step:
            if relative + step < num:
                dest = int(ranks[(relative + step + root_index) % num])
                comm.Send([_as_bytes(acc), _mpi.BYTE], dest=dest, tag=_BCAST_TAG)
        elif relative < 2 * step:
            source = int(ranks[(relative - step + root_index) % num])
            comm.Recv([_as_bytes(acc), _mpi.BYTE], source=source, tag=_BCAST_TAG)
        step *= 2


class GndarrayArrayUfuncExecutor(object):

    """
    Executes a ufunc for a :obj:`mpi_array.globale.gndarray`. It creates the outputs, and
    fetches the parts of the inputs which each tile needs from remote locales. Then it calls
    the :obj:`numpy.ufunc` on each tile of the locale arrays.
    """

    def __init__(self, array_like_obj, ufunc, method, *inputs, **kwargs):
        """
        Initialise.

        :type array_like_obj: :obj:`mpi_array.globale.gndarray`
        :param array_like_obj: The :obj:`mpi_array.globale.gndarray` which
           triggered the :samp:`__array_ufunc__` call.
        :type ufunc: :obj:`numpy.ufunc`
        :param ufunc: The ufunc to be executed.
        :type method: :obj:`str`
        :param method: The name of the method of :samp:`{ufunc}` which is
           to be executed.
        :type inputs: sequence of array_like
        :param inputs: The ufunc inputs.
        :type kwargs: :obj:`dict`
        :param kwargs: The ufunc keyword arguments.
        """
        self._array_like_obj = array_like_obj
        self._ufunc = ufunc
        self._method = method
        self._inputs = convert_to_array_like(inputs)
        self._kwargs = kwargs
        self._outputs = None
        if "out" in self._kwargs.keys():
            self._outputs = self._kwargs["out"]
        self._casting = None
        if "casting" in self._kwargs.keys():
            self._casting = self._kwargs["casting"]
        else:
            self._casting = "same_kind"
        self._fetched_locale_arys = []

    @property
    def array_like_obj(self):
        """
        The :obj:`mpi_array.globale.gndarray` object which triggered the
        construction of this :obj:`GndarrayArrayUfuncExecutor` object.
        """
        return self._array_like_obj

    @property
    def peer_comm(self):
        """
        The peer :obj:`mpi4py.MPI.Comm` communicator.
        """
        return self._array_like_obj.locale_comms.peer_comm

    @property
    def intra_locale_comm(self):
        """
        The intra-locale :obj:`mpi4py.MPI.Comm` communicator.
        """
        return self._array_like_obj.locale_comms.intra_locale_comm

    @property
    def inter_locale_comm(self):
        """
        The inter-locale :obj:`mpi4py.MPI.Comm` communicator.
        """
        return self._array_like_obj.locale_comms.inter_locale_comm

    @property
    def ufunc(self):
        """
        The :obj:`numpy.ufunc` to be executed.
        """
        return self._ufunc

    @property
    def outputs(self):
        """
        The ufunc :obj:`mpi_array.globale.gndarray` output arrays.
        """
        return self._outputs

    @property
    def inputs(self):
        """
        The sequence of ufunc inputs.
        """
        return self._inputs

    @property
    def casting(self):
        """
        A :obj:`str` indicating the casting mode.
        """
        return self._casting

    @property
    def method(self):
        """
        A :obj:`str` indicating the method of the :attr:`ufunc` to be executed.
        """
        return self._method

    def get_signature(self):
        """
        Returns the :samp:`signature` (for the :obj:`numpy.ufunc` call) given
        by the :samp:`signature` or :samp:`dtype` ufunc keyword argument.

        :rtype: :samp:`None` or :obj:`tuple`
        :return: The ufunc signature, :samp:`None` if neither keyword argument was given.
        :raises TypeError: If both :samp:`signature` and :samp:`dtype` were given.
        """
        signature = self._kwargs.get("signature", None)
        dtype = self._kwargs.get("dtype", None)
        if dtype is not None:
            if signature is not None:
                raise TypeError("cannot specify both 'signature' and 'dtype'")
            signature = (None,) * self.ufunc.nin + (_np.dtype(dtype),) * self.ufunc.nout
        return signature

    def get_inputs_shapes(self):
        """
        Returns a *shape* :obj:`tuple` for each element of :attr:`inputs`.

        :rtype: :obj:`tuple`
        :return: Shape of each ufunc input.
        """
        return \
            tuple(
                input.shape
                if hasattr(input, "shape") else
                _np.asarray(input).shape
                for input in self._inputs
            )

    def get_best_match_input(self, result_shape):
        """
        Returns the :obj:`mpi_array.globale.gndarray` element of :attr:`inputs`
        whose globale shape best matches :samp:`{result_shape}`. Other inputs
        (e.g. :obj:`numpy.ndarray` or scalars) have no distribution, they are not considered.

        :rtype: :samp:`None` or :obj:`mpi_array.globale.gndarray`.
        :return: The input array whose shape matches :samp:`{result_shape}`,
           or :samp:`None` if none of the inputs are a good match.
        """
        best_input = None
        gndarray_inputs = \
            tuple(input for input in self._inputs if hasattr(input, "comms_and_distrib"))
        if len(gndarray_inputs) > 0:
            result_shape = _np.array(result_shape, dtype="int64")
            input_shapes = tuple(input.shape for input in gndarray_inputs)
            are_same_shape = \
                _np.array(
                    tuple(
                        (len(result_shape) == len(in_shape)) and _np.all(result_shape == in_shape)
                        for in_shape in input_shapes
                    )
                )
            if _np.any(are_same_shape):
                best_input = gndarray_inputs[_np.where(are_same_shape)[0][0]]
            else:
                input_shapes = \
                    _np.array(
                        tuple(
                            _np.array(shape_extend_dims(len(result_shape), in_shape))
                            for in_shape in input_shapes
                        ),
                        dtype="int64"
                    )
                d = input_shapes - result_shape
                d *= d
                d = d.sum(axis=1)
                best_input = gndarray_inputs[_np.argmin(d)]

        return best_input

    def create_outputs(self, outputs, result_shape, result_types):
        """
        Returns list of output :obj:`mpi_array.globale.gndarray` instances.

        :type outputs: :samp:`None` or :obj:`tuple` of :obj:`mpi_array.globale.gndarray`
        :param outputs: Output arrays passed in as the :samp:`out` argument
           of the :obj:`numpy.ufunc`. A new array is created for each :samp:`None` element
           (and for the outputs which are not given).
        :type result_shape: sequence of :obj:`int`
        :param result_shape: The shape of all output arrays.
        :type result_types: sequence of :samp:`numpy.dtype`
        :param result_types: The :samp:`dtype` of each output array. Note
            that this is the list for all outputs including any
            in the :samp:`outputs` argument. This determines the
            number of output arrays.
        :rtype: :obj:`list` of :obj:`mpi_array.globale.gndarray`
        :return: A list of length :samp:`len(result_types)` elements,
           each element is a :obj:`mpi_array.globale.gndarray`.
        """

        outputs = () if outputs is None else tuple(outputs)
        outputs = outputs + (None,) * (len(result_types) - len(outputs))
        given_outputs = tuple(output for output in outputs if output is not None)
        if len(given_outputs) > 0:
            # As for numpy.ndarray outputs: the inputs broadcast to the output shape,
            # but the outputs aren't broadcast.
            output_shapes = tuple(tuple(output.shape) for output in given_outputs)
            try:
                full_shape = broadcast_shape(result_shape, *output_shapes)
            except ValueError:
                full_shape = None
            if any(output_shape != full_shape for output_shape in output_shapes):
                raise ValueError(
                    "Got output arrays of shapes %s, the inputs have the broadcast shape %s."
                    %
                    (output_shapes, tuple(result_shape))
                )
        template_output_gary = None
        if len(given_outputs) > 0:
            check_equivalent_inter_locale_comms(given_outputs)
            template_output_gary = given_outputs[-1]
        else:
            best_match_input = self.get_best_match_input(result_shape)
            comms_distrib = None
            if best_match_input is not None:
                comms_distrib = \
                    _comms.reshape_comms_distribution(
                        best_match_input.comms_and_distrib,
                        result_shape
                    )
            if comms_distrib is not None:
                template_output_gary = \
                    _globale_creation.empty(
                        result_shape,
                        comms_and_distrib=comms_distrib,
                        dtype=result_types[0]
                    )
            else:
                # The inter-locale communicator is not passed. It is COMM_NULL on the
                # processes which are not inter-locale processes, and a cartesian
                # communicator for block distributions. The processes of a locale would then
                # look up different keys in the (collective) communicators cache.
                template_output_gary = \
                    _globale_creation.empty(
                        result_shape,
                        dtype=result_types[0],
                        peer_comm=self.peer_comm,
                        intra_locale_comm=self.intra_locale_comm
                    )
            outputs = (template_output_gary,) + outputs[1:]
        outputs = \
            tuple(
                output if output is not None else
                _globale_creation.empty_like(template_output_gary, dtype=result_types[i])
                for i, output in enumerate(outputs)
            )

        return outputs

    def get_input_extents(self, locale_info):
        """
        Returns tuple of :samp:`(locale_extent, globale_extent)` pairs,
        one for each of the :attr:`inputs`.

        :type locale_info: :obj:`mpi_array.comms.ThisLocaleInfo`
        :param locale_info: The rank info required for constructing
            a :obj:`mpi_array.distribution.LocaleExtent` instance
            for :samp:`input` types which are not :obj:`mpi_array.globale.gndarray`.
        :rtype: :obj:`tuple`
        :return: Pairs which indicate the locale extent of the ufunc :attr:`inputs`.

        .. seealso:: :func:`get_extents`
        """
        return \
            tuple(
                get_extents(inp, locale_info) for inp in self.inputs
            )

    def get_numpy_ufunc_peer_rank_inputs_outputs(self, gndarray_outputs):
        """
        Returns two element tuple of :samp:`(input_arrays, output_arrays)` which
        are to be passed to the :obj:`numpy.ufunc` object :attr:`ufunc`.

        :type gndarray_outputs: sequence of :obj:`mpi_array.globale.gndarray`
        :param gndarray_outputs: The output arrays. All arrays should be the
           same shape and same distribution.
        :rtype: :samp:`None` or :obj:`tuple`
        :return: A tuple :samp:`(input_arrays, output_arrays)` of inputs and
           outputs which are to be passed to :obj:`numpy.ufunc` call.
           Returns :samp:`None` if the output locale extents are empty (i.e. no
           array elements to compute on this locale).
        """
        # First fetch/slice the parts of the input required for the locale extent
        out_gndarray = gndarray_outputs[0]
        out_globale_extent = out_gndarray.distribution.globale_extent
        out_locale_extent = out_gndarray.lndarray_proxy.locale_extent
        ret = None
        # All processes of a locale share the element of a 0-d output, so one of them
        # computes it. Several would race when the output is also an input.
        is_computed_here = \
            (out_gndarray.ndim > 0) or (out_gndarray.locale_comms.intra_locale_comm.rank == 0)
        if (_np.prod(out_locale_extent.shape_n) > 0) and is_computed_here:
            inp_locale_extents = \
                self.get_input_extents(out_gndarray.comms_and_distrib.this_locale)
            inp_locale_slices = \
                calc_matching_locale_slices(
                    out_locale_extent,
                    out_globale_extent,
                    inp_locale_extents
                )

            inp_locale_arys = [None, ] * len(self.inputs)
            for i in range(len(self.inputs)):
                input = self.inputs[i]
                slice_tuple = inp_locale_slices[i]
                if slice_tuple is not None:
                    if hasattr(input, "locale_get"):
                        # is a gndarray
                        inp_locale_arys[i] = input.locale_get(slice_tuple)
                        if isinstance(inp_locale_arys[i], _win_lndarray):
                            # Not a view, newly allocated memory holding elements
                            # fetched from remote locales, freed in execute___call__.
                            self._fetched_locale_arys.append(inp_locale_arys[i])
                    else:
                        # is a numpy array (or similar)
                        inp_locale_arys[i] = input[slice_tuple]
                elif hasattr(input, "lndarray_proxy"):
                    # is a 0-d gndarray, every locale has a copy of its element
                    inp_locale_arys[i] = input.lndarray_proxy.lndarray
                else:
                    # is a scalar
                    inp_locale_arys[i] = input

            # Now slice the locale input arrays to match the peer-rank portions of the output.
            out_peer_rank_slice = out_gndarray.lndarray_proxy.intra_partition.rank_view_slice_n
            out_peer_rank_slice = out_locale_extent.locale_to_globale_slice_h(out_peer_rank_slice)
            out_peer_rank_slice = out_locale_extent.globale_to_locale_slice_n(out_peer_rank_slice)

            inp_peer_rank_slices = calc_matching_peer_rank_slices(
                out_peer_rank_slice, inp_locale_arys)

            inp_peer_rank_arys = [None, ] * len(inp_locale_arys)
            for i in range(len(inp_locale_arys)):
                input = inp_locale_arys[i]
                slice_tuple = inp_peer_rank_slices[i]
                if slice_tuple is not None:
                    # is a numpy array (or similar)
                    inp_peer_rank_arys[i] = input[slice_tuple]
                else:
                    # is a scalar
                    inp_peer_rank_arys[i] = input

            # The Ellipsis gives a 0-d view of a 0-d output (not a NumPy scalar).
            ret = \
                (
                    tuple(inp_peer_rank_arys),
                    tuple(
                        out_gndarray.view_n[tuple(out_peer_rank_slice) + (Ellipsis,)]
                        for out_gndarray in gndarray_outputs
                    )
                )
        return ret

    def need_remote_data(self, gndarray_outputs):
        """
        Returns :samp:`True` if any locale needs input elements from remote locales to
        compute its part of :samp:`{gndarray_outputs}`.

        :type gndarray_outputs: sequence of :obj:`mpi_array.globale.gndarray`
        :param gndarray_outputs: Check whether any of the locales require remote
           data in order to compute these outputs.
        :rtype: :obj:`bool`
        :return: :samp:`True` if remote fetch of input data is required
           in order to compute ufunc for the given outputs.
        """
        out_gndary = gndarray_outputs[0]
        need_remote = False
        if out_gndary.locale_comms.inter_locale_comm != _mpi.COMM_NULL:
            START_STR = LocaleExtent.START_N_STR
            STOP_STR = LocaleExtent.STOP_N_STR
            # A 0-d gndarray input doesn't need remote data, every locale has a
            # copy of its element.
            gndarray_inputs = \
                tuple(
                    input for input in self.inputs
                    if hasattr(input, "distribution") and hasattr(input, "locale_comms")
                    and (input.ndim > 0)
                )
            out_s_ext = out_gndary.distribution.struct_locale_extents
            for inp_gndary in gndarray_inputs:
                need_remote = \
                    (
                        _mpi.Comm.Compare(
                            out_gndary.locale_comms.inter_locale_comm,
                            inp_gndary.locale_comms.inter_locale_comm
                        )
                        ==
                        _mpi.UNEQUAL
                    )
                if not need_remote:
                    # first make sure that the inter_locale_comm is compatible
                    # between input and output
                    translated_ranks = \
                        _mpi.Group.Translate_ranks(
                            out_gndary.locale_comms.inter_locale_comm.group,
                            _np.arange(out_gndary.locale_comms.inter_locale_comm.group.size),
                            inp_gndary.locale_comms.inter_locale_comm.group
                        )
                    inp_s_ext = \
                        inp_gndary.distribution.struct_locale_extents[_np.asarray(translated_ranks)]

                    # Now check that the input locale extent contains the elements which
                    # the output locale extent needs. The input can have fewer axes than
                    # the output, as it broadcasts. Along an axis of length 1, every locale
                    # needs the element [0:1] (see calc_matching_locale_slices).
                    not_out_empty = \
                        _np.prod(out_s_ext[STOP_STR] - out_s_ext[START_STR], axis=1) > 0

                    ndim = inp_gndary.ndim
                    is_broadcast_axis = (_np.asarray(inp_gndary.shape) == 1)
                    need_start = \
                        _np.where(is_broadcast_axis, 0, out_s_ext[START_STR][:, -ndim:])
                    need_stop = \
                        _np.where(is_broadcast_axis, 1, out_s_ext[STOP_STR][:, -ndim:])

                    beyond_out_extent = \
                        _np.any(
                            (need_start < inp_s_ext[START_STR])
                            |
                            (need_stop > inp_s_ext[STOP_STR]),
                            axis=1
                        )

                    need_remote = \
                        _np.any(
                            not_out_empty
                            &
                            beyond_out_extent
                        )

                if need_remote:
                    break
        # All ranks in the locale need to know the result, broadcast.
        need_remote = out_gndary.locale_comms.intra_locale_comm.bcast(need_remote, 0)

        return need_remote

    def execute___call__(self):
        """
        Executes the :samp:`__call__` method of the ufunc, in three steps:

        1. it creates the outputs, collective over the :samp:`peer_comm` of the
           first :obj:`mpi_array.globale.gndarray` argument;
        2. it fetches the parts of the inputs which each tile of the outputs needs;
        3. it calls the ufunc on each tile.

        When remote elements are fetched, the inter-locale processes synchronise before and
        after the fetches. All the processes of a locale raise if the ufunc raised on any of
        them (see :func:`mpi_array.comms.agree_on_error`).

        :rtype: :obj:`mpi_array.globale.gndarray` or :obj:`tuple`
        :return: The output (or the :obj:`tuple` of outputs).
        """
        from .globale import gndarray as _gndarray

        # Calculate the shape of the output arrays.
        result_shape = broadcast_shape(*(self.get_inputs_shapes()))
        self.array_like_obj.rank_logger.debug("result_shape=%s", result_shape)

        # Calculate the result dtype for each output array
        result_types = \
            ufunc_result_type(
                self.ufunc,
                self.inputs,
                self.outputs,
                self.casting,
                signature=self.get_signature()
            )
        self.array_like_obj.rank_logger.debug("result_types=%s", result_types)

        # Create the output gndarray instances
        gndarray_outputs = self.create_outputs(self.outputs, result_shape, result_types)
        self.array_like_obj.rank_logger.debug(
            "output shapes=%s", [o.shape for o in gndarray_outputs]
        )

        # Check whether remote fetch of data is needed
        # for any locale before calling this barrier. If all locales
        # have local data then this barrier isn't be necessary.
        # Otherwise, we have to sync to make sure that remote ranks have
        # finished writing data before starting to fetch it.
        need_remote_data = self.need_remote_data(gndarray_outputs)
        if need_remote_data:
            for i in self.inputs:
                if isinstance(i, _gndarray):
                    i.initialise_windows()
            gndarray_outputs[0].inter_locale_barrier()

        # Fetch the peer-rank sub-arrays of the input arrays needed
        # to calculate the corresponding sub-array of the outputs.
        np_ufunc_inputs_and_outputs = \
            self.get_numpy_ufunc_peer_rank_inputs_outputs(gndarray_outputs)

        error = None
        if np_ufunc_inputs_and_outputs is not None:
            np_ufunc_inputs, np_ufunc_outputs = np_ufunc_inputs_and_outputs

            # Call the self.ufunc.__call__ method to perform the computation
            # in the sub-arrays
            kwargs = dict()
            kwargs.update(self._kwargs)
            kwargs["out"] = np_ufunc_outputs
            self.array_like_obj.rank_logger.debug(
                "Calling numpy.ufunc=%s:\ninputs=%s\noutputs=%s",
                self.ufunc, np_ufunc_inputs, kwargs["out"]
            )
            try:
                self.ufunc.__call__(*np_ufunc_inputs, **kwargs)
            except Exception as e:
                error = e
            self.array_like_obj.rank_logger.debug(
                "Finished numpy.ufunc=%s:\noutputs=%s",
                self.ufunc,
                kwargs["out"]
            )
        else:
            self.array_like_obj.rank_logger.debug(
                "Locale output extent is empty, skipping call to self.ufunc=%s:\nOutput extent=%s",
                self.ufunc,
                gndarray_outputs[0].lndarray_proxy.locale_extent
            )

        # In place of a barrier: after it, all processes of this locale have finished.
        # They all raise if the ufunc raised on any of them. Not every process calls it:
        # some have empty tiles, and one process computes a 0-d output.
        error = agree_on_error(gndarray_outputs[0].locale_comms.intra_locale_comm, error)

        # All processes of this locale have finished reading the fetched input
        # elements, free their memory (collective over the intra-locale communicator).
        for ary in self._fetched_locale_arys:
            ary.free()
        self._fetched_locale_arys = []

        if error is not None:
            try:
                raise error
            finally:
                # The frame shouldn't reference its own exception (a reference cycle).
                error = None

        if need_remote_data:
            # Other locales may still be fetching (RMA) input elements from this locale.
            # Wait for all locales to finish, with an inter-locale barrier: every locale has
            # concluded its fetches before its intra-locale agreement above. Then make the
            # other processes of this locale wait too. So no process returns and overwrites
            # an input which is still being read. That would be a write-after-read race, as
            # in c = b + a; a += 1.
            gndarray_outputs[0].inter_locale_barrier()
            gndarray_outputs[0].intra_locale_barrier()

        # return the outputs
        if len(gndarray_outputs) == 1:
            gndarray_outputs = gndarray_outputs[0]
        return gndarray_outputs

    def execute_accumulate(self):
        """
        Not implemented.
        """
        return NotImplemented

    def execute_reduce(self):
        """
        Executes the :samp:`reduce` method of the ufunc, as :meth:`numpy.ufunc.reduce` does.
        Collective over the :samp:`peer_comm` of the array, and every process waits for all
        the others.

        Along all the axes (:samp:`axis=None`), every process returns the same NumPy scalar.
        Each process reduces its tile, without the halo. Then every process reduces the
        partial results of all the processes, in the order of their ranks. The processes
        exchange them in one allgather (see :func:`mpi_array.comms.allgather_values`).

        Along some of the axes, the result is a :obj:`mpi_array.globale.gndarray`.
        Each locale holds the projection of its part onto the kept axes
        (see :meth:`mpi_array.distribution.Distribution.reduced`). The processes of a locale
        reduce its elements, each process for its tile of the result. Then the locales which
        hold the same part of the result combine their partial results. The first of them
        reduces them, over a binomial tree of messages, and sends the result to the others.
        So all the copies have the same bits. Locales which hold the same part of the input,
        and have as many processes, exchange nothing.

        The arguments are those of :meth:`numpy.ufunc.reduce`, whose :samp:`axis` is 0
        by default. As there, :samp:`initial` applies once to each element of the result.
        The halos don't count, and the elements of a cloned array count once.

        :rtype: NumPy scalar, :obj:`numpy.ndarray` or :obj:`mpi_array.globale.gndarray`
        :return: The reduction. Along all the axes, a NumPy scalar, or an array of
           shape :samp:`(1,) * ndim` with :samp:`keepdims=True`. Along some of them,
           a :obj:`mpi_array.globale.gndarray`. It is :samp:`out` when given.
        :raises NotImplementedError: For a :samp:`where` other than :samp:`True`, or a ufunc
           which isn't reorderable, such as :obj:`numpy.subtract`, along one axis.
           Along all the axes, for a :obj:`mpi_array.globale.gndarray` as :samp:`out`. Along
           some of them, for a :obj:`numpy.ndarray` as :samp:`out`, or objects as elements.
        """
        from .globale import gndarray as _gndarray

        kwargs = dict(self._kwargs)
        ary = self.inputs[0]
        out = kwargs.pop("out", None)
        if isinstance(out, tuple):
            out = out[0]
        if not isinstance(ary, _gndarray):
            raise NotImplementedError(
                "A reduction of a %s into a gndarray out argument is not implemented."
                % (type(ary).__name__,)
            )
        if kwargs.pop("where", True) is not True:
            raise NotImplementedError("The where argument of reductions is not implemented.")
        axis = kwargs.pop("axis", 0)
        dtype = kwargs.pop("dtype", None)
        keepdims = bool(kwargs.pop("keepdims", False))
        initial = dict()
        if kwargs.get("initial", _np._NoValue) is not _np._NoValue:
            initial["initial"] = kwargs["initial"]
        kwargs.pop("initial", None)
        if len(kwargs) > 0:
            raise TypeError(
                "Unexpected arguments of %s.reduce: %s" % (self.ufunc.__name__, sorted(kwargs))
            )

        # The checks raise the errors of NumPy, on all the processes.
        ndim = ary.ndim
        axes = tuple(range(ndim)) if axis is None else _normalize_axis_tuple(axis, ndim)
        # A one-element reduction gives the dtype of the result, or NumPy's error for a
        # dtype without a loop.
        result_dtype = _probe_reduce("dtype", self.ufunc, ary.dtype, dtype)
        if len(axes) < ndim:
            return \
                self.reduce_along_axes(
                    ary, tuple(sorted(axes)), keepdims, dtype, initial, out, result_dtype
                )

        if isinstance(out, _gndarray):
            raise NotImplementedError(
                "A reduction along all the axes into a gndarray out argument is not"
                " implemented: pass a numpy.ndarray as out, or no out."
            )
        out_ndim = ndim if keepdims else 0
        if (out is not None) and (out.ndim != out_ndim):
            raise ValueError(
                "output parameter for reduction operation %s has the wrong number of"
                " dimensions: Found %d but expected %d" % (self.ufunc.__name__, out.ndim, out_ndim)
            )
        if (out is not None) and (out.shape != (1,) * out_ndim):
            raise ValueError(
                "output parameter for reduction operation %s has the shape %s, not %s"
                % (self.ufunc.__name__, out.shape, (1,) * out_ndim)
            )
        if ndim > 0:
            # Partial results need a reorderable ufunc. NumPy raises ValueError for one which
            # isn't, on more than one axis. Of a 1-d array, it computes a left fold.
            try:
                _probe_reduce("reorderable", self.ufunc, ary.dtype, dtype)
            except ValueError:
                if ndim > 1:
                    raise
                raise NotImplementedError(
                    "The reduction of a 1-d array by %s, which isn't reorderable, is not"
                    " implemented." % (self.ufunc.__name__,)
                ) from None

        partial = None
        error = None
        if ary._rank_view_is_counted:
            tile = _np.asarray(ary.rank_view_n)
            if tile.size > 0:
                try:
                    partial = (self.ufunc.reduce(tile, axis=None, dtype=dtype),)
                except Exception as e:
                    error = e
        # The processes gather the partial results, or agree on an error.
        partials, error = \
            _comms.allgather_values(ary.locale_comms.peer_comm, partial, error, result_dtype)
        if error is not None:
            try:
                raise error
            finally:
                # The frame shouldn't reference its own exception (a reference cycle).
                error = None

        # Every process reduces the same partial results in the same order, so all of them
        # compute the same bits. Their dtype is that of the result: with dtype=None, NumPy
        # would upcast small integers again. The scalar type selects it, as NumPy refuses
        # a dtype with a time unit, such as timedelta64[s], here.
        if len(partials) > 0:
            result = self.ufunc.reduce(partials, axis=0, dtype=result_dtype.type, **initial)
        else:
            # An empty array: NumPy's identity, or its error for a ufunc without one.
            result = \
                self.ufunc.reduce(_np.zeros((0,), dtype=ary.dtype), axis=0, dtype=dtype, **initial)
        if keepdims:
            result = _np.full((1,) * ndim, result, dtype=result_dtype)
        if out is not None:
            _np.copyto(out, result, casting="unsafe")
            result = out
        return result

    def reduce_along_axes(self, ary, axes, keepdims, dtype, initial, out, result_dtype):
        """
        Reduces :samp:`{ary}` along some of its axes, for :meth:`execute_reduce`.
        Collective over the :samp:`peer_comm` of :samp:`{ary}`.

        The steps:

        1. The checks, which raise on all the processes before any communication.
        2. The result is created, or it is :samp:`{out}` when that has the distribution and
           dtype of the result.
        3. After an intra-locale barrier, each process of a locale with elements reduces the
           elements of its tile of the result. They are in the shared memory of the locale.
        4. The groups of locales which exchange wait for an intra-locale barrier. Then the
           inter-locale processes reduce the partial results of their locales to the first
           locale. It applies :samp:`initial`, then sends the result to the group. In the
           other groups, each locale applies :samp:`initial` in step 3.
        5. The processes agree on an error (see :func:`mpi_array.comms.agree_on_error`),
           which synchronises them. Last, the result is copied into :samp:`{out}` when
           it wasn't computed there.

        :type ary: :obj:`mpi_array.globale.gndarray`
        :param ary: The array.
        :type axes: :obj:`tuple` of :obj:`int`
        :param axes: The reduced axes, sorted, fewer than :samp:`{ary}.ndim`.
        :type keepdims: :obj:`bool`
        :param keepdims: Whether the result keeps the reduced axes, with length 1.
        :type dtype: :samp:`None` or :obj:`numpy.dtype`
        :param dtype: The :samp:`dtype` argument of :meth:`numpy.ufunc.reduce`.
        :type initial: :obj:`dict`
        :param initial: The :samp:`initial` argument, when given, as a keyword argument.
        :type out: :samp:`None` or :obj:`mpi_array.globale.gndarray`
        :param out: The :samp:`out` argument.
        :type result_dtype: :obj:`numpy.dtype`
        :param result_dtype: The dtype of the result.
        :rtype: :obj:`mpi_array.globale.gndarray`
        :return: The result, :samp:`{out}` when given.
        """
        from .globale import gndarray as _gndarray, copyto as _copyto

        ufunc = self.ufunc
        name = ufunc.__name__
        ndim = ary.ndim
        shape = ary.shape
        if ary.dtype.hasobject or result_dtype.hasobject:
            raise NotImplementedError(
                "A reduction along some of the axes is not implemented for objects: the"
                " processes of a locale share its memory."
            )
        if len(axes) > 0:
            # NumPy raises ValueError for a ufunc which isn't reorderable, along several axes.
            # Along one, it computes a left fold, which partial results can't give.
            try:
                _probe_reduce("reorderable", ufunc, ary.dtype, dtype)
            except ValueError:
                if len(axes) > 1:
                    raise
                raise NotImplementedError(
                    "The reduction along an axis by %s, which isn't reorderable, is not"
                    " implemented." % (name,)
                ) from None
        if keepdims:
            res_shape = tuple(1 if a in axes else n for a, n in enumerate(shape))
        else:
            res_shape = tuple(n for a, n in enumerate(shape) if a not in axes)
        if out is not None:
            if not isinstance(out, _gndarray):
                raise NotImplementedError(
                    "A reduction along some of the axes into a %s out argument is not"
                    " implemented: pass a gndarray as out, or no out." % (type(out).__name__,)
                )
            if out.ndim != len(res_shape):
                raise ValueError(
                    "output parameter for reduction operation %s has the wrong number of"
                    " dimensions: Found %d but expected %d" % (name, out.ndim, len(res_shape))
                )
            if out.shape != res_shape:
                raise ValueError(
                    "output parameter for reduction operation %s has the shape %s, not %s"
                    % (name, out.shape, res_shape)
                )
        # The value of an empty reduction: the identity, or initial, cast to the dtype of
        # the result as NumPy casts it. NumPy raises ValueError for a reduced axis of
        # length 0 when there is neither.
        empty_value = None
        if (len(initial) > 0) or (int(_np.prod([shape[a] for a in axes])) == 0):
            empty_value = \
                ufunc.reduce(_np.zeros((0,), dtype=ary.dtype), axis=0, dtype=dtype, **initial)
        reduction = _get_axis_reduction(ary, axes, keepdims)
        locale_comms = ary.locale_comms

        if (
            (out is not None)
            and
            (out.distribution is reduction.distribution)
            and
            (out.locale_comms is locale_comms)
            and
            (out.dtype == result_dtype)
        ):
            result = out
        else:
            result = \
                _globale_creation.empty(
                    dtype=result_dtype,
                    comms_and_distrib=_comms.CommsAndDistribution(
                        locale_comms,
                        reduction.distribution,
                        ary.this_locale
                    )
                )

        # All the processes of the locale have written their tiles of the input.
        ary.intra_locale_barrier()
        error = None
        res_tile = result.rank_view_n
        if res_tile.size > 0:
            try:
                if reduction.reduces:
                    res_slice = result.lndarray_proxy.rank_view_slice_n
                    in_slice = [slice(None)] * ndim
                    for i, a in enumerate(reduction.kept):
                        in_slice[a] = res_slice[a if keepdims else i]
                    # The first locale of a group which exchanges applies initial.
                    kwargs = dict() if reduction.exchanges else initial
                    ufunc.reduce(
                        ary.view_n[tuple(in_slice)],
                        axis=axes,
                        dtype=dtype,
                        keepdims=keepdims,
                        out=res_tile,
                        **kwargs
                    )
                elif reduction.fills:
                    res_tile[...] = empty_value
            except Exception as e:
                error = e

        if reduction.any_exchange and locale_comms.have_valid_inter_locale_comm:
            # Collective over the inter-locale processes, when first called.
            comm = _comms.get_exchange_comm(locale_comms.inter_locale_comm)
        if reduction.exchanges:
            # The inter-locale process reads the tiles of the other processes of the locale.
            result.intra_locale_barrier()
            if locale_comms.have_valid_inter_locale_comm:
                acc = result.lndarray_proxy.lndarray
                contributors = reduction.contributors
                if (len(contributors) > 1) and (comm.rank in contributors):
                    error = _tree_reduce(comm, contributors, acc, ufunc, error)
                root = int(contributors[0])
                if (comm.rank == root) and (len(initial) > 0) and (error is None):
                    try:
                        ufunc(acc, empty_value, out=acc)
                    except Exception as e:
                        error = e
                members = reduction.members
                _tree_bcast(comm, members, int(_np.searchsorted(members, root)), acc)

        # In place of a barrier, the processes agree on an error. After it, every process of
        # a locale can read the result.
        error = agree_on_error(locale_comms.peer_comm, error)
        if error is not None:
            if result is not out:
                result.free()
            try:
                raise error
            finally:
                # The frame shouldn't reference its own exception (a reference cycle).
                error = None
        if (out is not None) and (result is not out):
            try:
                _copyto(out, result, casting="unsafe")
            finally:
                result.free()
            result = out
        return result

    def execute_reduceat(self):
        """
        Not implemented.
        """
        return NotImplemented

    def execute_at(self):
        """
        Not implemented.
        """
        return NotImplemented

    def execute_outer(self):
        """
        Not implemented.
        """
        return NotImplemented

    def execute(self):
        """
        Perform the ufunc operation. Call is forwarded to one
        of: :meth:`execute___call__`, :meth:`execute_accumulate`, :meth:`execute_at`
        , :meth:`execute_outer`, :meth:`execute_reduce` or :meth:`execute_reduceat`.

        Returns :obj:`NotImplemented`, so that NumPy raises :obj:`TypeError`, for
        generalised ufuncs such as :obj:`numpy.matmul` (:samp:`ufunc.signature is not None`).
        Their core dimensions span the locale tiles, so they can't be computed tile by tile.
        """
        if self.ufunc.signature is not None:
            return NotImplemented
        return getattr(self, "execute_" + self.method)()


#: Factory for generating instance of :obj:`GndarrayArrayUfuncExecutor`.
gndarray_ufunc_executor_factory = GndarrayArrayUfuncExecutor


def gndarray_array_ufunc(array_like_obj, ufunc, method, *inputs, **kwargs):
    """
    The implementation for  :meth:`mpi_array.globale.gndarray.__array_ufunc__`.
    """
    ufunc_executor = \
        gndarray_ufunc_executor_factory(
            array_like_obj,
            ufunc,
            method,
            *inputs,
            **kwargs
        )

    return ufunc_executor.execute()


def set_numpy_ufuncs_as_module_attr(set_attr_module, search_module):
    """
    Finds all :obj:`numpy.ufunc` attributes in the :samp:`{search_module}` module
    and sets corresponding attributes of the :samp:`{set_attr_module}` module.

    :type set_attr_module: :obj:`types.ModuleType`
    :param set_attr_module: Set ufunc attributes of this module to those found
       in the :samp:`{search_module}` module
    :type search_module: :obj:`types.ModuleType`
    :param search_module: Find :obj:`numpy.ufunc` attributes in this module.

    """
    for attr in dir(search_module):
        numpy_attr_value = getattr(search_module, attr)
        if isinstance(numpy_attr_value, _np.ufunc):
            setattr(set_attr_module, attr, numpy_attr_value)


set_numpy_ufuncs_as_module_attr(_sys.modules[__name__], _np)

__all__ = [s for s in dir() if not s.startswith('_')]
