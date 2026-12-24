# Changelog

The changes in each release of `mpi_array`. The version numbers follow
[PEP 440](https://peps.python.org/pep-0440/).


## 0.3.0 - 2026-12-24

### Added

- **Reductions along axes:** `a.sum(axis=0)`, `numpy.max(a, axis=(0, 2))` and
  `numpy.add.reduce(a, axis=1)` reduce along some of the axes. They take `keepdims`,
  `dtype`, `initial` and `out`, as in NumPy. The result is a `gndarray`. Each locale holds
  the reduction of its part, and the locales which differ only along the reduced axes hold
  copies. So `a - a.mean(axis=0)` reads only local memory.
- **`var` and `std`:** the variance and the standard deviation, along all the axes or some
  of them, with `ddof`, as in NumPy. They are methods, and `numpy.var` and `numpy.std`
  call them.
- **`astype`:** `a.astype(dtype)` returns a copy of the array with another dtype, as in
  NumPy. The copy has the same distribution.
- **`eye` and `identity`:** they create arrays as in NumPy, with the distribution arguments
  of `zeros`.
- **Distributions:** `counted_locales` gives the locales which count each element, and
  `reduced()` the distribution of a reduction along axes.
- **`size`:** `a.size` is the number of elements, as in NumPy.

### Changed

- **`numpy.add.reduce(a)`** of an array of 2 or more dimensions reduces axis 0, as in
  NumPy, and returns a `gndarray`. It used to raise `NotImplementedError`.
- **Broadcast inputs:** some ufunc inputs have length 1 along an axis, such as a cloned
  `(1, n)` array. They no longer make the ufunc wait for all the locales, since each locale
  holds the elements which it reads.
- **Faster small reductions:** `a.sum()` of a small array takes about 40 µs at 1 process,
  where it took 70 µs. An array computes its shape once, and the library caches the dtype
  checks of the reductions.

### Fixed

- **Other NumPy functions**, such as `numpy.cumsum(a)` and `numpy.argmax(a)`, raise
  `TypeError`. They used to see the array as a single object, and returned wrong results
  without an error. `numpy.size(a)` gives the number of elements, where it gave 1.
- **`numpy.asarray(a)`** and `numpy.array(a)` raise `TypeError`, where they returned a 0-d
  array whose element was the `gndarray`. Read the tile of a process with `rank_view_n`.
- **`bool(a)`** raises `ValueError`, as NumPy does for more than one element. So
  `if a == b:` fails, where it always ran its block: write `if (a == b).all():`.

### Known limitations

- **Reading with an index** which selects more than one element, such as `a[2:10]`,
  raises `NotImplementedError`. Read the tile of a process with `rank_view_n`.
- **Reductions:** the `where` argument raises `NotImplementedError`. So do reductions along
  an axis of objects, or by a ufunc which isn't reorderable, such as `numpy.subtract`.
- **Assignment** with lists, arrays or `None` as indices raises `NotImplementedError`, and
  so does a `gndarray` value. To copy a whole array, use `copyto`.
- **C order only:** `order='F'` raises `NotImplementedError`.
- `reshape()` raises `NotImplementedError`, and accumulations such as
  `numpy.add.accumulate(a)` raise `TypeError`.
- **NumPy functions** other than the reductions, `numpy.shape`, `numpy.ndim` and
  `numpy.size` raise `TypeError`, such as `numpy.cumsum(a)` and `numpy.asarray(a)`.
- **`bool(a)`** raises `ValueError` for a single element too, where NumPy gives its truth
  value. Use `a.all()`.


## 0.2.0 - 2026-12-24

### Added

- **Reductions:** `sum`, `prod`, `min`, `max`, `mean`, `any` and `all` reduce all the
  elements. They are methods, such as `a.sum()`, and NumPy functions, such as
  `numpy.max(a)`. `ufunc.reduce` with `axis=None` reduces all the elements too. Every
  process gets the same NumPy scalar. The halos don't count, and neither do the extra
  copies of a cloned array.
- **Reading an element:** `x = a[10, 10, 10]` gives the element to every process, as a
  NumPy scalar. Indices which select more than one element, such as `a[2:10]`, still
  raise `NotImplementedError`.
- **Tutorial figures:** the blocks of the locales, the tiles and halos of a locale, and
  the smoothing of the example. The docs build draws them with matplotlib, which joins the
  `docs` extra, from the package's own split of the arrays.

### Changed

- **`all()`** returns a `numpy.bool_`, as in NumPy. It raises `NotImplementedError`
  for an `axis` which leaves some of the axes, where it used to ignore `axis`.

### Fixed

- **Zero-size arrays:** creating a block or slab array with an axis of length 0, such as
  `zeros((0, 4))`, raised `ValueError`. Such arrays work in every distribution, as in
  NumPy.
- **Copies to empty locales:** `copyto` to an array with an empty locale, such as a `(2,)`
  array on 4 locales, raised `ValueError`.
- **Exit on a cluster:** at exit, the library frees the communicators which it created,
  before mpi4py finalizes MPI. With Open MPI 5.0.8 on two nodes, `MPI_Finalize` aborted
  when it freed them. The heap was corrupted in its hierarchical collectives (`coll/han`).

### Known limitations

- **Reading with an index** which selects more than one element, such as `a[2:10]`,
  raises `NotImplementedError`. Read the tile of a process with `rank_view_n`.
- **Reductions along an axis**, such as `a.sum(axis=0)`, raise `NotImplementedError`. So
  does the `where` argument of the reductions.
- **Assignment** with lists, arrays or `None` as indices raises `NotImplementedError`, and
  so does a `gndarray` value. To copy a whole array, use `copyto`.
- **C order only:** `order='F'` raises `NotImplementedError`.
- `reshape()`, `eye()` and `identity()` raise `NotImplementedError`.


## 0.1.0 - 2026-12-23

The first release on PyPI, as [mpi_ndarray](https://pypi.org/project/mpi-ndarray/). The
source of 2017 runs on current Python, NumPy and mpi4py again. A review of that source
found wrong results, hangs and leaks, which this release fixes.

### Requirements

- Python 3.10 or later, [NumPy](https://numpy.org/) 2.0 or later and
  [mpi4py](https://mpi4py.readthedocs.io/) 3.1 or later.
- [array_split](https://array-split.readthedocs.io/en/latest/) 0.7.0 or later and
  [psutil](https://pypi.org/project/psutil/) 4.3.0 or later.
- An MPI implementation of MPI-3 or later. The tests run on Linux, with MPICH and Open
  MPI.

### Added

- **Assignment to indices:** `a[10, 10, 10] = 1` and `a[2:10] = 5` set elements, as in
  NumPy. The indices are integers, slices and `...`. All the processes pass the same index
  and value.
- **The tile of a process:** `gndarray.rank_globale_slice_n` gives the globale indices of
  the elements of `rank_view_n`. The `rank_globale_slice_h` property includes the halo.
- **Benchmarks** of `copyto` and of halo updates, in `mpi_array.benchmarks`.
- **Documentation:** a tutorial and a complete API reference, at
  [Read the Docs](https://mpi-array.readthedocs.io/en/latest/) and
  [GitHub Pages](https://mpi-array.github.io/mpi_array/).
- **Tests on several processes:** `utils/run_mpi_tests.py` runs the tests on 1, 2, 4 and
  8 processes. A test which hangs makes every process print its stack trace. The tests run
  in GitHub Actions, with MPICH and Open MPI.

### Changed

- **Freeing memory:** when Python garbage collects an array, its memory is freed later, at
  a point which all the processes reach. Freeing it at once, a collective call, could
  hang. A program which ends with arrays allocated exits. Run with `python -m mpi4py`, it
  also exits after an unhandled exception on one process.
- **Copies and halo updates:** each locale plans only its own part of a copy, and caches
  the plan. The processes of a locale share the copying. With 256 locales, planning a 1-d
  copy took 1.8 seconds for each locale, and takes 0.16 milliseconds. With 1024 locales,
  planning the halo updates took 1.9 seconds, and takes 0.41 milliseconds.
- **Block distributions:** the default number of blocks along an axis is at most its
  length. A `(2, 1000000)` array over 16 locales is split 2 by 8, not 4 by 4, which left
  half of the locales empty.
- **Shapes:** `gndarray.shape` is a tuple of `int`. An `int` shape is the shape of a 1-d
  array, as in NumPy.
- **0-d arrays:** a block or slab distribution of a 0-d array is cloned, so every locale
  has a copy of its element. Creating one raised `ValueError` or `IndexError`.
- **Arguments:** `ones()` takes its positional arguments in the order of `zeros()`: shape,
  dtype, order. The `_like` functions use their `dtype` argument.
- **Package:** `mpi_array.copyto` is exported. The metadata is in `pyproject.toml`.
  The distribution is called `mpi_ndarray`: PyPI refuses `mpi_array`, as too similar
  to the name of another project, `mpiarray`. Programs import the package as
  `mpi_array`. Python 2 and Python 3 before 3.10 aren't supported.

### Fixed

- **Wrong results:**
  - Generalised ufuncs, such as `matmul`, were computed tile by tile. They raise
    `TypeError`.
  - Copies of `order='F'` arrays scrambled the elements. Creating such an array raises
    `NotImplementedError`.
  - Copies were wrong when MPI reordered the processes of a block distribution.
  - A ufunc could overwrite an input which another locale was still reading.
  - Copies of struct dtypes with padding lost their last element.
  - With one locale, `update()` could return before the other processes had written the
    halos.
  - `fill()` did nothing on 0-d arrays, and ufuncs with 0-d inputs or outputs raised.
- **Hangs and crashes:**
  - Creating an array hung when the locales had different numbers of processes.
  - An exception on one process, in a ufunc or elsewhere, hung the program.
  - Reading a view of a temporary array, such as `(a + 1).view_n`, could crash the
    program.
- **Leaks:** each ufunc with inputs from other locales leaked its copies of them, and
  copies didn't free their MPI data types.
- **Current software:**
  - The source of 2017 didn't import with NumPy 1.24 or later. With mpi4py 4, it couldn't
    create a block-distributed array.
  - With Open MPI 5, freeing arrays could crash. With MPICH 4.2, locales without elements
    hung.
  - `float16` arrays didn't work with MPICH 4.2 and Open MPI 4.1.
- **Other errors:**
  - `update()` of a cloned or single-locale array with a halo raised `AttributeError`.
  - `ndarray + gndarray` raised `AttributeError`.
  - Logging to a `logging.FileHandler` made array creation fail.

### Known limitations

- **Reading with an index**, such as `a[2:10]`, isn't implemented: it raises
  `NotImplementedError`. Read the tile of a process with `rank_view_n`.
- **Assignment** with lists, arrays or `None` as indices raises `NotImplementedError`, and
  so does a `gndarray` value. To copy a whole array, use `copyto`.
- **Reductions**, such as `numpy.sum(a)`, raise `TypeError`. The one reduction,
  `gndarray.all()`, ignores `axis` and returns one `bool`.
- **C order only:** `order='F'` raises `NotImplementedError`.
- `reshape()`, `eye()` and `identity()` raise `NotImplementedError`.
