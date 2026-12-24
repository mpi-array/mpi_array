(mpi_array-tutorial)=

# Smoothing an array with a halo

Smoothing an image sets each element to the mean of itself and its neighbours. When the
image is split between the processes of an MPI program, each process smooths its own
part. It reads the elements just outside its part from a _halo_: copies of the elements
around the part.

The example below smooths a `(200, 300)` image 10 times, on any number of processes. Each
step sets an element to the mean of 5 elements, with zeros outside the image:

```text
b[i, j] = (a[i, j] + a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1]) / 5
```


## How it works

The package splits the array between _locales_. A locale is a node by default, and its
processes share their part of the array in memory. Each process computes one _tile_ of
the part of its locale.

The halo of a tile holds the elements around it. Some are elements of the neighbouring
tiles, in the same memory. The others are copies of elements of the neighbouring locales,
which the `update()` method makes.

```text
the same NumPy image on every process
  -> mpi_array.array(image, distrib_type="block", halo=1): a block on each locale
  -> a.update(): the halos get copies of the elements of the neighbouring locales
  -> NumPy on each tile of a, with its halo, writes the tile of b
  -> b.update(), swap a and b, and repeat
```


## Locales, tiles and halos

### The globale array and the locales

The _globale_ array is the whole array, of shape `(200, 300)` in the example. Its indices
start at `(0, 0)`, and all the processes share them. Each locale holds its part in an
array of its own, the _locale array_.

A locale array holds the part of the locale and its halo. Its _locale indices_ start at
`(0, 0)` with the first element of the halo. Names ending in `_n` exclude the halo, and
names ending in `_h` include it.

```{eval-rst}
.. plot:: tutorial/figures.py blocks
   :caption: A ``(12, 18)`` array split in blocks between 4 locales, with the globale
      indices of each block. Each square is an element. The dashed outline is the locale
      array of locale 3: its block and its halo, 1 element wide. The halo stops at the
      edges of the array.
   :alt: A grid of 12 by 18 squares in 4 coloured blocks of 6 by 9, labelled locale 0 to
      locale 3 with their indices. A dashed outline surrounds the block of locale 3, and
      the row and the column before it.
```

The `locale_type` argument of the functions which create arrays sets the locales:

- **`"node"`**, the default: the processes of each node form a locale. They share the
  memory of their part, so the halos between their tiles need no copies. Use it for
  most programs.
- **`"process"`**: each process is a locale, with its own memory. Use it to try several
  locales on one computer.

### Views of the elements

Each process reads and writes the elements through NumPy views of its locale array:

| view            | elements                 | halo    |
| --------------- | ------------------------ | ------- |
| `a.view_n`      | the part of the locale   | without |
| `a.view_h`      | the part of the locale   | with    |
| `a.rank_view_n` | the tile of this process | without |
| `a.rank_view_h` | the tile of this process | with    |

The processes of a locale write their tiles at the same time, so each writes only to its
own tile.

```{eval-rst}
.. plot:: tutorial/figures.py locale_tiles
   :caption: The locale array of locale 3, ``a.view_h``. Its part, ``a.view_n``, is
      yellow, and its halo holds copies of elements of locales 0, 1 and 2. The 4 processes
      of the locale split the part into tiles. On process 0, ``a.rank_view_n`` is the
      solid outline, and ``a.rank_view_h`` the dashed one.
   :alt: A grid of 7 by 10 squares: a top row and a left column of pale squares, the
      halo, and 4 yellow tiles labelled process 0 to process 3. A solid outline surrounds
      the tile of process 0, and a dashed outline that tile and the squares around it.
```

To read one element of the globale array, `x = a[100, 150]` gives it to every process.
It is a collective call, so read many elements through the views instead.

The globale indices of the tile are `a.rank_globale_slice_n`, a `slice` for each axis.
With its halo, they are `a.rank_globale_slice_h`. So `a.rank_view_n` holds the elements
`image[a.rank_globale_slice_n]` of the image.

### Halos

The `halo` argument sets the width of the halos, in elements:

- `halo=1` gives the width for all the axes;
- `halo=(1, 0)` gives a width for each axis;
- `halo=((1, 1), (0, 2))` gives the widths of the low and high sides of each axis.

The halos stop at the edges of the globale array. A part or a tile on an edge has no halo
on that side. The example pads its tiles with zeros there.

`update()` copies the elements of the neighbouring locales into the halos of the locale
arrays. One process of each locale fetches them from the memory of the other locales,
without their help. MPI calls this _one-sided communication_, or _RMA_ (remote memory
access).

### Communicators

Each array has three MPI communicators, attributes of `a.locale_comms`:

| communicator        | processes                                                   | used for                                         |
| ------------------- | ----------------------------------------------------------- | ------------------------------------------------ |
| `peer_comm`         | all the processes of the array, `MPI.COMM_WORLD` by default | most collective calls, such as creating an array |
| `intra_locale_comm` | the processes of one locale                                 | sharing the memory of the locale                 |
| `inter_locale_comm` | one process of each locale, `MPI.COMM_NULL` on the others   | copying elements between the locales             |


## Choosing a distribution

The `distrib_type` argument sets how the locales split the array. With `L` locales:

| `distrib_type`    | each locale holds                                   | memory of a locale             | use it                                                                     |
| ----------------- | --------------------------------------------------- | ------------------------------ | -------------------------------------------------------------------------- |
| `"block"`         | a block, in a grid of locales                       | `1/L` of the array, and a halo | for most arrays; the default of `empty`, `zeros`, `ones` and `full`        |
| `"slab"`          | a slab: only the axis `axis` is split, 0 by default | `1/L` of the array, and a halo | when each locale needs the other axes whole, such as to compute along them |
| `"cloned"`        | all the elements                                    | the whole array                | for small arrays which every locale reads; the default of `array`          |
| `"single_locale"` | all the elements on locale 0, none on the others    | the whole array, on locale 0   | to collect an array on one locale, such as to save it to a file            |

The `dims` argument sets the grid of a block distribution: the number of locales along
each axis. A 0 lets the package choose, so `dims=(0, 1)` splits axis 0 only.

**Warning:** `array()` clones its input on every locale unless you pass a `distrib_type`.
A cloned `(20000, 20000)` array of `float64` takes 3.2 GB on each locale.


## Example: smoothing an image

The following `smooth.py` script smooths the image 10 times. Then it compares the result
with the same smoothing in NumPy:

```python
import numpy as np
from mpi4py import MPI
import mpi_array as mpia

# The same (200, 300) image on every process: a square of ones on zeros.
image = np.zeros((200, 300))
image[50:150, 100:200] = 1.0

# Split it in blocks between the locales, each with a halo 1 element wide.
a = mpia.array(image, distrib_type="block", halo=1)
# A second array, with the distribution, tiles and halo of a.
b = mpia.empty_like(a)


def mean5(t):
    """Returns the mean of each inner element of t and its 4 neighbours."""
    return (t[1:-1, 1:-1] + t[:-2, 1:-1] + t[2:, 1:-1] + t[1:-1, :-2] + t[1:-1, 2:]) / 5


def smooth(src, dst):
    """Smooths the tile of this process, from src into dst."""
    # The halo of the tile is 1 element wide, except on the edges of the globale
    # array: pad it with zeros there.
    pad = [
        (int(s.start == 0), int(s.stop == n))
        for s, n in zip(src.rank_globale_slice_n, src.shape)
    ]
    dst.rank_view_n[...] = mean5(np.pad(src.rank_view_h, pad))


a.update()  # Copies the elements of the neighbouring locales into the halos of a.
for step in range(10):
    smooth(a, b)
    b.update()  # Waits for all the tiles of b, and fills its halos.
    a, b = b, a

# The same smoothing in NumPy, of the whole image.
expected = image
for step in range(10):
    expected = mean5(np.pad(expected, 1))

# Compares a with expected, distributed like a.
ref = mpia.array(expected, comms_and_distrib=a.comms_and_distrib)
matches = (abs(a - ref) < 1e-12).all()
total = a.sum()  # The sum of all the elements, the same on every process.
comm = MPI.COMM_WORLD
if comm.rank == 0:
    print(
        f"processes: {comm.size}, locales: {a.num_locales}, total: {total:.1f},"
        f" matches NumPy: {matches}"
    )

mpia.free_all([a, b, ref])
```

Run it on 4 processes:

```sh
mpirun -n 4 python -m mpi4py smooth.py
```

On one computer, the 4 processes form one locale. The script prints:

```text
processes: 4, locales: 1, total: 10000.0, matches NumPy: True
```

The total stays that of the square of ones, `100 * 100`. Each step spreads the
elements over their neighbours, and none reaches the edges of the image in 10 steps.

To make each process a locale, add `locale_type="process"` to the call of `mpia.array()`.
The script then prints `locales: 4`, and `update()` copies halos between the processes.

```{eval-rst}
.. plot:: tutorial/figures.py smoothing
   :caption: Left, the image of the example, split between 4 locales, as with
      ``locale_type="process"`` on 4 processes. Right, the box after the 10 steps. The
      halos carry the smoothing across the border of locales 0 and 1.
   :alt: Two heatmaps. Left, a dark square on a white image, with dashed lines between 4
      quarters labelled locale 0 to locale 3, and a small box on the top edge of the
      square. Right, the box after the smoothing: the edge fades over a few rows, with no
      break at the dashed border.
```

The script follows four rules:

- **Every process passes the same `image` to `array()`.** Each process copies the
  elements of its tile from its own `image`.
- **`b` has the tiles of `a`.** `empty_like(a)` creates an array with the distribution
  and halo of `a`.
- **Each step reads `a` and writes `b`.** Writing to `a` would overwrite elements which a
  neighbour still reads as its halo.
- **`b.update()` follows the writes.** It waits until all the processes have written their
  tiles of `b`, then fills its halos.


## Reductions along an axis

The reductions are `sum`, `prod`, `min`, `max`, `mean`, `var`, `std`, `any` and `all`. They
are methods, as in NumPy, and NumPy functions such as `numpy.sum(a)` call them. Other NumPy
functions, such as `numpy.cumsum(a)` and `numpy.asarray(a)`, raise `TypeError`.

`if a == b:` raises `ValueError`, as in NumPy for arrays of more than one element. Write
`if (a == b).all():` instead, and every process takes the same branch.

Along all the axes, as in `a.sum()`, every process gets the same NumPy scalar. Along some of
them, as in `s = a.sum(axis=0)`, the result is a distributed array. Each locale holds the
reduction of its part, and the locales which differ only along the reduced axes hold copies.

```{eval-rst}
.. plot:: tutorial/figures.py axis_sum
   :caption: The sum along axis 0 of the ``(12, 18)`` array of the first figure,
      ``s = a.sum(axis=0)``, of shape ``(18,)``. Each locale holds the sums of the columns
      of its block. So locales 0 and 2 hold copies of ``s[0:9]``, and locales 1 and 3
      copies of ``s[9:18]``.
   :alt: The grid of 12 by 18 squares in 4 coloured blocks, labelled locale 0 to locale 3.
      Under it, two rows of 18 squares: the first in the colours of locales 0 and 1, the
      second in those of locales 2 and 3.
```

So the result broadcasts back against the array without copies between the locales. In
`d = a - a.mean(axis=0)`, each locale subtracts the means of its own columns.

The copies have the same bits. The first of the locales which hold the same elements
combines their partial results, then sends the result to the others. In the figure, locale
2 sends the sums of its columns to locale 0, which returns `s[0:9]`.

The reductions take the arguments of NumPy, such as `axis`, `keepdims`, `dtype`, `initial`
and `out`. Along an axis, they return new arrays: free them, or write into an existing array
with `out=`, as in `a.sum(axis=0, out=s)`. The array of `out` can have any distribution, and
one like `s` saves a copy.


## Collective calls and synchronisation

All the processes of an array make its _collective_ calls, in the same order. A process
which skips one leaves the others waiting forever. Launch with `python -m mpi4py`, so that
an exception on one process aborts all of them.

| call                                                                                       | collective over                                         |
| ------------------------------------------------------------------------------------------ | ------------------------------------------------------- |
| creating an array: `empty`, `zeros`, `ones`, `full`, `array`, `copy` and the `_like` forms | `peer_comm`                                             |
| `eye`, `identity` and `a.astype()`, which create arrays too                                | `peer_comm`                                             |
| ufuncs and operators, such as `mpia.sqrt(a)`, `a + b` and `numpy.add(a, b, out=c)`         | `peer_comm`                                             |
| `a.update()`, `a.initialise_windows()`, and reductions such as `a.sum(axis=0)`             | `peer_comm`                                             |
| reading an element, `x = a[i, j]`                                                          | `peer_comm`                                             |
| `copyto(dst, src)` and `dst.copyfrom(src)`                                                 | the `peer_comm` of `src`                                |
| `a.free()`, and the end of a `with` block                                                  | `peer_comm`                                             |
| `a[index] = value`, `a.fill(value)`, `a.fill_h(value)` and `a.intra_locale_barrier()`      | `intra_locale_comm`                                     |
| `a.locale_get(...)`, and the `free()` of its result                                        | `intra_locale_comm`                                     |
| `a.inter_locale_barrier()`                                                                 | `inter_locale_comm`; the other processes return at once |
| `a.peer_rank_get(...)`, and the views such as `a.rank_view_n`                              | not collective                                          |

Some of these calls wait for other processes:

- `update()`, `copyto()`, reading an element and the reductions, such as `a.sum()` and
  `a.sum(axis=0)`, wait for all the processes.
- A ufunc waits for the processes of each locale before it returns. When a locale reads
  elements of another locale, the ufunc waits for all the locales too.
- The functions which create an array and write its elements, such as `zeros()`, wait for
  the processes of each locale. So do `fill()` and assignments such as `a[2:10] = 5`.

The views don't wait, so:

- **After writing through a view, call `update()` or `intra_locale_barrier()`** before
  other processes read the elements. `update()` waits for all the processes, and
  `intra_locale_barrier()` for those of the locale.
- **Write the results to a second array.** After `update()`, a process which writes its
  tile can overwrite elements which a neighbour still reads as its halo.

The methods `locale_get()` and `peer_rank_get()` fetch a region of the globale array from
the locales which hold it. They leave the synchronisation to the caller, and their API
reference says when to wait. Before the first fetch, all the processes call
`a.initialise_windows()`.


## Freeing arrays

The memory of an array is freed in one of three ways:

- `a.free()` frees it at once.
- A `with` statement frees it at the end of the block, as in
  `with mpia.zeros((200, 300)) as a:`. When an exception leaves the block, the processes
  skip the free, because other processes may never reach it.
- The package frees a garbage-collected array once all the processes have released it.
  They agree on these frees every 32 new arrays, or after 64 MiB of new arrays. At exit,
  the package frees the arrays still allocated.

**Warning:** a view of an array is invalid once the array is freed with `free()`. Until
then, a view keeps the array alive: garbage collection doesn't free its memory.

Ufuncs and operators return new arrays, such as `a + 1`. Free them too, or write into an
existing array with `out=`.

The result of `locale_get()` is a view of the locale array, or a new array in shared
memory. In both cases, call its `free()` method on all the processes of the locale.


## Performance and memory

**Memory.** A `(20000, 20000)` array of `float64` takes 3.2 GB. Over 4 node locales, in a
2 by 2 grid, each holds 800 MB. A halo of 1 element adds 160 kB to each.

**The input of `array()`.** Each process holds all of the input of `array()`, so 48
processes on a node hold 48 copies. For a large array, create it with `empty()`, and let
each process write its own tile. For example, from a NumPy file:

```python
image = np.load("image.npy", mmap_mode="r")  # Maps the file, reads nothing yet.
a = mpia.empty(image.shape, dtype=image.dtype, halo=1)
a.rank_view_n[...] = image[a.rank_globale_slice_n]  # Reads the tile from the file.
a.update()
```

The assignment `a[...] = image` does the same, and writes the halos too: each process
reads its part of the file, halo included.

**Processes and shared memory.** NumPy computes a tile on one core, so a node needs a
process for each of its cores to use them all. The processes of a node locale share one
copy of their part, and `update()` copies halos only between locales.

**First calls.** These times are from a 4-core laptop with Open MPI 5.0, for
a `(2000, 2000)` array of `float64` (32 MB) on 4 processes:

- `zeros()` took 11 to 14 ms in one node locale. It allocates the memory which the
  processes of the locale share.
- `a + 1` took 12.6 ms, and `numpy.add(a, 1, out=b)` took 5 to 6 ms. The first creates
  a new array for its result.
- With 4 process locales, the first `update()` took about 3 ms and the later ones 1.6 ms.
  The first call creates the MPI _window_ of the array: memory which other processes
  reach with RMA. It also works out which elements to copy.
- The first `copyto()` between two distributions works out which elements to copy. The
  package keeps the result for the later copies between them.
- In one node locale, the first `a.sum(axis=0)` took 5 to 6 ms, and the later ones about
  2 ms. The first call works out where the result lives. With `out=`, it took 1.5 to 1.8 ms,
  about as long as `a.sum()`.


## Next steps

- The {doc}`introduction <../about/index>` says how to install the package, run programs
  and run the tests.
- The {doc}`API reference <../reference/index>` documents the arrays,
  {py:class}`~mpi_array.globale.gndarray`, and the functions which create them, in
  {py:mod}`mpi_array.globale_creation`.
- {py:func}`~mpi_array.comms.create_distribution` takes the arguments of the
  distributions: `distrib_type`, `locale_type`, `dims`, `axis` and `halo`.
- The benchmarks, in {py:mod}`mpi_array.benchmarks`, time the creation of arrays, the
  ufuncs, `copyto()` and the halo updates.
