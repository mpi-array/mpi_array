# Documentation style guide

These rules apply to the project's prose documentation:

- the README (`README.md`);
- the tutorial and the other pages in `docs/source/`;
- the docstrings and comments in the code, from which Sphinx builds the API
  reference.

Many older docstrings do not follow these rules yet. `.vale.ini` lists the modules
that do.

Readers are scientists and programmers who compute with large arrays on several
processes. Assume they know Python, NumPy and the basics of MPI: processes, ranks and
`mpirun`. Do not assume they know one-sided communication, shared memory windows or
this package's terms, such as locales and halos.

## 1. Jargon, MPI names and package terms

- **What happens to the array first, then the term.** Say what happens to the
  elements, the memory or the processes before naming the MPI call or the pattern.
  Then give the term, in italics, as its definition (see [Formatting](#5-formatting)).
  - _Avoid:_ "The copy uses passive-target RMA epochs on the peer window."
  - _Prefer:_ "Each process fetches the elements it needs from the memory of other
    processes, without their help. MPI calls this _one-sided communication_."
- **Explain acronyms and MPI names on first use.** Give each a short meaning:
  `RMA`, `PGAS`, `CMA`, `UCX`, window, epoch, fence and the like. Basics such as
  `MPI`, `NumPy`, `CPU`, process and rank need none.
- **Define the package's terms where a page first uses them.** For example, a
  _locale_ is a group of processes which share the memory of their part of an
  array. The _globale_ array is the whole array, and a _halo_ holds copies of the
  elements around a locale's part.
- **Say when to choose an option.** When listing options, give a one-sentence rule
  of thumb for each. For example: "Use a block distribution to split the elements
  between the locales. Use a cloned array when every locale needs all the
  elements."

## 2. Array, process and memory conventions

Don't leave assumptions about indices, processes and memory unsaid. Make them explicit:

- **Globale or locale indices.** Say whether an index, slice or extent is in the
  globale array or in the array of a locale. A locale's array includes its halo.
  Names ending in `_n` exclude the halo and names ending in `_h` include it
  (`shape_n`, `start_h`, `view_n`).
- **Order and shape.** Arrays are C order (row-major), the only order implemented.
  Give shapes as tuples, such as `(100, 100, 100)`, and say whether a shape is the
  globale one or a locale's.
- **Collective or not.** Say whether processes call a function together, and which
  ones. They are all the processes of the array (`peer_comm`), those of a locale
  (`intra_locale_comm`) or one of each locale (`inter_locale_comm`).
- **Synchronisation.** Say whether a function waits for the other processes, for
  example with a barrier, or leaves that to the caller.
- **Memory.** Say whether a function returns a view of a locale's memory or a new
  array, and who frees the memory. Say which dtypes it expects (`float64`,
  `uint16`).

## 3. Sentences

- **Lead with the reader's goal.** Start a section with what the reader wants to
  compute, copy or exchange. In a note for developers, start with what the code is
  for.
- **No throat-clearing openers.** Start with the content, not with a sentence about
  the page or section.
- **One idea per sentence, at most 22 words.** Split a sentence with several
  conditions into two or more. Use active voice: "The copy fetches the elements",
  not "The fetching of the elements is performed".
- **Concrete numbers, not relative abstractions.** Give a size, count or time a
  number. For example: "A `(1000, 1000, 1000)` array of `float64` takes 8 GB, so
  each of 4 locales holds 2 GB." Do not write "the array is large".
- **Subject first.** Start a clause with its subject, not with a comparison. A
  comparison placed first, with no comma, reads backwards (`MpiArray.Inverted`).
  Say what happens instead of a negated comparison such as `no faster`
  (`MpiArray.NoComparative`).

  <!-- vale MpiArray.Inverted = NO -->
  <!-- vale MpiArray.NoComparative = NO -->
  - _Avoid:_ "Its tiles are small, and smaller than 1000 elements they copy no
    faster."
  - _Prefer:_ "Its tiles are small, so splitting them below 1000 elements does not
    speed up the copy."

  <!-- vale MpiArray.Inverted = YES -->
  <!-- vale MpiArray.NoComparative = YES -->

- **Say the "so what".** After a limitation or an approximation, say what follows
  from it or what the reader should do.
- **No filler or vague phrases.** Vale's `MpiArray.Fluff` and `MpiArray.Vague` list
  them. Name the thing: "the array", "the locale", "memory", "seconds".

Before and after, for the tutorial:

<!-- vale MpiArray.SentenceLength = NO -->

- _Avoid:_ "A PGAS array partitions the globale index space into locale extents with halos which are exchanged with one-sided RMA over shared memory windows."
- _Prefer:_ "The package splits the array into parts, one for each node. The processes of a node share their part in memory. They fetch elements of the other parts from the nodes which hold them."

<!-- vale MpiArray.SentenceLength = YES -->

## 4. Structure by document type

**README.** What the package does (1–2 sentences), its features and how to install
it. Then one minimal example, and links to the documentation.

**Tutorial.** For a task, such as computing on an array with a halo:

1. what it does (1–2 sentences), as the problem it solves;
2. how it works: a short paragraph and a text flow, for example
   `numpy array -> mpi_array.array -> ufunc on each tile -> copyto`;
3. the data and conventions: shapes, dtypes, distributions and locales;
4. choosing an option: a table or short list comparing cost, memory and use;
5. a minimal working example: a script, how to launch it and what it prints;
6. performance and memory: processes, shared memory and what a first call costs;
7. next steps: links to other pages and the API reference.

**API reference.** Sphinx builds it from the docstrings (`docs/source/reference/`).
The docstring of each module lists its public objects in `autosummary` tables.

**Docstring.** For readers who have the code open:

1. a first line that says what the function does, in plain words;
2. whether it is collective, and over which processes (see
   [conventions](#2-array-process-and-memory-conventions));
3. how it works, if the code does not make that clear. Define the terms, then
   number the steps. Mark each step in the code with a comment such as `# step 1`;
4. the parameters, as Sphinx fields (`:type x:` and `:param x:`). Give shapes,
   dtypes and whether indices are globale or locale;
5. what is returned (`:rtype:` and `:return:`) and raised (`:raises:`), if the first
   line does not say.

Define a term in the module's docstring if several functions use it. Do the same for
an argument that several functions share. If a line is written for speed, or to
work around an MPI implementation, say so in a comment beside it.

<!-- vale MpiArray.SentenceLength = NO -->

- _Avoid:_ "Calcs isect of dst w/ src extent, rets (leftovers, updates) pair, see create_pair_extent_update."
- _Prefer:_ "Split the destination extent where it overlaps the source extent. Return the overlaps as updates, and the parts outside the source as left-overs."

<!-- vale MpiArray.SentenceLength = YES -->

## 5. Formatting

- **Defining terms.** Italicise a term once, in the sentence that defines it: "the
  processes which share the memory of a part form a _locale_". From then on, use it
  with that meaning and without italics.
- **Bold** marks a critical warning and the lead-in of a paragraph or list item. An
  example warning: "**Warning:** a view of an array is invalid once the array is
  freed."
- **Inline code** for functions (`copyto`), parameters (`distrib_type`), values
  (`"block"`), shapes (`(100, 100)`) and dtypes (`uint16`).
- **Paragraphs** of at most three sentences.
- **Bullets** suit parallel items: options, conditions, cases. Use prose to explain
  why. Number steps that happen in order.
- **Formulas** go in a fenced `text` block. A line starting with `+` or `-` would
  otherwise become a list item.
- **Docstrings** are reStructuredText. References use Sphinx roles, such as
  `` :func:`copyto` `` and `` :obj:`numpy.ndarray` ``. Code with variable parts uses
  `` :samp:`{a}.shape` ``. A defined term uses single asterisks, as in `*locale*`. An
  example or a formula is an indented block after `::`.
- **References resolve.** CI builds the docs with `sphinx-build -n -W`, which fails
  on a reference to an object which isn't documented.

## 6. Vale rules

[Vale](https://vale.sh) checks the README, the Markdown pages of `docs/` and the
Python modules listed in `.vale.ini`. It uses the project's own style, `MpiArray`
(`.vale/styles/MpiArray`). Pre-commit runs it on changed files, and the CI
lint job on all the files.

To check by hand, run `pre-commit run --all-files`. To run Vale itself, run
`vale sync` once, then `vale README.md docs mpi_array`. The sync installs the grammar
that finds docstrings and comments in Python files.

| rule                      | level                       | enforces                                                            |
| ------------------------- | --------------------------- | ------------------------------------------------------------------- |
| `MpiArray.Globale`        | error                       | "globale" for the whole array, not `global array` or `global shape` |
| `MpiArray.Vague`          | error                       | no vague phrases such as `what it covers`; name the thing           |
| `MpiArray.Fluff`          | error                       | no filler: `robust`, `leverage`, `seamless`, `utilise`, …           |
| `MpiArray.Openers`        | error                       | no openers such as `In this section` or `This page describes`       |
| `MpiArray.Inverted`       | error                       | no comparison before its subject, such as `smaller than 4 they`     |
| `MpiArray.NoComparative`  | error                       | no negated comparison such as `no faster`; say what happens         |
| `MpiArray.SentenceLength` | warning; error where listed | at most 22 words a sentence                                         |

`.vale.ini` lists the pages where `MpiArray.SentenceLength` is an error, and the
modules whose docstrings are checked. Add a page or a module there once it passes.
Vale doesn't check the text of inline code and code blocks. In a docstring, it counts a
reference such as `` :obj:`list` `` as two words. `MpiArray.Globale` is case-sensitive, so
the name of the project "Global Arrays" passes.

## 7. Review before committing

- Check every name, default, dtype and shape against the source.
- Say whether each function is collective, and over which processes.
- Flag any MPI name, acronym or package term not explained on first use.
- Check that examples say how to launch them (`mpirun -n 4 python -m mpi4py ...`)
  and what they print.
- Run pre-commit (or `vale`) and fix every error. Build the docs with
  `sphinx-build -n -W`.
