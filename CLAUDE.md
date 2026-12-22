# Writing documentation for mpi_array

These rules apply to the README, the pages in `docs/` and the docstrings. Readers are
scientists and programmers who compute with large arrays on several processes. Assume
they know Python, NumPy and the basics of MPI, but not this package's terms.

1. **Read `docs/STYLE_GUIDE.md` before writing or editing any documentation or
   docstring.**
2. **What happens to the array before MPI names.** Say what happens to the elements,
   the memory or the processes before naming the MPI call or the pattern.
3. **State conventions.** Say whether indices are globale or locale, and whether they
   include the halo (`_h`) or not (`_n`). Say whether a function is collective, over
   which processes, and who frees the memory.
4. **Short, active sentences** of at most 22 words; paragraphs of at most three
   sentences. Bullets are fine for parallel items.
5. **Define jargon in italics** where it is first used (`_locale_`), then use it with
   that meaning.
6. **Verify against the source.** Never invent signatures, defaults, dtypes or shapes;
   check the code. Docstring references must resolve under `sphinx-build -n -W`.
7. **Vale must pass.** Pre-commit runs Vale's `MpiArray` style (`.vale.ini`). Its rules
   are listed in section 6 of the style guide.

After drafting, review the page against section 7 of the style guide.
