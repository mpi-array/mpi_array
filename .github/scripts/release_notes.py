"""
Prints the release notes of a version, from its section of CHANGELOG.md:

    python .github/scripts/release_notes.py 0.1.0 CHANGELOG.md

The section is that of the heading which starts with the version, such as
``## 0.1.0 - 2026-12-23``. The notes are its lines after that heading. GitHub shows
each line break of release notes, so the lines of each paragraph and list item are
joined. The exit status is 1 when CHANGELOG.md has no section for the version.
"""
import re
import sys

#: A list item: a bullet, or a number followed by a period or a parenthesis.
_LIST_ITEM_RE = re.compile(r"([-*+]|\d+[.)])\s")


def section_lines(version, lines):
    """
    Returns the lines of the section of :samp:`{version}`, without its heading, or
    :samp:`None` when no heading of a section starts with :samp:`{version}`.
    """
    start = None
    for i, line in enumerate(lines):
        if line.startswith("## "):
            if start is not None:
                return lines[start:i]
            fields = line.split()
            if (len(fields) > 1) and (fields[1] == version):
                start = i + 1
    return None if start is None else lines[start:]


def is_block_start(stripped):
    """
    Returns whether a line, without its indentation, starts a block of Markdown: a
    heading, a list item, a table row, a quote or a code fence.
    """
    return \
        stripped.startswith(("#", "|", ">", "```")) \
        or \
        (_LIST_ITEM_RE.match(stripped) is not None)


def unwrap(lines):
    """
    Joins each line which continues a paragraph or a list item to the line before it.
    The lines of fenced code blocks are left as they are.
    """
    joined = []
    in_code = False
    # Whether the next line can continue the last line of joined.
    can_continue = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            joined.append(line)
            can_continue = False
        elif in_code or (not stripped):
            joined.append(line)
            can_continue = False
        elif can_continue and not is_block_start(stripped):
            joined[-1] = joined[-1].rstrip() + " " + stripped
        else:
            joined.append(line)
            # Paragraphs, list items and quotes continue, headings and table rows don't.
            can_continue = not stripped.startswith(("#", "|"))
    return joined


def main(argv=None):
    """
    Prints the release notes of the version given by the first argument, from the
    CHANGELOG.md given by the second.
    """
    version, file_name = sys.argv[1:] if argv is None else argv
    with open(file_name, encoding="utf-8") as changelog:
        lines = changelog.read().splitlines()
    section = section_lines(version, lines)
    if section is None:
        print(
            "%s has no section for %s, with a heading such as ## %s - YYYY-MM-DD."
            %
            (file_name, version, version),
            file=sys.stderr
        )
        return 1
    print("\n".join(unwrap(section)).strip("\n"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
