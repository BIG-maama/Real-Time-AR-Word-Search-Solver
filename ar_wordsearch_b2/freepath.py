"""B2 - free-path words ("Wasla" style): every next letter is in one of the 8 neighbouring
cells of the previous one, and a cell is used only once in a path.

Method
  * a Trie holds all the words, so ONE backtracking search serves them all and a path is
    abandoned as soon as its letters are not the beginning of any word;
  * before the search, `_viable` marks (word position, cell) pairs from which the rest of the
    word can be spelled (ignoring the no-reuse rule). Dead ends are never entered.
  * all paths of a word are returned (WordMatch.cells = first, .alternatives = the others),
    the ones with the fewest turns first. direction is None: the path may bend.
  * tolerant search (only for words with no exact path, 5+ letters): ONE low-confidence cell
    may use its 2nd/3rd candidate. Free paths make false matches easy, so it is kept strict.
"""
from ar_wordsearch.contracts import ReadResult, WordMatch
from ar_wordsearch.search import _prepare

MAX_PATHS = 100          # paths kept per word
END = "$"


def _build_trie(words):
    root = {}
    for word in words:
        node = root
        for letter in word:
            node = node.setdefault(letter, {})
        node[END] = word
    return root


def _viable(word, allowed, neighbors):
    """sets[i] = cells that can hold word[i] and continue to the end of the word."""
    sets = [set() for _ in word]
    for i in range(len(word) - 1, -1, -1):
        for cell, letters in allowed.items():
            if word[i] in letters and (i == len(word) - 1 or any(n in sets[i + 1] for n in neighbors[cell])):
                sets[i].add(cell)
    return sets


def _search(words, allowed, top, neighbors, max_subs):
    """{word: [(path, substitutions, score), ...]} for all `words` in one pass."""
    viable = {}                                    # trie prefix -> cells that may come next
    for word in words:
        for i, cells in enumerate(_viable(word, allowed, neighbors)):
            viable.setdefault(word[:i + 1], set()).update(cells)

    found = {w: [] for w in words}
    seen = {w: set() for w in words}
    open_words = set(words)                        # words that may still receive paths
    path, used = [], set()

    def visit(cell, node, prefix, subs, score):
        letter = prefix[-1]
        subs += letter != top[cell]
        if subs > max_subs:
            return
        score += allowed[cell][letter]
        path.append(cell)
        used.add(cell)
        word = node.get(END)
        if word in open_words:
            key = min(tuple(path), tuple(reversed(path)))     # a palindrome is reported once
            if key not in seen[word]:
                seen[word].add(key)
                found[word].append((list(path), subs, score))
                if len(found[word]) >= MAX_PATHS:
                    open_words.discard(word)
        for nxt_letter, child in node.items():
            if nxt_letter == END:
                continue
            nxt_prefix = prefix + nxt_letter
            candidates = viable.get(nxt_prefix, ())
            for nxt in neighbors[cell]:
                if nxt in candidates and nxt not in used:
                    visit(nxt, child, nxt_prefix, subs, score)
        path.pop()
        used.discard(cell)

    for letter, child in _build_trie(words).items():
        for cell in sorted(viable.get(letter, ())):
            visit(cell, child, letter, 0, 0.0)
    return found


def _turns(path):
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    return sum(s != t for s, t in zip(steps, steps[1:]))


def search_paths(reading: ReadResult, words, tolerant=True):
    """Same input and output as search.search_words, but words may bend."""
    rows, cols = len(reading.cells), len(reading.cells[0])
    allowed_grid, top_grid, _ = _prepare(reading)
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    allowed = {(r, c): allowed_grid[r][c] for r, c in cells}
    top = {(r, c): top_grid[r][c] for r, c in cells}
    neighbors = {(r, c): [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                          if (dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols]
                 for r, c in cells}

    wanted = [w for w in words if w]
    exact_allowed = {cell: {top[cell]: allowed[cell][top[cell]]} for cell in cells}
    found = _search(wanted, exact_allowed, top, neighbors, 0)
    missing = [w for w in wanted if not found[w] and len(w) >= 5]
    doubtful = _search(missing, allowed, top, neighbors, 1) if tolerant and missing else {}

    results = []
    for word in words:
        hits, doubt = found.get(word) or [], False
        if not hits:
            hits, doubt = doubtful.get(word) or [], True
        if not hits:
            results.append(WordMatch(word, False, False, [], None))
            continue
        hits.sort(key=lambda h: (h[1], _turns(h[0]), -h[2], h[0]))
        results.append(WordMatch(word, True, doubt, hits[0][0], None, [h[0] for h in hits[1:]]))
    return results


def select_paths(matches, choice: int):
    """Copy of `matches` in which path number `choice` (cyclic) of every word is the shown one."""
    out = []
    for m in matches:
        if m.found and m.alternatives and m.direction is None:
            paths = [m.cells, *m.alternatives]
            k = choice % len(paths)
            m = WordMatch(m.word, True, m.doubtful, paths[k], None, paths[:k] + paths[k + 1:])
        out.append(m)
    return out
