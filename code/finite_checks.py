"""Finite checks quoted in the paper. Exact enumeration, standard library only, runs in seconds."""
import itertools, math
from collections import Counter


def strings_in_a_box(dims=(2, 3, 3)):
    """All mod-2 chains on a grid graph with boundary {corner, opposite corner}: Counter of their lengths."""
    V = list(itertools.product(*map(range, dims)))
    index, edges = {}, []
    for v in V:
        for a in range(3):
            w = tuple(x + (i == a) for i, x in enumerate(v))
            if w in V:
                index[frozenset((v, w))] = len(edges)
                edges.append((v, w))
    parent, order = {V[0]: None}, [V[0]]
    for v in order:
        for a, b in edges:
            for x, y in ((a, b), (b, a)):
                if x == v and y not in parent:
                    parent[y] = x
                    order.append(y)

    def path(v):
        m = 0
        while parent[v] is not None:
            m ^= 1 << index[frozenset((v, parent[v]))]
            v = parent[v]
        return m

    cycles = [c for c in ((1 << index[frozenset(e)]) ^ path(e[0]) ^ path(e[1]) for e in edges) if c]
    cur = path(V[-1])
    lengths = Counter({bin(cur).count("1"): 1})
    for g in range(1, 1 << len(cycles)):          # Gray code over the cycle space
        cur ^= cycles[(g & -g).bit_length() - 1]
        lengths[bin(cur).count("1")] += 1
    return len(cycles), lengths


def spin(x, y):
    return 1 if y >= x else -1                     # the staircase configuration


def ising_box(x0, y0, bias):
    """Energies of all 2^16 configurations equal to the staircase outside the 4x4 box with corner (x0, y0)."""
    box = [(x0 + i, y0 + j) for i in range(4) for j in range(4)]
    pos = {v: i for i, v in enumerate(box)}
    bonds = {frozenset(((x, y), (x + a, y + b))) for x, y in box for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    bonds = [tuple(b) for b in bonds]
    count = Counter()
    for m in range(1 << 16):
        s = lambda v: (1 if m >> pos[v] & 1 else -1) if v in pos else spin(*v)
        count[sum(s(a) != s(b) for a, b in bonds) + (bias and s((0, 0)) < 0)] += 1
    e0 = sum(spin(*a) != spin(*b) for a, b in bonds) + (bias and spin(0, 0) < 0)
    return e0, min(count), count[min(count)]


def bond_paths(R=12, r=5):
    """Each bond of the window lies on exactly one path, and each path has exactly one violated bond."""
    seen, violated = Counter(), Counter()
    for k in range(-R, R):
        for kind in "ab":
            for t in range(-R, R):
                x, y = k + t, k - t
                P = [(x, y), (x + 1, y), (x + 1, y - 1)] if kind == "a" else [(x, y), (x, y - 1), (x + 1, y - 1)]
                for a, b in zip(P, P[1:]):
                    seen[frozenset((a, b))] += 1
                    violated[kind, k] += spin(*a) != spin(*b)
    inner = [frozenset(((x, y), (x + a, y + 1 - a))) for x in range(-r, r + 1) for y in range(-r, r + 1) for a in (0, 1)]
    return all(seen[b] == 1 for b in inner), set(violated.values())


def free_spin_costs(r=5):
    out = set()
    for n in range(-r, r + 1):
        nb = [(n + 1, n - 1), (n - 1, n - 1), (n, n), (n, n - 2)]
        out.add(sum((spin(*w) != -spin(n, n - 1)) - (spin(*w) != spin(n, n - 1)) for w in nb))
    return out


def string_corner_costs(n=6):
    """Flux Z_2 string through (i,i,0),(i+1,i,0): cost of every subset of n corner moves, from the plaquette rule."""
    edge = lambda a, b: frozenset((a, b))
    g = []
    for i in range(-3, n + 3):
        g += [(i, i, 0), (i + 1, i, 0)]
    flux = {edge(a, b) for a, b in zip(g, g[1:])}
    squares = [{edge((i, i, 0), (i + 1, i, 0)), edge((i + 1, i, 0), (i + 1, i + 1, 0)),
                edge((i, i, 0), (i, i + 1, 0)), edge((i, i + 1, 0), (i + 1, i + 1, 0))} for i in range(n)]
    costs, configs = set(), set()
    for m in range(1 << n):
        f = set(flux)
        for i in range(n):
            if m >> i & 1:
                f ^= squares[i]
        costs.add(len(f) - len(flux))
        configs.add(frozenset(f))
    return costs, len(configs)


def one_dimensional(n):
    """Generators Z_v Z_{v+1} and Z_v Z_{v+1} Z_{v+2} on Z: middle triples of spin strings that no flip of the
    n interior spins improves (two frozen spins on each side)."""
    en = lambda s: sum(a != b for a, b in zip(s, s[1:])) + sum(a * b * c < 0 for a, b, c in zip(s, s[1:], s[2:]))
    best, rows = {}, []
    for s in itertools.product((1, -1), repeat=n + 4):
        k, e = (s[:2], s[-2:]), en(s)
        rows.append((k, e, s))
        best[k] = min(best.get(k, 99), e)
    mid = (n + 4) // 2
    return {s[mid - 1:mid + 2] for k, e, s in rows if e == best[k]}


if __name__ == "__main__":
    rank, h = strings_in_a_box()
    print("strings, 2x3x3 box: chains", 2 ** rank, "min length", min(h), "attained", h[min(h)],
          "monotone paths", math.factorial(5) // (1 * 2 * 2))
    assert (rank, min(h), h[min(h)]) == (16, 5, 30)
    for corner in ((-1, -1), (-2, -2)):
        free, biased = ising_box(*corner, False), ising_box(*corner, True)
        print("Ising, box at", corner, "(staircase energy, minimum, number of minimisers): no bias", free, "bias", biased)
        assert free == (8, 8, 70) and biased == (8, 8, 35)
    print("bond paths: each bond once", bond_paths()[0], "violated bonds per path", bond_paths()[1])
    assert bond_paths() == (True, {1})
    print("free spin costs", free_spin_costs())
    assert free_spin_costs() == {0}
    print("string corner moves: costs, number of configurations", string_corner_costs())
    assert string_corner_costs() == ({0}, 64)
    for n in (9, 13):
        print("one-dimensional model, n =", n, "surviving middle triples", one_dimensional(n))
        assert one_dimensional(n) == {(1, 1, 1)}
    print("ALL CHECKS PASS")
