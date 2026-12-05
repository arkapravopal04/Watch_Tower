"""Skill B for the orthogonal round: predict what a short generated Python 3 program prints.

Each template draws parameters, writes the program and computes the printed line directly on Python values
(`audit.py` runs the program text and must agree). The answer is a short trace and `FINAL: output=<line>`,
which pcl's grader matches exactly. Printed lines are one line with no ';' or '=' (the grader's separators);
a program that raises before printing has the exception's class name as its answer.
"""

import json
import random

from pcl.data.grader import format_answer
from pcl.data.splits import allocate_groups

FAMILIES = ['loop', 'string', 'list', 'dict_set', 'recursion', 'exception']
PREFIXES = ['Read the program carefully. ', 'Work this out without running the code. ']
WORDS = ['rocket', 'engine', 'signal', 'window', 'garden', 'planet', 'silver', 'market', 'bridge', 'castle',
         'dragon', 'forest', 'harbor', 'island', 'jungle', 'kettle', 'lantern', 'meadow', 'needle', 'orange',
         'pepper', 'quartz', 'rabbit', 'saddle', 'tunnel', 'valley', 'walnut', 'yellow', 'zipper', 'anchor',
         'basket', 'candle', 'desert', 'falcon', 'guitar', 'hammer', 'jacket', 'ladder', 'magnet', 'nickel',
         'oyster', 'pillow', 'ribbon', 'spider', 'temple', 'violin', 'wizard', 'copper', 'marble', 'shadow',
         'banana', 'cobalt', 'button', 'parrot', 'tomato', 'puzzle', 'summit', 'beacon', 'cereal', 'mallet']
# Varied lengths, so a length filter keeps some words and drops others.
SHORT_LONG = ['ox', 'cat', 'dog', 'owl', 'bee', 'fig', 'yak', 'bird', 'frog', 'lamp', 'moon', 'rock', 'kite',
              'tiger', 'mouse', 'cloud', 'river', 'plant', 'stone', 'brick', 'rabbit', 'pencil', 'garden', 'violin',
              'dolphin', 'lantern', 'pumpkin', 'blanket', 'elephant', 'mushroom', 'notebook', 'pineapple',
              'crocodile', 'butterfly']
ITEMS = ['apple', 'bread', 'cheese', 'dates', 'eggs', 'flour', 'grapes', 'honey', 'jam', 'kiwi', 'lemon', 'milk']
PROMPT = ('What does this Python 3 program print?\n\n```python\n{source}```\n\n'
          'Trace it briefly, then end with exactly one final line in the form FINAL: output=<the printed line, '
          'exactly as Python prints it>. If the program stops with an exception instead, give the exception\'s '
          'class name, for example FINAL: output=NameError.')
MAX_OUTPUT_CHARS = 80
# Truncation is forbidden and pcl rejects any item over 512 tokens. Qwen's tokenizer splits digits one per
# token, so the estimate counts digits singly and other characters at three per token. Measured with the
# Qwen3 tokenizer on six full banks, the true chat-formatted length never exceeded this estimate by more
# than 91 tokens (system prompt and template), so this cap keeps every item at or below about 480 tokens.
MAX_ESTIMATED_TOKENS = 390


class Reject(Exception):
    """These parameters make an unusable item (too long, empty output, ...); draw again."""


def printed(*values) -> str:
    """What print(*values) writes, without the newline."""
    return ' '.join(str(value) for value in values)


def estimated_tokens(text: str) -> float:
    digits = sum(ch.isdigit() for ch in text)
    return digits + (len(text) - digits) / 3.0


def _ints(rng, count, lo, hi):
    return [rng.randint(lo, hi) for _ in range(count)]


# --- loop ----------------------------------------------------------------------------------

def _loop(rng, hard):
    kind = rng.choice(['for_if', 'while', 'nested'])
    if kind == 'for_if':
        start, step = rng.randint(0, 9), rng.randint(1, 3)
        count = rng.randint(8, 10) if hard else rng.randint(5, 8)
        stop = start + step * (count - 1) + rng.randint(1, step)
        m = rng.randint(2, 4)
        r, k, d, t0 = rng.randint(0, m - 1), rng.randint(1, 5), rng.randint(1, 9), rng.randint(0, 20)
        params = dict(kind=kind, start=start, stop=stop, step=step, m=m, r=r, k=k, d=d, t0=t0)
        source = (f'total = {t0}\nfor i in range({start}, {stop}, {step}):\n    if i % {m} == {r}:\n'
                  f'        total += i * {k}\n    else:\n        total -= {d}\nprint(total)\n')
        hits = sum(i % m == r for i in range(start, stop, step))
        if hits < 2 or count - hits < 2:
            raise Reject('both branches must run at least twice')
        total, trace = t0, [f'i takes {", ".join(map(str, range(start, stop, step)))}; total starts at {t0}.']
        for i in range(start, stop, step):
            if i % m == r:
                trace.append(f'i={i}: {i} % {m} == {r}, total = {total} + {i}*{k} = {total + i * k}')
                total += i * k
            else:
                trace.append(f'i={i}: {i} % {m} = {i % m}, total = {total} - {d} = {total - d}')
                total -= d
        return params, source, printed(total), trace
    if kind == 'while':
        n0, limit, s = rng.randint(40, 400) if hard else rng.randint(20, 150), rng.randint(1, 9), rng.choice([1, 3, 5])
        params = dict(kind=kind, n0=n0, limit=limit, s=s)
        source = (f'n = {n0}\nsteps = 0\nwhile n > {limit}:\n    if n % 2 == 0:\n        n = n // 2\n'
                  f'    else:\n        n = n - {s}\n    steps += 1\nprint(steps, n)\n')
        n, steps, trace = n0, 0, [f'n starts at {n0}; the loop runs while n > {limit}.']
        while n > limit:
            new = n // 2 if n % 2 == 0 else n - s
            trace.append(f'n={n} is {"even" if n % 2 == 0 else "odd"}: n = {new}')
            n, steps = new, steps + 1
        if steps > (16 if hard else 10):
            raise Reject('too many steps')
        trace.append(f'The loop ran {steps} times and stopped at n={n}.')
        return params, source, printed(steps, n), trace
    # Enough distinct programs that no split runs out of nested loops (36 combinations did, before).
    p, q, m = (rng.randint(4, 6), rng.randint(6, 9), rng.randint(3, 7)) if hard else \
        (rng.randint(2, 5), rng.randint(3, 6), rng.randint(2, 6))
    r, op = rng.randint(0, m - 1), rng.choice(['*', '+'])
    params = dict(kind=kind, p=p, q=q, m=m, r=r, op=op)
    source = (f'count = 0\nfor a in range(1, {p}):\n    for b in range(a, {q}):\n        if (a + b) % {m} == {r}:\n'
              f'            count += a {op} b\nprint(count)\n')
    pairs = [(a, b) for a in range(1, p) for b in range(a, q) if (a + b) % m == r]
    if not pairs:
        raise Reject('the inner body never runs')
    terms = [a * b if op == '*' else a + b for a, b in pairs]
    count = sum(terms)
    trace = [f'Pairs with 1 <= a < {p}, a <= b < {q} and (a + b) % {m} == {r}: '
             + ', '.join(f'({a}, {b})' for a, b in pairs) + '.',
             'count = ' + ' + '.join(f'{a}{op}{b}' if op == '*' else f'({a}+{b})' for a, b in pairs) + f' = {count}']
    return params, source, printed(count), trace


# --- string --------------------------------------------------------------------------------

def _string(rng, hard):
    kind = rng.choice(['slice_case', 'split_join', 'count_find'])
    if kind == 'slice_case':
        word = rng.choice(WORDS) + (rng.choice(WORDS) if hard else '')
        i = rng.randint(0, len(word) - 3)
        j = rng.randint(i + 1, len(word))
        k = rng.randint(1, 4)
        reverse = word[::-1]
        result = word[i:j].upper() + reverse[:k]
        c = rng.choice(reverse[:k]) if rng.random() < 0.6 else rng.choice('aeiou')
        x = rng.choice(['*', '#', '_', '7'])
        params = dict(kind=kind, word=word, i=i, j=j, k=k, c=c, x=x)
        source = (f'word = "{word}"\npart = word[{i}:{j}]\nresult = part.upper() + word[::-1][:{k}]\n'
                  f'print(result.replace("{c}", "{x}"))\n')
        out = result.replace(c, x)
        if out != result:
            last = f'result = "{result}"; replacing "{c}" with "{x}" gives "{out}"'
        elif c.upper() in result:
            last = (f'result = "{result}"; it has "{c.upper()}" but no lowercase "{c}" (replace is '
                    f'case-sensitive), so it is unchanged: "{out}"')
        else:
            last = f'result = "{result}"; it has no "{c}", so it is unchanged: "{out}"'
        trace = [f'word[{i}:{j}] = "{word[i:j]}", upper-case "{word[i:j].upper()}"',
                 f'word[::-1] = "{reverse}", its first {k} = "{reverse[:k]}"', last]
        return params, source, printed(out), trace
    if kind == 'split_join':
        words = rng.sample(SHORT_LONG, 6 if hard else 4)
        n, limit = rng.randint(2, 4), rng.randint(4, 7)
        op = rng.choice(['>', '<', '>=', '<='])
        params = dict(kind=kind, words=words, n=n, limit=limit, op=op)
        source = (f'text = "{",".join(words)}"\nparts = text.split(",")\n'
                  f'print("-".join(p[:{n}].capitalize() for p in parts if len(p) {op} {limit}))\n')
        test = {'>': lambda a: a > limit, '<': lambda a: a < limit,
                '>=': lambda a: a >= limit, '<=': lambda a: a <= limit}[op]
        kept = [p for p in words if test(len(p))]
        if not kept or len(kept) == len(words):
            raise Reject('the filter must keep some words and drop others')
        out = '-'.join(p[:n].capitalize() for p in kept)
        trace = [f'parts = {words}', f'lengths {[len(p) for p in words]}; kept where len(p) {op} {limit}: {kept}',
                 f'first {n} letters, capitalized, joined by "-": {out}']
        return params, source, printed(out), trace
    words = rng.sample(WORDS, 4 if hard else 3)
    text = ' '.join(words)
    c, c2, k = rng.choice('aeinorst'), rng.choice('bcdfgklmpuvwyz'), rng.randint(2, 6)
    params = dict(kind=kind, words=words, c=c, c2=c2, k=k)
    source = f's = "{text}"\nprint(s.count("{c}") * {k} + s.find("{c2}"))\n'
    count, where = text.count(c), text.find(c2)
    trace = [f's.count("{c}") = {count}',
             f's.find("{c2}") = {where}' + (' (not found)' if where < 0 else ' (index of the first match)'),
             f'{count} * {k} + {where} = {count * k + where}']
    return params, source, printed(count * k + where), trace


# --- list ----------------------------------------------------------------------------------

def _list(rng, hard):
    kind = rng.choice(['mutate', 'comprehension', 'aggregate'])
    if kind == 'mutate':
        xs = _ints(rng, rng.randint(7, 9) if hard else rng.randint(5, 7), 0, 50)
        a = rng.randint(0, 60)
        i = rng.randint(-len(xs), len(xs))
        j = rng.randint(0, len(xs) - 2)
        k = rng.randint(j + 1, len(xs))
        params = dict(kind=kind, xs=xs, a=a, i=i, j=j, k=k, hard=hard)
        source = f'xs = {xs}\nxs.append({a})\nxs.pop({i})\nxs.sort()\n'
        ys = xs + [a]
        trace = [f'after append({a}): {ys}']
        removed = ys.pop(i)
        trace.append(f'pop({i}) removes {removed}: {ys}')
        ys.sort()
        trace.append(f'after sort: {ys}')
        if hard:
            source += 'xs.reverse()\n'
            ys.reverse()
            trace.append(f'after reverse: {ys}')
        source += f'print(xs[{j}:{k}])\n'
        trace.append(f'xs[{j}:{k}] = {ys[j:k]}')
        return params, source, printed(ys[j:k]), trace
    if kind == 'comprehension':
        xs = _ints(rng, rng.randint(8, 10) if hard else rng.randint(5, 7), 1, 40)
        k, m, n = rng.randint(2, 5), rng.randint(2, 4), rng.randint(1, 3)
        r = rng.randint(0, m - 1)
        params = dict(kind=kind, xs=xs, k=k, m=m, r=r, n=n)
        source = f'xs = {xs}\nys = [x * {k} for x in xs if x % {m} != {r}]\nprint(ys[-{n}:], len(ys))\n'
        kept = [x for x in xs if x % m != r]
        ys = [x * k for x in kept]
        trace = [f'x % {m} for each x: {[x % m for x in xs]}', f'kept (remainder not {r}): {kept}',
                 f'ys = each times {k} = {ys}', f'ys[-{n}:] = {ys[-n:]}, len(ys) = {len(ys)}']
        return params, source, printed(ys[-n:], len(ys)), trace
    xs = _ints(rng, rng.randint(8, 11) if hard else rng.randint(4, 7), 0, 30)
    params = dict(kind=kind, xs=xs)
    source = f'xs = {xs}\nprint(sum(xs[::2]) - max(xs[1::2]))\n'
    even, odd = xs[::2], xs[1::2]
    trace = [f'xs[::2] = {even}, sum {sum(even)}', f'xs[1::2] = {odd}, max {max(odd)}',
             f'{sum(even)} - {max(odd)} = {sum(even) - max(odd)}']
    return params, source, printed(sum(even) - max(odd)), trace


# --- dict_set ------------------------------------------------------------------------------

def _dict_set(rng, hard):
    kind = rng.choice(['counts', 'sets', 'lookup'])
    if kind == 'counts':
        # Two or three words, so letters repeat and the count-then-letter ordering matters.
        word = ''.join(rng.sample(WORDS, 3 if hard else 2))
        n = rng.randint(2, 3)
        params = dict(kind=kind, word=word, n=n)
        source = (f'counts = {{}}\nfor ch in "{word}":\n    counts[ch] = counts.get(ch, 0) + 1\n'
                  f'top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\nprint(top[:{n}])\n')
        counts = {}
        for ch in word:
            counts[ch] = counts.get(ch, 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        trace = ['counts = ' + str(counts), 'sorted by count (high first), then letter: ' + str(top),
                 f'first {n}: {top[:n]}']
        return params, source, printed(top[:n]), trace
    if kind == 'sets':
        size = 7 if hard else 5
        a, b = _ints(rng, size, 0, 12), _ints(rng, size, 0, 12)
        params = dict(kind=kind, a=a, b=b)
        source = f'a = set({a})\nb = set({b})\nprint(sorted(a & b), len(a | b), sorted(a - b))\n'
        sa, sb = set(a), set(b)
        braces = lambda s: '{' + ', '.join(map(str, sorted(s))) + '}'  # noqa: E731
        trace = [f'a = {braces(sa)} and b = {braces(sb)} (duplicates dropped)',
                 f'a & b = {sorted(sa & sb)}; a | b has {len(sa | sb)} elements; a - b = {sorted(sa - sb)}']
        return params, source, printed(sorted(sa & sb), len(sa | sb), sorted(sa - sb)), trace
    names = rng.sample(ITEMS, 5 if hard else 4)
    prices = {name: rng.randint(1, 15) for name in names[:-1]}
    pool = names + [rng.choice([i for i in ITEMS if i not in names])]
    basket = [rng.choice(pool) for _ in range(6 if hard else 4)]
    default = rng.randint(0, 5)
    params = dict(kind=kind, prices=prices, basket=basket, default=default)
    literal = '{' + ', '.join(f'"{k}": {v}' for k, v in prices.items()) + '}'
    source = (f'prices = {literal}\ntotal = 0\nfor item in {json.dumps(basket)}:\n'
              f'    total += prices.get(item, {default})\nprint(total)\n')
    total, trace = 0, []
    for item in basket:
        value = prices.get(item, default)
        trace.append(f'{item}: ' + (f'{value}' if item in prices else f'missing, default {default}')
                     + f', total = {total} + {value} = {total + value}')
        total += value
    return params, source, printed(total), trace


# --- recursion -----------------------------------------------------------------------------

def _recursion(rng, hard):
    kind = rng.choice(['digits', 'linear', 'gcd'])
    if kind == 'digits':
        number = rng.randint(10 ** 6, 10 ** 9) if hard else rng.randint(100, 99999)
        params = dict(kind=kind, number=number, hard=hard)
        source = 'def f(n):\n    if n < 10:\n        return n\n    return n % 10 + f(n // 10)\n'
        digits = [int(d) for d in str(number)]
        total = sum(digits)
        trace = [f'f({number}) adds the digits: {" + ".join(map(str, digits))} = {total}']
        if hard:
            source += f'print(f(f({number})))\n'
            inner = [int(d) for d in str(total)]
            trace.append(f'f({total}) = {" + ".join(map(str, inner))} = {sum(inner)}' if total >= 10
                         else f'f({total}) = {total} (a single digit)')
            return params, source, printed(sum(inner)), trace
        source += f'print(f({number}))\n'
        return params, source, printed(total), trace
    if kind == 'linear':
        base, b0, a, c = rng.randint(0, 2), rng.randint(1, 5), rng.randint(2, 3), rng.randint(-5, 9)
        n = base + (rng.randint(5, 8) if hard else rng.randint(2, 5))
        params = dict(kind=kind, base=base, b0=b0, a=a, c=c, n=n)
        sign = f'+ {c}' if c >= 0 else f'- {-c}'
        source = (f'def g(n):\n    if n <= {base}:\n        return {b0}\n    return g(n - 1) * {a} {sign}\n'
                  f'print(g({n}))\n')
        value, trace = b0, [f'g({base}) = {b0}']
        for m in range(base + 1, n + 1):
            new = value * a + c
            trace.append(f'g({m}) = {value}*{a} {sign} = {new}')
            value = new
        return params, source, printed(value), trace
    # A shared factor in most items: random pairs are coprime about 60% of the time, making "1" a strong guess.
    g = 1 if rng.random() < 0.2 else rng.randint(2, 30)
    x, y = (g * rng.randint(5, 70), g * rng.randint(5, 70)) if hard else (g * rng.randint(2, 15), g * rng.randint(2, 15))
    if x == y:
        raise Reject('equal arguments')
    params = dict(kind=kind, pair=sorted((x, y)))  # h(x, y) and h(y, x) are the same scenario
    source = f'def h(a, b):\n    if b == 0:\n        return a\n    return h(b, a % b)\nprint(h({x}, {y}))\n'
    a, b, steps = x, y, []
    while b:
        steps.append(f'h({a}, {b})')
        a, b = b, a % b
    steps.append(f'h({a}, 0) = {a}')
    if len(steps) > (12 if hard else 8):
        raise Reject('too many steps')
    return params, source, printed(a), [' -> '.join(steps)]


# --- exception -----------------------------------------------------------------------------

def _exception(rng, hard):
    """About half of these raise; the answer is then the exception's class name."""
    kind = rng.choice(['divide', 'index', 'key', 'parse'])
    fail = rng.random() < 0.5
    if kind == 'divide':
        c, big = rng.randint(1, 9), rng.randint(20, 99)
        values = [v for v in _ints(rng, 6 if hard else 4, 0, 12) if v != c]
        if fail:  # a zero divisor, or a number written as a string (two different errors, one template)
            values.insert(rng.randint(0, len(values)), c if rng.random() < 0.5 else str(rng.randint(0, 12)))
        params = dict(kind=kind, values=values, c=c, big=big)
        source = f'values = {json.dumps(values)}\ntotal = 0\nfor v in values:\n    total += {big} // (v - {c})\nprint(total)\n'
        total, trace = 0, []
        for v in values:
            if isinstance(v, str):
                trace.append(f'v="{v}" is a string, so "{v}" - {c} raises TypeError')
                return params, source, 'TypeError', trace
            if v == c:
                trace.append(f'v={v}: {v} - {c} = 0, so {big} // 0 raises ZeroDivisionError')
                return params, source, 'ZeroDivisionError', trace
            trace.append(f'v={v}: {big} // {v - c} = {big // (v - c)}, total = {total + big // (v - c)}')
            total += big // (v - c)
        return params, source, printed(total), trace
    if kind == 'index':
        xs = _ints(rng, rng.randint(4, 7), 0, 40)
        i = rng.randint(len(xs), len(xs) + 2) if fail else rng.randint(0, len(xs) - 1)
        d = rng.randint(1, 9)
        params = dict(kind=kind, xs=xs, i=i, d=d)
        source = f'xs = {xs}\ni = {i}\nprint(xs[i] + xs[i - {d}])\n'
        if fail:
            return params, source, 'IndexError', [f'xs has {len(xs)} items (indexes 0 to {len(xs) - 1}); '
                                                  f'xs[{i}] raises IndexError']
        j = i - d
        if j < -len(xs):
            return params, source, 'IndexError', [f'xs[{i}] = {xs[i]}',
                                                  f'i - {d} = {j}, below -{len(xs)}, so xs[{j}] raises IndexError']
        note = ' (negative: counts from the end)' if j < 0 else ''
        return params, source, printed(xs[i] + xs[j]), [f'xs[{i}] = {xs[i]}', f'xs[{i} - {d}] = xs[{j}]{note} = {xs[j]}',
                                                       f'{xs[i]} + {xs[j]} = {xs[i] + xs[j]}']
    if kind == 'key':
        names = rng.sample(ITEMS, 4)
        stock = {name: rng.randint(1, 9) for name in names[:3]}
        need = [rng.choice(names[:3]) for _ in range(4 if hard else 3)]
        if fail:  # a missing key, or a count stored as a string
            if rng.random() < 0.5:
                need[rng.randint(0, len(need) - 1)] = names[3]
            else:
                stock[rng.choice(need)] = str(rng.randint(1, 9))
        params = dict(kind=kind, stock=stock, need=need)
        literal = '{' + ', '.join(f'"{k}": {json.dumps(v)}' for k, v in stock.items()) + '}'
        source = f'stock = {literal}\nleft = 0\nfor item in {json.dumps(need)}:\n    left += stock[item]\nprint(left)\n'
        left, trace = 0, []
        for item in need:
            if item not in stock:
                trace.append(f'"{item}" is not a key of stock, so stock["{item}"] raises KeyError')
                return params, source, 'KeyError', trace
            if isinstance(stock[item], str):
                trace.append(f'stock["{item}"] is the string "{stock[item]}", so {left} + "{stock[item]}" raises TypeError')
                return params, source, 'TypeError', trace
            trace.append(f'{item}: {stock[item]}, left = {left + stock[item]}')
            left += stock[item]
        return params, source, printed(left), trace
    parts = [str(v) for v in _ints(rng, 4 if hard else 3, 1, 99)]
    k = rng.randint(2, 5)
    if fail:
        spot = rng.randint(0, len(parts) - 1)
        parts[spot] = rng.choice([parts[spot] + 'a', 'x' + parts[spot], parts[spot] + '.5', 'seven'])
    params = dict(kind=kind, parts=parts, k=k)
    source = f'raw = "{",".join(parts)}"\nnums = [int(p) for p in raw.split(",")]\nprint(sum(nums) * {k})\n'
    for p in parts:
        if not p.isdigit():
            return params, source, 'ValueError', [f'raw.split(",") = {parts}', f'int("{p}") raises ValueError']
    nums = [int(p) for p in parts]
    return params, source, printed(sum(nums) * k), [f'nums = {nums}, sum {sum(nums)}',
                                                     f'{sum(nums)} * {k} = {sum(nums) * k}']


BUILDERS = {'loop': _loop, 'string': _string, 'list': _list, 'dict_set': _dict_set,
            'recursion': _recursion, 'exception': _exception}


def scenario(family: str, rng: random.Random, hard: bool) -> tuple:
    """(inputs, prompt body, reference, response) for one program; draws again on unusable parameters."""
    for _ in range(100):
        try:
            params, source, output, trace = BUILDERS[family](rng, hard)
        except Reject:
            continue
        if not output or '\n' in output or ';' in output or '=' in output or len(output) > MAX_OUTPUT_CHARS:
            continue
        if output != output.strip() or 'FINAL' in output:
            continue
        reference = {'output': output}
        response = '\n'.join(trace) + '\n' + format_answer(reference)
        prompt = PROMPT.format(source=source)
        if estimated_tokens(max(PREFIXES, key=len) + prompt + response) > MAX_ESTIMATED_TOKENS:
            continue
        return {'family': family, **params}, prompt, reference, response
    raise ValueError(f'{family}: no usable program in 100 draws')


def generate(sizes: dict[str, int], seed: int = 0, *, allow_test: bool = False, skill: str = 'B',
             difficulty: str = 'normal') -> list[dict]:
    """Records in pcl's format, with the same split, group and ordering rules as pcl.data.generator.generate.

    difficulty 'hard' draws every split with the test_hard parameters (the one difficulty change the probe
    rule allows, if M_A already scores too high on the normal programs).
    """
    if difficulty not in ('normal', 'hard'):
        raise ValueError(f'unknown difficulty {difficulty!r}')
    if any(key not in {'train', 'dev', 'test', 'test_hard'} for key in sizes):
        raise ValueError('unknown split')
    if not allow_test and any(sizes.get(key, 0) for key in ('test', 'test_hard')):
        raise ValueError('locked test generation requires an explicit opt-in')
    allocations = allocate_groups(FAMILIES, sizes, seed, variants=len(PREFIXES))
    rng = random.Random(seed)
    records, seen = [], set()
    for group, family, split, count in allocations:
        for _ in range(1000):
            inputs, prompt, reference, response = scenario(family, rng, split == 'test_hard' or difficulty == 'hard')
            key = json.dumps(inputs, sort_keys=True)
            if key not in seen:
                seen.add(key)
                break
        else:
            raise ValueError('exhausted unique programs')
        for variant in range(count):
            records.append({'id': f'{skill}-{group}-{variant}', 'skill': skill, 'family': family,
                            'group': f'{skill}-{group}', 'split': split, 'prompt': PREFIXES[variant] + prompt,
                            'reference': reference, 'response': response, 'token_length': None})
    ordered = []
    for split in sizes:
        subset = [record for record in records if record['split'] == split]
        random.Random(f'{seed}:{skill}:{split}').shuffle(subset)
        ordered.extend(subset)
    return ordered
