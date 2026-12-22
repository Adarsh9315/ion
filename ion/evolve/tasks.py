"""Execution-grounded Python task generator with strict train/eval split isolation.

Covers 7 verifiable categories across 3 difficulty tiers:
1. functions
2. algorithms
3. data_structures
4. boundary_conditions
5. error_handling
6. debugging
7. code_transformations
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

from ion.evolve.sandbox import execute_in_sandbox


CATEGORIES = (
    "functions",
    "algorithms",
    "data_structures",
    "boundary_conditions",
    "error_handling",
    "debugging",
    "code_transformations",
)


@dataclass(frozen=True)
class CodingTask:
    """A single verifiable programming task with provenance and deterministic tests."""

    task_id: str
    split: str  # "train_warmup" | "train_evolve" | "hidden_eval"
    category: str
    difficulty: int  # 1 (easy), 2 (medium), 3 (hard)
    entry_point: str
    prompt: str
    reference_solution: str
    test_cases: list[str]
    provenance_tag: str

    @property
    def provenance_hash(self) -> str:
        payload = f"{self.entry_point}::{self.prompt}::{self.reference_solution}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["provenance_hash"] = self.provenance_hash
        return d


def _make_task(
    task_id: str,
    split: str,
    category: str,
    difficulty: int,
    entry_point: str,
    prompt: str,
    reference_solution: str,
    test_cases: list[str],
    provenance_tag: str,
) -> CodingTask:
    return CodingTask(
        task_id=task_id,
        split=split,
        category=category,
        difficulty=difficulty,
        entry_point=entry_point,
        prompt=prompt.strip(),
        reference_solution=reference_solution.strip(),
        test_cases=test_cases,
        provenance_tag=provenance_tag,
    )


def _build_raw_tasks() -> list[CodingTask]:
    tasks: list[CodingTask] = []

    def add(
        split: str,
        category: str,
        difficulty: int,
        entry_point: str,
        prompt: str,
        solution: str,
        tests: list[str],
        tag: str,
    ) -> None:
        idx = len(tasks) + 1
        tasks.append(
            _make_task(
                task_id=f"ion_task_{idx:03d}_{entry_point}",
                split=split,
                category=category,
                difficulty=difficulty,
                entry_point=entry_point,
                prompt=prompt,
                reference_solution=solution,
                test_cases=tests,
                provenance_tag=tag,
            )
        )

    # =========================================================================
    # 1. FUNCTIONS (4 warmup, 12 evolve, 6 hidden_eval)
    # =========================================================================
    # Warmup (4)
    add(
        "train_warmup", "functions", 1, "square_diff",
        "Write `def square_diff(a: int, b: int) -> int:` returning a*a - b*b.",
        "def square_diff(a: int, b: int) -> int:\n    return a * a - b * b",
        ["assert fn(5, 3) == 16", "assert fn(2, 2) == 0", "assert fn(-3, 1) == 8"],
        "fn_arith_diff",
    )
    add(
        "train_warmup", "functions", 1, "count_vowels",
        "Write `def count_vowels(s: str) -> int:` counting 'aeiouAEIOU' characters in s.",
        "def count_vowels(s: str) -> int:\n    return sum(1 for ch in s if ch in 'aeiouAEIOU')",
        ["assert fn('hello') == 2", "assert fn('AEIOU') == 5", "assert fn('xyz') == 0", "assert fn('') == 0"],
        "fn_str_vowels",
    )
    add(
        "train_warmup", "functions", 2, "normalize_words",
        "Write `def normalize_words(s: str) -> list[str]:` stripping whitespace, lowercasing, and splitting words.",
        "def normalize_words(s: str) -> list[str]:\n    return [w.lower() for w in s.strip().split()]",
        ["assert fn('  Hello   WORLD ') == ['hello', 'world']", "assert fn('') == []"],
        "fn_str_norm",
    )
    add(
        "train_warmup", "functions", 2, "product_non_zero",
        "Write `def product_non_zero(nums: list[int]) -> int:` returning the product of all non-zero ints (1 if none).",
        "def product_non_zero(nums: list[int]) -> int:\n    res = 1\n    for x in nums:\n        if x != 0:\n            res *= x\n    return res",
        ["assert fn([2, 0, 3, 4]) == 24", "assert fn([0, 0]) == 1", "assert fn([]) == 1"],
        "fn_list_prod",
    )

    # Evolve (12: 4 d1, 4 d2, 4 d3)
    for k, mult in [(1, 2), (2, 3), (3, 5), (4, 7)]:
        fn_name = f"sum_multiples_of_{mult}"
        add(
            "train_evolve", "functions", 1, fn_name,
            f"Write `def {fn_name}(nums: list[int]) -> int:` returning the sum of elements divisible by {mult}.",
            f"def {fn_name}(nums: list[int]) -> int:\n    return sum(x for x in nums if x % {mult} == 0)",
            [
                f"assert fn([{mult}, {mult + 1}, {mult * 2}]) == {mult * 3}",
                "assert fn([1, 11]) == 0" if mult != 11 else "assert fn([1, 2]) == 0",
                "assert fn([]) == 0",
            ],
            f"fn_mult_{mult}",
        )
    add(
        "train_evolve", "functions", 2, "title_snake",
        "Write `def title_snake(s: str) -> str:` converting words separated by spaces into lowercase snake_case.",
        "def title_snake(s: str) -> str:\n    return '_'.join(w.lower() for w in s.strip().split())",
        ["assert fn('Hello World Test') == 'hello_world_test'", "assert fn('  Single  ') == 'single'", "assert fn('') == ''"],
        "fn_snake",
    )
    add(
        "train_evolve", "functions", 2, "filter_above_mean",
        "Write `def filter_above_mean(nums: list[float]) -> list[float]:` returning values strictly greater than the list mean.",
        "def filter_above_mean(nums: list[float]) -> list[float]:\n    if not nums:\n        return []\n    avg = sum(nums) / len(nums)\n    return [x for x in nums if x > avg]",
        ["assert fn([1, 2, 3, 4]) == [3, 4]", "assert fn([5, 5]) == []", "assert fn([]) == []"],
        "fn_above_mean",
    )
    add(
        "train_evolve", "functions", 2, "char_histogram",
        "Write `def char_histogram(s: str) -> dict[str, int]:` counting each non-space character in s.",
        "def char_histogram(s: str) -> dict[str, int]:\n    counts = {}\n    for ch in s:\n        if ch != ' ':\n            counts[ch] = counts.get(ch, 0) + 1\n    return counts",
        ["assert fn('ab a') == {'a': 2, 'b': 1}", "assert fn('   ') == {}"],
        "fn_char_hist",
    )
    add(
        "train_evolve", "functions", 2, "pairwise_sums",
        "Write `def pairwise_sums(nums: list[int]) -> list[int]:` returning sums of adjacent pairs [nums[i] + nums[i+1]].",
        "def pairwise_sums(nums: list[int]) -> list[int]:\n    return [nums[i] + nums[i + 1] for i in range(len(nums) - 1)]",
        ["assert fn([1, 2, 3, 4]) == [3, 5, 7]", "assert fn([9]) == []", "assert fn([]) == []"],
        "fn_pairwise",
    )
    add(
        "train_evolve", "functions", 3, "flatten_once",
        "Write `def flatten_once(nested: list[list[int]]) -> list[int]:` flattening one level of nested lists.",
        "def flatten_once(nested: list[list[int]]) -> list[int]:\n    return [item for sub in nested for item in sub]",
        ["assert fn([[1, 2], [], [3]]) == [1, 2, 3]", "assert fn([]) == []"],
        "fn_flatten",
    )
    add(
        "train_evolve", "functions", 3, "longest_common_prefix",
        "Write `def longest_common_prefix(words: list[str]) -> str:` returning the longest common prefix among words.",
        "def longest_common_prefix(words: list[str]) -> str:\n    if not words:\n        return ''\n    prefix = words[0]\n    for w in words[1:]:\n        while not w.startswith(prefix):\n            prefix = prefix[:-1]\n            if not prefix:\n                return ''\n    return prefix",
        ["assert fn(['flower', 'flow', 'flight']) == 'fl'", "assert fn(['dog', 'car']) == ''", "assert fn([]) == ''"],
        "fn_lcp",
    )
    add(
        "train_evolve", "functions", 3, "dedup_preserve_order",
        "Write `def dedup_preserve_order(items: list[int]) -> list[int]:` removing duplicates while preserving first-seen order.",
        "def dedup_preserve_order(items: list[int]) -> list[int]:\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out",
        ["assert fn([3, 1, 3, 2, 1]) == [3, 1, 2]", "assert fn([]) == []"],
        "fn_dedup_order",
    )
    add(
        "train_evolve", "functions", 3, "chunk_list",
        "Write `def chunk_list(items: list[int], size: int) -> list[list[int]]:` splitting items into chunks of length `size` (last chunk may be shorter; return [] if size <= 0).",
        "def chunk_list(items: list[int], size: int) -> list[list[int]]:\n    if size <= 0:\n        return []\n    return [items[i:i + size] for i in range(0, len(items), size)]",
        ["assert fn([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]", "assert fn([], 3) == []", "assert fn([1, 2], 0) == []"],
        "fn_chunk",
    )

    # Hidden Eval Functions (6: 2 d1, 2 d2, 2 d3)
    add(
        "hidden_eval", "functions", 1, "sum_odd_squares",
        "Write `def sum_odd_squares(nums: list[int]) -> int:` returning the sum of squares of odd integers in nums.",
        "def sum_odd_squares(nums: list[int]) -> int:\n    return sum(x * x for x in nums if x % 2 != 0)",
        ["assert fn([1, 2, 3, 4]) == 10", "assert fn([2, 4]) == 0", "assert fn([]) == 0"],
        "eval_fn_odd_sq",
    )
    add(
        "hidden_eval", "functions", 1, "count_uppercase",
        "Write `def count_uppercase(s: str) -> int:` returning the number of uppercase ASCII letters in s.",
        "def count_uppercase(s: str) -> int:\n    return sum(1 for ch in s if 'A' <= ch <= 'Z')",
        ["assert fn('AbC123xZ') == 3", "assert fn('hello') == 0", "assert fn('') == 0"],
        "eval_fn_upper",
    )
    add(
        "hidden_eval", "functions", 2, "camel_to_kebab",
        "Write `def camel_to_kebab(name: str) -> str:` converting camelCase or PascalCase to lowercase kebab-case.",
        "def camel_to_kebab(name: str) -> str:\n    out = []\n    for i, ch in enumerate(name):\n        if ch.isupper() and i > 0:\n            out.append('-')\n        out.append(ch.lower())\n    return ''.join(out)",
        ["assert fn('camelCaseWord') == 'camel-case-word'", "assert fn('PascalCase') == 'pascal-case'", "assert fn('') == ''"],
        "eval_fn_kebab",
    )
    add(
        "hidden_eval", "functions", 2, "running_averages",
        "Write `def running_averages(nums: list[float]) -> list[float]:` returning prefix averages at each index.",
        "def running_averages(nums: list[float]) -> list[float]:\n    total = 0.0\n    out = []\n    for i, x in enumerate(nums, 1):\n        total += x\n        out.append(total / i)\n    return out",
        ["assert fn([2.0, 4.0, 6.0]) == [2.0, 3.0, 4.0]", "assert fn([]) == []"],
        "eval_fn_run_avg",
    )
    add(
        "hidden_eval", "functions", 3, "interleave_lists",
        "Write `def interleave_lists(a: list[int], b: list[int]) -> list[int]:` interleaving elements from a and b, appending remaining elements from the longer list.",
        "def interleave_lists(a: list[int], b: list[int]) -> list[int]:\n    out = []\n    m = min(len(a), len(b))\n    for i in range(m):\n        out.append(a[i])\n        out.append(b[i])\n    out.extend(a[m:])\n    out.extend(b[m:])\n    return out",
        ["assert fn([1, 3], [2, 4, 5, 6]) == [1, 2, 3, 4, 5, 6]", "assert fn([], [7]) == [7]"],
        "eval_fn_interleave",
    )
    add(
        "hidden_eval", "functions", 3, "word_lengths_map",
        "Write `def word_lengths_map(sentence: str) -> dict[int, list[str]]:` grouping unique lowercase words by their length, preserving first-seen order within each length.",
        "def word_lengths_map(sentence: str) -> dict[int, list[str]]:\n    res = {}\n    seen = set()\n    for w in sentence.lower().split():\n        if w in seen:\n            continue\n        seen.add(w)\n        res.setdefault(len(w), []).append(w)\n    return res",
        ["assert fn('Hi to hi all') == {2: ['hi', 'to'], 3: ['all']}", "assert fn('') == {}"],
        "eval_fn_word_len_map",
    )

    # =========================================================================
    # 2. ALGORITHMS (4 warmup, 12 evolve, 6 hidden_eval)
    # =========================================================================
    add(
        "train_warmup", "algorithms", 1, "is_palindrome_clean",
        "Write `def is_palindrome_clean(s: str) -> bool:` checking if alphanumeric characters in s form a palindrome (case-insensitive).",
        "def is_palindrome_clean(s: str) -> bool:\n    cleaned = [ch.lower() for ch in s if ch.isalnum()]\n    return cleaned == cleaned[::-1]",
        ["assert fn('A man, a plan, a canal: Panama') is True", "assert fn('hello') is False", "assert fn('') is True"],
        "alg_palindrome",
    )
    add(
        "train_warmup", "algorithms", 1, "gcd_iter",
        "Write `def gcd_iter(a: int, b: int) -> int:` computing the non-negative greatest common divisor of a and b.",
        "def gcd_iter(a: int, b: int) -> int:\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a",
        ["assert fn(48, 18) == 6", "assert fn(0, 5) == 5", "assert fn(-12, 8) == 4"],
        "alg_gcd",
    )
    add(
        "train_warmup", "algorithms", 2, "binary_search_idx",
        "Write `def binary_search_idx(nums: list[int], target: int) -> int:` returning index of target in sorted nums or -1.",
        "def binary_search_idx(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        ["assert fn([1, 3, 5, 7, 9], 7) == 3", "assert fn([1, 3, 5], 2) == -1", "assert fn([], 1) == -1"],
        "alg_bsearch",
    )
    add(
        "train_warmup", "algorithms", 2, "two_sum_sorted",
        "Write `def two_sum_sorted(nums: list[int], target: int) -> tuple[int, int] | None:` returning 0-based indices (i, j) with i < j in sorted nums summing to target, or None.",
        "def two_sum_sorted(nums: list[int], target: int):\n    lo, hi = 0, len(nums) - 1\n    while lo < hi:\n        s = nums[lo] + nums[hi]\n        if s == target:\n            return (lo, hi)\n        if s < target:\n            lo += 1\n        else:\n            hi -= 1\n    return None",
        ["assert fn([1, 2, 4, 6, 10], 8) == (1, 3)", "assert fn([1, 2, 3], 10) is None"],
        "alg_two_sum",
    )

    # Evolve Algorithms (12)
    add(
        "train_evolve", "algorithms", 1, "is_prime_num",
        "Write `def is_prime_num(n: int) -> bool:` returning True iff integer n is prime.",
        "def is_prime_num(n: int) -> bool:\n    if n < 2:\n        return False\n    if n == 2:\n        return True\n    if n % 2 == 0:\n        return False\n    d = 3\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 2\n    return True",
        ["assert fn(2) is True", "assert fn(17) is True", "assert fn(1) is False", "assert fn(15) is False"],
        "alg_prime",
    )
    add(
        "train_evolve", "algorithms", 1, "fib_nth",
        "Write `def fib_nth(n: int) -> int:` returning the n-th Fibonacci number iteratively (fib(0)=0, fib(1)=1).",
        "def fib_nth(n: int) -> int:\n    if n <= 0:\n        return 0\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b",
        ["assert fn(0) == 0", "assert fn(1) == 1", "assert fn(7) == 13"],
        "alg_fib",
    )
    add(
        "train_evolve", "algorithms", 1, "find_second_largest",
        "Write `def find_second_largest(nums: list[int]) -> int | None:` returning the second largest distinct integer, or None if fewer than 2 distinct values.",
        "def find_second_largest(nums: list[int]):\n    uniq = sorted(set(nums), reverse=True)\n    return uniq[1] if len(uniq) >= 2 else None",
        ["assert fn([4, 1, 7, 7, 3]) == 4", "assert fn([5, 5]) is None", "assert fn([]) is None"],
        "alg_second_max",
    )
    add(
        "train_evolve", "algorithms", 1, "count_inversions_small",
        "Write `def count_inversions_small(nums: list[int]) -> int:` counting pairs (i, j) with i < j and nums[i] > nums[j].",
        "def count_inversions_small(nums: list[int]) -> int:\n    cnt = 0\n    n = len(nums)\n    for i in range(n):\n        for j in range(i + 1, n):\n            if nums[i] > nums[j]:\n                cnt += 1\n    return cnt",
        ["assert fn([2, 4, 1, 3, 5]) == 3", "assert fn([1, 2, 3]) == 0", "assert fn([]) == 0"],
        "alg_inversions",
    )
    add(
        "train_evolve", "algorithms", 2, "merge_sorted_lists",
        "Write `def merge_sorted_lists(a: list[int], b: list[int]) -> list[int]:` merging two sorted lists into one sorted list in linear time.",
        "def merge_sorted_lists(a: list[int], b: list[int]) -> list[int]:\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out",
        ["assert fn([1, 4, 6], [2, 3, 5]) == [1, 2, 3, 4, 5, 6]", "assert fn([], [1]) == [1]"],
        "alg_merge",
    )
    add(
        "train_evolve", "algorithms", 2, "rle_encode",
        "Write `def rle_encode(s: str) -> list[tuple[str, int]]:` returning run-length encoded (char, count) pairs.",
        "def rle_encode(s: str) -> list[tuple[str, int]]:\n    if not s:\n        return []\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append((cur, cnt))\n            cur, cnt = ch, 1\n    out.append((cur, cnt))\n    return out",
        ["assert fn('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]", "assert fn('') == []"],
        "alg_rle",
    )
    add(
        "train_evolve", "algorithms", 2, "max_subarray_kadane",
        "Write `def max_subarray_kadane(nums: list[int]) -> int:` returning maximum contiguous subarray sum (0 if empty).",
        "def max_subarray_kadane(nums: list[int]) -> int:\n    if not nums:\n        return 0\n    best = cur = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best",
        ["assert fn([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6", "assert fn([-5, -2]) == -2", "assert fn([]) == 0"],
        "alg_kadane",
    )
    add(
        "train_evolve", "algorithms", 2, "lower_bound_idx",
        "Write `def lower_bound_idx(nums: list[int], target: int) -> int:` returning the smallest index i in sorted nums where nums[i] >= target (len(nums) if all < target).",
        "def lower_bound_idx(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo",
        ["assert fn([1, 2, 2, 4], 2) == 1", "assert fn([1, 2], 5) == 2", "assert fn([], 0) == 0"],
        "alg_lower_bound",
    )
    add(
        "train_evolve", "algorithms", 3, "merge_intervals",
        "Write `def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:` merging overlapping closed intervals sorted by start.",
        "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not intervals:\n        return []\n    sorted_iv = sorted(intervals)\n    merged = [sorted_iv[0]]\n    for s, e in sorted_iv[1:]:\n        ps, pe = merged[-1]\n        if s <= pe:\n            merged[-1] = (ps, max(pe, e))\n        else:\n            merged.append((s, e))\n    return merged",
        ["assert fn([(1, 3), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]", "assert fn([]) == []"],
        "alg_intervals",
    )
    add(
        "train_evolve", "algorithms", 3, "climb_stairs_ways",
        "Write `def climb_stairs_ways(n: int) -> int:` returning ways to climb n stairs taking 1 or 2 steps (1 for n=0).",
        "def climb_stairs_ways(n: int) -> int:\n    if n <= 1:\n        return 1\n    a, b = 1, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b",
        ["assert fn(0) == 1", "assert fn(3) == 3", "assert fn(5) == 8"],
        "alg_stairs",
    )
    add(
        "train_evolve", "algorithms", 3, "longest_unique_substr",
        "Write `def longest_unique_substr(s: str) -> int:` returning the length of the longest substring without repeating characters.",
        "def longest_unique_substr(s: str) -> int:\n    last = {}\n    left = 0\n    best = 0\n    for right, ch in enumerate(s):\n        if ch in last and last[ch] >= left:\n            left = last[ch] + 1\n        last[ch] = right\n        best = max(best, right - left + 1)\n    return best",
        ["assert fn('abcabcbb') == 3", "assert fn('bbbbb') == 1", "assert fn('') == 0"],
        "alg_unique_substr",
    )
    add(
        "train_evolve", "algorithms", 3, "coin_change_min",
        "Write `def coin_change_min(coins: list[int], amount: int) -> int:` returning minimum coins needed for amount, or -1 if impossible.",
        "def coin_change_min(coins: list[int], amount: int) -> int:\n    if amount < 0:\n        return -1\n    dp = [amount + 1] * (amount + 1)\n    dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in coins:\n            if c > 0 and a >= c:\n                dp[a] = min(dp[a], dp[a - c] + 1)\n    return dp[amount] if dp[amount] <= amount else -1",
        ["assert fn([1, 2, 5], 11) == 3", "assert fn([2], 3) == -1", "assert fn([1], 0) == 0"],
        "alg_coin_change",
    )

    # Hidden Eval Algorithms (6)
    add(
        "hidden_eval", "algorithms", 1, "sieve_primes_up_to",
        "Write `def sieve_primes_up_to(n: int) -> list[int]:` returning all primes <= n in ascending order.",
        "def sieve_primes_up_to(n: int) -> list[int]:\n    if n < 2:\n        return []\n    is_p = [True] * (n + 1)\n    is_p[0] = is_p[1] = False\n    p = 2\n    while p * p <= n:\n        if is_p[p]:\n            for m in range(p * p, n + 1, p):\n                is_p[m] = False\n        p += 1\n    return [i for i, flag in enumerate(is_p) if flag]",
        ["assert fn(10) == [2, 3, 5, 7]", "assert fn(1) == []", "assert fn(2) == [2]"],
        "eval_alg_sieve",
    )
    add(
        "hidden_eval", "algorithms", 1, "are_anagrams",
        "Write `def are_anagrams(a: str, b: str) -> bool:` returning True iff a and b are anagrams ignoring spaces and case.",
        "def are_anagrams(a: str, b: str) -> bool:\n    ca = sorted(ch.lower() for ch in a if ch != ' ')\n    cb = sorted(ch.lower() for ch in b if ch != ' ')\n    return ca == cb",
        ["assert fn('Listen', 'Silent') is True", "assert fn('Dormitory', 'Dirty room') is True", "assert fn('cat', 'dog') is False"],
        "eval_alg_anagram",
    )
    add(
        "hidden_eval", "algorithms", 2, "majority_element",
        "Write `def majority_element(nums: list[int]) -> int | None:` returning the element appearing strictly more than len(nums)//2 times, or None.",
        "def majority_element(nums: list[int]):\n    if not nums:\n        return None\n    cand = None\n    cnt = 0\n    for x in nums:\n        if cnt == 0:\n            cand = x\n            cnt = 1\n        elif x == cand:\n            cnt += 1\n        else:\n            cnt -= 1\n    return cand if nums.count(cand) > len(nums) // 2 else None",
        ["assert fn([2, 2, 1, 1, 1, 2, 2]) == 2", "assert fn([1, 2, 3]) is None", "assert fn([]) is None"],
        "eval_alg_majority",
    )
    add(
        "hidden_eval", "algorithms", 2, "rotate_right",
        "Write `def rotate_right(nums: list[int], k: int) -> list[int]:` returning a new list rotated right by k positions.",
        "def rotate_right(nums: list[int], k: int) -> list[int]:\n    if not nums:\n        return []\n    k %= len(nums)\n    return nums[-k:] + nums[:-k] if k else list(nums)",
        ["assert fn([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]", "assert fn([], 3) == []", "assert fn([1, 2], 4) == [1, 2]"],
        "eval_alg_rotate",
    )
    add(
        "hidden_eval", "algorithms", 3, "min_window_sum_ge",
        "Write `def min_window_sum_ge(nums: list[int], target: int) -> int:` returning minimum length of a contiguous subarray of positive ints with sum >= target, or 0 if none.",
        "def min_window_sum_ge(nums: list[int], target: int) -> int:\n    left = 0\n    cur = 0\n    best = len(nums) + 1\n    for right, x in enumerate(nums):\n        cur += x\n        while cur >= target:\n            best = min(best, right - left + 1)\n            cur -= nums[left]\n            left += 1\n    return best if best <= len(nums) else 0",
        ["assert fn([2, 3, 1, 2, 4, 3], 7) == 2", "assert fn([1, 1, 1], 10) == 0", "assert fn([], 1) == 0"],
        "eval_alg_min_win",
    )
    add(
        "hidden_eval", "algorithms", 3, "edit_distance_str",
        "Write `def edit_distance_str(a: str, b: str) -> int:` computing Levenshtein edit distance between a and b.",
        "def edit_distance_str(a: str, b: str) -> int:\n    m, n = len(a), len(b)\n    dp = list(range(n + 1))\n    for i in range(1, m + 1):\n        prev = dp[0]\n        dp[0] = i\n        for j in range(1, n + 1):\n            cur = dp[j]\n            if a[i - 1] == b[j - 1]:\n                dp[j] = prev\n            else:\n                dp[j] = 1 + min(prev, dp[j], dp[j - 1])\n            prev = cur\n    return dp[n]",
        ["assert fn('kitten', 'sitting') == 3", "assert fn('', 'abc') == 3", "assert fn('a', 'a') == 0"],
        "eval_alg_levenshtein",
    )

    # =========================================================================
    # 3. DATA STRUCTURES (4 warmup, 12 evolve, 6 hidden_eval)
    # =========================================================================
    add(
        "train_warmup", "data_structures", 1, "invert_dict_unique",
        "Write `def invert_dict_unique(d: dict[str, int]) -> dict[int, str]:` swapping keys and values.",
        "def invert_dict_unique(d: dict[str, int]) -> dict[int, str]:\n    return {v: k for k, v in d.items()}",
        ["assert fn({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}", "assert fn({}) == {}"],
        "ds_invert_dict",
    )
    add(
        "train_warmup", "data_structures", 1, "stack_valid_parens",
        "Write `def stack_valid_parens(s: str) -> bool:` checking balanced '()', '[]', '{}' using a stack.",
        "def stack_valid_parens(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack",
        ["assert fn('([{}])') is True", "assert fn('([)]') is False", "assert fn('') is True"],
        "ds_parens",
    )
    add(
        "train_warmup", "data_structures", 2, "matrix_transpose",
        "Write `def matrix_transpose(mat: list[list[int]]) -> list[list[int]]:` returning the transpose of a rectangular matrix.",
        "def matrix_transpose(mat: list[list[int]]) -> list[list[int]]:\n    if not mat or not mat[0]:\n        return []\n    return [[mat[r][c] for r in range(len(mat))] for c in range(len(mat[0]))]",
        ["assert fn([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]", "assert fn([]) == []"],
        "ds_transpose",
    )
    add(
        "train_warmup", "data_structures", 2, "merge_count_dicts",
        "Write `def merge_count_dicts(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:` summing counts across two dicts.",
        "def merge_count_dicts(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:\n    out = dict(a)\n    for k, v in b.items():\n        out[k] = out.get(k, 0) + v\n    return out",
        ["assert fn({'x': 2, 'y': 1}, {'y': 3, 'z': 4}) == {'x': 2, 'y': 4, 'z': 4}", "assert fn({}, {}) == {}"],
        "ds_merge_counts",
    )

    # Evolve Data Structures (12)
    add(
        "train_evolve", "data_structures", 1, "group_by_first_char",
        "Write `def group_by_first_char(words: list[str]) -> dict[str, list[str]]:` grouping non-empty words by their lowercase first character.",
        "def group_by_first_char(words: list[str]) -> dict[str, list[str]]:\n    groups = {}\n    for w in words:\n        if w:\n            groups.setdefault(w[0].lower(), []).append(w)\n    return groups",
        ["assert fn(['Apple', 'ant', 'Ball']) == {'a': ['Apple', 'ant'], 'b': ['Ball']}", "assert fn([]) == {}"],
        "ds_group_char",
    )
    add(
        "train_evolve", "data_structures", 1, "set_symmetric_diff_sorted",
        "Write `def set_symmetric_diff_sorted(a: list[int], b: list[int]) -> list[int]:` returning sorted elements present in exactly one of a or b.",
        "def set_symmetric_diff_sorted(a: list[int], b: list[int]) -> list[int]:\n    return sorted(set(a) ^ set(b))",
        ["assert fn([1, 2, 3], [2, 3, 4]) == [1, 4]", "assert fn([], [1]) == [1]"],
        "ds_sym_diff",
    )
    add(
        "train_evolve", "data_structures", 1, "diagonal_sum",
        "Write `def diagonal_sum(mat: list[list[int]]) -> int:` returning the sum of main-diagonal elements of square matrix mat.",
        "def diagonal_sum(mat: list[list[int]]) -> int:\n    return sum(mat[i][i] for i in range(len(mat)))",
        ["assert fn([[1, 2], [3, 4]]) == 5", "assert fn([]) == 0"],
        "ds_diag",
    )
    add(
        "train_evolve", "data_structures", 1, "queue_sim",
        "Write `def queue_sim(ops: list[tuple[str, int]]) -> list[int]:` simulating FIFO queue ops ('push', x) and ('pop', 0), returning popped values (skip pop if empty).",
        "def queue_sim(ops: list[tuple[str, int]]) -> list[int]:\n    from collections import deque\n    q = deque()\n    out = []\n    for op, val in ops:\n        if op == 'push':\n            q.append(val)\n        elif op == 'pop' and q:\n            out.append(q.popleft())\n    return out",
        ["assert fn([('push', 1), ('push', 2), ('pop', 0), ('pop', 0), ('pop', 0)]) == [1, 2]"],
        "ds_queue",
    )
    add(
        "train_evolve", "data_structures", 2, "top_k_frequent",
        "Write `def top_k_frequent(nums: list[int], k: int) -> list[int]:` returning the k most frequent elements (ties broken by smaller value).",
        "def top_k_frequent(nums: list[int], k: int) -> list[int]:\n    if k <= 0:\n        return []\n    counts = {}\n    for x in nums:\n        counts[x] = counts.get(x, 0) + 1\n    ordered = sorted(counts.keys(), key=lambda x: (-counts[x], x))\n    return ordered[:k]",
        ["assert fn([1, 1, 2, 2, 3], 2) == [1, 2]", "assert fn([4, 4, 4, 1], 1) == [4]"],
        "ds_topk",
    )
    add(
        "train_evolve", "data_structures", 2, "eval_rpn",
        "Write `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation with '+', '-', '*' on integer tokens.",
        "def eval_rpn(tokens: list[str]) -> int:\n    stack = []\n    for tok in tokens:\n        if tok in ('+', '-', '*'):\n            b = stack.pop()\n            a = stack.pop()\n            if tok == '+':\n                stack.append(a + b)\n            elif tok == '-':\n                stack.append(a - b)\n            else:\n                stack.append(a * b)\n        else:\n            stack.append(int(tok))\n    return stack[-1] if stack else 0",
        ["assert fn(['2', '1', '+', '3', '*']) == 9", "assert fn(['5', '2', '-']) == 3"],
        "ds_rpn",
    )
    add(
        "train_evolve", "data_structures", 2, "nested_dict_get",
        "Write `def nested_dict_get(d: dict, path: list[str], default=None):` traversing nested dicts by keys in path, returning default if missing.",
        "def nested_dict_get(d: dict, path: list[str], default=None):\n    cur = d\n    for key in path:\n        if not isinstance(cur, dict) or key not in cur:\n            return default\n        cur = cur[key]\n    return cur",
        ["assert fn({'a': {'b': 5}}, ['a', 'b']) == 5", "assert fn({'a': 1}, ['a', 'b'], -1) == -1"],
        "ds_nested_get",
    )
    add(
        "train_evolve", "data_structures", 2, "adj_list_degrees",
        "Write `def adj_list_degrees(n: int, edges: list[tuple[int, int]]) -> list[int]:` computing undirected vertex degrees for nodes 0..n-1.",
        "def adj_list_degrees(n: int, edges: list[tuple[int, int]]) -> list[int]:\n    deg = [0] * n\n    for u, v in edges:\n        if 0 <= u < n and 0 <= v < n:\n            deg[u] += 1\n            if u != v:\n                deg[v] += 1\n    return deg",
        ["assert fn(4, [(0, 1), (1, 2), (1, 3)]) == [1, 3, 1, 1]", "assert fn(3, []) == [0, 0, 0]"],
        "ds_degrees",
    )
    add(
        "train_evolve", "data_structures", 3, "min_stack_trace",
        "Write `def min_stack_trace(ops: list[tuple[str, int]]) -> list[int]:` simulating ('push', x), ('pop', 0), ('min', 0) and returning results of 'min' queries.",
        "def min_stack_trace(ops: list[tuple[str, int]]) -> list[int]:\n    stack = []\n    mins = []\n    out = []\n    for op, val in ops:\n        if op == 'push':\n            stack.append(val)\n            mins.append(val if not mins else min(val, mins[-1]))\n        elif op == 'pop' and stack:\n            stack.pop()\n            mins.pop()\n        elif op == 'min' and mins:\n            out.append(mins[-1])\n    return out",
        ["assert fn([('push', 3), ('push', 1), ('min', 0), ('pop', 0), ('min', 0)]) == [1, 3]"],
        "ds_min_stack",
    )
    add(
        "train_evolve", "data_structures", 3, "bfs_shortest_hops",
        "Write `def bfs_shortest_hops(graph: dict[int, list[int]], start: int, goal: int) -> int:` returning shortest hop count from start to goal, or -1 if unreachable.",
        "def bfs_shortest_hops(graph: dict[int, list[int]], start: int, goal: int) -> int:\n    from collections import deque\n    if start == goal:\n        return 0\n    q = deque([(start, 0)])\n    seen = {start}\n    while q:\n        node, dist = q.popleft()\n        for nxt in graph.get(node, []):\n            if nxt == goal:\n                return dist + 1\n            if nxt not in seen:\n                seen.add(nxt)\n                q.append((nxt, dist + 1))\n    return -1",
        ["assert fn({0: [1, 2], 1: [3], 2: [3], 3: []}, 0, 3) == 2", "assert fn({0: [1]}, 0, 5) == -1"],
        "ds_bfs",
    )
    add(
        "train_evolve", "data_structures", 3, "group_anagrams_sorted",
        "Write `def group_anagrams_sorted(words: list[str]) -> list[list[str]]:` grouping anagrams together; each group sorted alphabetically and groups sorted by first element.",
        "def group_anagrams_sorted(words: list[str]) -> list[list[str]]:\n    buckets = {}\n    for w in words:\n        key = ''.join(sorted(w))\n        buckets.setdefault(key, []).append(w)\n    groups = [sorted(g) for g in buckets.values()]\n    return sorted(groups, key=lambda g: g[0])",
        ["assert fn(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]"],
        "ds_group_anagrams",
    )
    add(
        "train_evolve", "data_structures", 3, "lru_access_misses",
        "Write `def lru_access_misses(capacity: int, keys: list[int]) -> int:` counting cache misses for an LRU cache of given capacity.",
        "def lru_access_misses(capacity: int, keys: list[int]) -> int:\n    if capacity <= 0:\n        return len(keys)\n    from collections import OrderedDict\n    cache = OrderedDict()\n    misses = 0\n    for k in keys:\n        if k in cache:\n            cache.move_to_end(k)\n        else:\n            misses += 1\n            if len(cache) >= capacity:\n                cache.popitem(last=False)\n            cache[k] = True\n    return misses",
        ["assert fn(2, [1, 2, 1, 3, 2]) == 4", "assert fn(2, [1, 2, 1, 2]) == 2"],
        "ds_lru",
    )

    # Hidden Eval Data Structures (6)
    add(
        "hidden_eval", "data_structures", 1, "invert_dict_grouped",
        "Write `def invert_dict_grouped(d: dict[str, int]) -> dict[int, list[str]]:` mapping each value to a sorted list of keys having that value.",
        "def invert_dict_grouped(d: dict[str, int]) -> dict[int, list[str]]:\n    out = {}\n    for k, v in d.items():\n        out.setdefault(v, []).append(k)\n    for v in out:\n        out[v].sort()\n    return out",
        ["assert fn({'b': 1, 'a': 1, 'c': 2}) == {1: ['a', 'b'], 2: ['c']}", "assert fn({}) == {}"],
        "eval_ds_invert_group",
    )
    add(
        "hidden_eval", "data_structures", 1, "row_column_sums",
        "Write `def row_column_sums(mat: list[list[int]]) -> tuple[list[int], list[int]]:` returning (row_sums, col_sums) for a rectangular matrix.",
        "def row_column_sums(mat: list[list[int]]) -> tuple[list[int], list[int]]:\n    if not mat or not mat[0]:\n        return ([], [])\n    rows = [sum(r) for r in mat]\n    cols = [sum(mat[r][c] for r in range(len(mat))) for c in range(len(mat[0]))]\n    return (rows, cols)",
        ["assert fn([[1, 2, 3], [4, 5, 6]]) == ([6, 15], [5, 7, 9])", "assert fn([]) == ([], [])"],
        "eval_ds_rc_sums",
    )
    add(
        "hidden_eval", "data_structures", 2, "daily_wait_days",
        "Write `def daily_wait_days(temps: list[int]) -> list[int]:` returning days until a strictly warmer temperature for each day (0 if none).",
        "def daily_wait_days(temps: list[int]) -> list[int]:\n    res = [0] * len(temps)\n    stack = []\n    for i, t in enumerate(temps):\n        while stack and temps[stack[-1]] < t:\n            prev = stack.pop()\n            res[prev] = i - prev\n        stack.append(i)\n    return res",
        ["assert fn([73, 74, 75, 71, 69, 72, 76, 73]) == [1, 1, 4, 2, 1, 1, 0, 0]", "assert fn([]) == []"],
        "eval_ds_monostack",
    )
    add(
        "hidden_eval", "data_structures", 2, "count_connected_components",
        "Write `def count_connected_components(n: int, edges: list[tuple[int, int]]) -> int:` counting connected components in an undirected graph with nodes 0..n-1.",
        "def count_connected_components(n: int, edges: list[tuple[int, int]]) -> int:\n    adj = [[] for _ in range(n)]\n    for u, v in edges:\n        adj[u].append(v)\n        adj[v].append(u)\n    seen = [False] * n\n    comps = 0\n    for i in range(n):\n        if not seen[i]:\n            comps += 1\n            stack = [i]\n            seen[i] = True\n            while stack:\n                cur = stack.pop()\n                for nxt in adj[cur]:\n                    if not seen[nxt]:\n                        seen[nxt] = True\n                        stack.append(nxt)\n    return comps",
        ["assert fn(5, [(0, 1), (1, 2), (3, 4)]) == 2", "assert fn(3, []) == 3"],
        "eval_ds_cc",
    )
    add(
        "hidden_eval", "data_structures", 3, "topo_sort_kahn",
        "Write `def topo_sort_kahn(n: int, edges: list[tuple[int, int]]) -> list[int]:` returning a valid topological ordering of 0..n-1 (tie-breaking smaller node first), or [] if a cycle exists.",
        "def topo_sort_kahn(n: int, edges: list[tuple[int, int]]) -> list[int]:\n    import heapq\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    heap = [i for i in range(n) if indeg[i] == 0]\n    heapq.heapify(heap)\n    order = []\n    while heap:\n        u = heapq.heappop(heap)\n        order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                heapq.heappush(heap, v)\n    return order if len(order) == n else []",
        ["assert fn(4, [(0, 1), (0, 2), (1, 3), (2, 3)]) == [0, 1, 2, 3]", "assert fn(2, [(0, 1), (1, 0)]) == []"],
        "eval_ds_topo",
    )
    add(
        "hidden_eval", "data_structures", 3, "trie_prefix_matches",
        "Write `def trie_prefix_matches(words: list[str], prefixes: list[str]) -> list[int]:` returning for each prefix the count of words starting with that prefix.",
        "def trie_prefix_matches(words: list[str], prefixes: list[str]) -> list[int]:\n    root = {}\n    for w in words:\n        node = root\n        for ch in w:\n            node = node.setdefault(ch, {'_cnt': 0})\n            node['_cnt'] += 1\n    out = []\n    for p in prefixes:\n        node = root\n        ok = True\n        for ch in p:\n            if ch not in node:\n                ok = False\n                break\n            node = node[ch]\n        out.append(node['_cnt'] if ok and p else (len(words) if p == '' else 0))\n    return out",
        ["assert fn(['app', 'apple', 'bat'], ['ap', 'apple', 'z', '']) == [2, 1, 0, 3]"],
        "eval_ds_trie",
    )

    # =========================================================================
    # 4. BOUNDARY CONDITIONS (4 warmup, 12 evolve, 6 hidden_eval)
    # =========================================================================
    add(
        "train_warmup", "boundary_conditions", 1, "clamp_int",
        "Write `def clamp_int(val: int, lo: int, hi: int) -> int:` clamping val into [lo, hi].",
        "def clamp_int(val: int, lo: int, hi: int) -> int:\n    return max(lo, min(hi, val))",
        ["assert fn(5, 0, 10) == 5", "assert fn(-3, 0, 10) == 0", "assert fn(15, 0, 10) == 10", "assert fn(0, 0, 0) == 0"],
        "bc_clamp",
    )
    add(
        "train_warmup", "boundary_conditions", 1, "safe_mean",
        "Write `def safe_mean(nums: list[float]) -> float:` returning the arithmetic mean or 0.0 for empty input.",
        "def safe_mean(nums: list[float]) -> float:\n    return sum(nums) / len(nums) if nums else 0.0",
        ["assert fn([2.0, 4.0]) == 3.0", "assert fn([]) == 0.0", "assert fn([7.0]) == 7.0"],
        "bc_safe_mean",
    )
    add(
        "train_warmup", "boundary_conditions", 2, "slice_window",
        "Write `def slice_window(items: list[int], start: int, length: int) -> list[int]:` clamping negative start to 0 and non-positive length to [].",
        "def slice_window(items: list[int], start: int, length: int) -> list[int]:\n    if length <= 0 or not items:\n        return []\n    s = max(0, start)\n    return items[s : s + length]",
        ["assert fn([1, 2, 3, 4], -2, 2) == [1, 2]", "assert fn([1, 2], 1, 0) == []", "assert fn([1, 2], 5, 3) == []"],
        "bc_slice",
    )
    add(
        "train_warmup", "boundary_conditions", 2, "first_and_last",
        "Write `def first_and_last(items: list[int]) -> tuple[int, int] | None:` returning (first, last) or None if empty (handles singleton list).",
        "def first_and_last(items: list[int]):\n    if not items:\n        return None\n    return (items[0], items[-1])",
        ["assert fn([10, 20, 30]) == (10, 30)", "assert fn([42]) == (42, 42)", "assert fn([]) is None"],
        "bc_first_last",
    )

    # Evolve Boundary Conditions (12)
    for lo_v, hi_v in [(0, 100), (-10, 10), (1, 10), (0, 1)]:
        fn_n = f"in_closed_range_{abs(lo_v)}_{hi_v}"
        add(
            "train_evolve", "boundary_conditions", 1, fn_n,
            f"Write `def {fn_n}(x: int) -> bool:` returning True iff {lo_v} <= x <= {hi_v}.",
            f"def {fn_n}(x: int) -> bool:\n    return {lo_v} <= x <= {hi_v}",
            [f"assert fn({lo_v}) is True", f"assert fn({hi_v}) is True", f"assert fn({lo_v - 1}) is False", f"assert fn({hi_v + 1}) is False"],
            f"bc_range_{lo_v}_{hi_v}",
        )
    add(
        "train_evolve", "boundary_conditions", 2, "pad_right_list",
        "Write `def pad_right_list(items: list[int], target_len: int, pad_val: int = 0) -> list[int]:` padding or truncating to exact target_len (>=0).",
        "def pad_right_list(items: list[int], target_len: int, pad_val: int = 0) -> list[int]:\n    if target_len <= 0:\n        return []\n    if len(items) >= target_len:\n        return list(items[:target_len])\n    return list(items) + [pad_val] * (target_len - len(items))",
        ["assert fn([1, 2], 4, -1) == [1, 2, -1, -1]", "assert fn([1, 2, 3], 2) == [1, 2]", "assert fn([1], 0) == []"],
        "bc_pad_right",
    )
    add(
        "train_evolve", "boundary_conditions", 2, "safe_min_max",
        "Write `def safe_min_max(nums: list[int]) -> tuple[int, int] | None:` returning (min, max) or None if empty.",
        "def safe_min_max(nums: list[int]):\n    if not nums:\n        return None\n    return (min(nums), max(nums))",
        ["assert fn([3, -1, 5]) == (-1, 5)", "assert fn([4]) == (4, 4)", "assert fn([]) is None"],
        "bc_min_max",
    )
    add(
        "train_evolve", "boundary_conditions", 2, "trim_zeros",
        "Write `def trim_zeros(nums: list[int]) -> list[int]:` removing leading and trailing zeros.",
        "def trim_zeros(nums: list[int]) -> list[int]:\n    l, r = 0, len(nums) - 1\n    while l <= r and nums[l] == 0:\n        l += 1\n    while r >= l and nums[r] == 0:\n        r -= 1\n    return nums[l : r + 1]",
        ["assert fn([0, 0, 1, 0, 2, 0]) == [1, 0, 2]", "assert fn([0, 0]) == []", "assert fn([]) == []"],
        "bc_trim_zeros",
    )
    add(
        "train_evolve", "boundary_conditions", 2, "ceil_div",
        "Write `def ceil_div(a: int, b: int) -> int:` computing ceiling division for positive b (or 0 if b <= 0).",
        "def ceil_div(a: int, b: int) -> int:\n    if b <= 0:\n        return 0\n    return -(-a // b)",
        ["assert fn(7, 3) == 3", "assert fn(6, 3) == 2", "assert fn(0, 5) == 0", "assert fn(-7, 3) == -2", "assert fn(5, 0) == 0"],
        "bc_ceil_div",
    )
    add(
        "train_evolve", "boundary_conditions", 3, "nth_from_end",
        "Write `def nth_from_end(items: list[int], n: int) -> int | None:` returning the 1-based n-th item from the end, or None if n <= 0 or n > len(items).",
        "def nth_from_end(items: list[int], n: int):\n    if n <= 0 or n > len(items):\n        return None\n    return items[-n]",
        ["assert fn([10, 20, 30], 1) == 30", "assert fn([10, 20, 30], 3) == 10", "assert fn([10], 0) is None", "assert fn([], 1) is None"],
        "bc_nth_end",
    )
    add(
        "train_evolve", "boundary_conditions", 3, "wrap_index",
        "Write `def wrap_index(idx: int, length: int) -> int | None:` wrapping any integer idx into [0, length-1], or None if length <= 0.",
        "def wrap_index(idx: int, length: int):\n    if length <= 0:\n        return None\n    return idx % length",
        ["assert fn(-1, 5) == 4", "assert fn(7, 5) == 2", "assert fn(0, 0) is None", "assert fn(0, 1) == 0"],
        "bc_wrap_idx",
    )
    add(
        "train_evolve", "boundary_conditions", 3, "merge_sorted_bounded",
        "Write `def merge_sorted_bounded(a: list[int], b: list[int], limit: int) -> list[int]:` returning at most `limit` smallest elements from sorted a and b.",
        "def merge_sorted_bounded(a: list[int], b: list[int], limit: int) -> list[int]:\n    if limit <= 0:\n        return []\n    i = j = 0\n    out = []\n    while len(out) < limit and (i < len(a) or j < len(b)):\n        if j >= len(b) or (i < len(a) and a[i] <= b[j]):\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    return out",
        ["assert fn([1, 5], [2, 3, 6], 3) == [1, 2, 3]", "assert fn([1], [2], 0) == []", "assert fn([], [], 5) == []"],
        "bc_merge_bound",
    )
    add(
        "train_evolve", "boundary_conditions", 3, "truncate_ellipsis",
        "Write `def truncate_ellipsis(s: str, max_len: int) -> str:` truncating s to max_len; if truncated and max_len >= 3, end with '...'.",
        "def truncate_ellipsis(s: str, max_len: int) -> str:\n    if max_len <= 0:\n        return ''\n    if len(s) <= max_len:\n        return s\n    if max_len < 3:\n        return s[:max_len]\n    return s[: max_len - 3] + '...'",
        ["assert fn('hello world', 8) == 'hello...'", "assert fn('hi', 5) == 'hi'", "assert fn('abcdef', 2) == 'ab'", "assert fn('abc', 0) == ''"],
        "bc_trunc_ellipsis",
    )

    # Hidden Eval Boundary Conditions (6)
    add(
        "hidden_eval", "boundary_conditions", 1, "safe_ratio",
        "Write `def safe_ratio(num: float, den: float) -> float:` returning num/den or 0.0 when den == 0.",
        "def safe_ratio(num: float, den: float) -> float:\n    return num / den if den != 0 else 0.0",
        ["assert fn(10.0, 2.0) == 5.0", "assert fn(5.0, 0.0) == 0.0", "assert fn(0.0, 0.0) == 0.0"],
        "eval_bc_ratio",
    )
    add(
        "hidden_eval", "boundary_conditions", 1, "bounded_step",
        "Write `def bounded_step(pos: int, delta: int, size: int) -> int:` moving pos by delta clamped to [0, max(0, size - 1)].",
        "def bounded_step(pos: int, delta: int, size: int) -> int:\n    if size <= 0:\n        return 0\n    return max(0, min(size - 1, pos + delta))",
        ["assert fn(2, 5, 5) == 4", "assert fn(1, -5, 5) == 0", "assert fn(0, 3, 0) == 0"],
        "eval_bc_step",
    )
    add(
        "hidden_eval", "boundary_conditions", 2, "window_slices",
        "Write `def window_slices(items: list[int], width: int) -> list[list[int]]:` returning sliding windows of length width (empty if width <= 0 or width > len(items)).",
        "def window_slices(items: list[int], width: int) -> list[list[int]]:\n    if width <= 0 or width > len(items):\n        return []\n    return [items[i : i + width] for i in range(len(items) - width + 1)]",
        ["assert fn([1, 2, 3, 4], 2) == [[1, 2], [2, 3], [3, 4]]", "assert fn([1, 2], 3) == []", "assert fn([1], 0) == []"],
        "eval_bc_windows",
    )
    add(
        "hidden_eval", "boundary_conditions", 2, "median_safe",
        "Write `def median_safe(nums: list[float]) -> float | None:` returning the median of nums, or None if empty.",
        "def median_safe(nums: list[float]):\n    if not nums:\n        return None\n    s = sorted(nums)\n    m = len(s) // 2\n    if len(s) % 2 == 1:\n        return float(s[m])\n    return (s[m - 1] + s[m]) / 2.0",
        ["assert fn([3, 1, 2]) == 2.0", "assert fn([1, 2, 3, 4]) == 2.5", "assert fn([]) is None"],
        "eval_bc_median",
    )
    add(
        "hidden_eval", "boundary_conditions", 3, "strip_matching_quotes",
        "Write `def strip_matching_quotes(s: str) -> str:` stripping one outer pair of matching single or double quotes only if len(s) >= 2 and both ends match.",
        "def strip_matching_quotes(s: str) -> str:\n    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('\"', \"'\"):\n        return s[1:-1]\n    return s",
        ["assert fn('\"hello\"') == 'hello'", "assert fn(\"'x'\") == 'x'", "assert fn('\"') == '\"'", "assert fn('\"abc') == '\"abc'"],
        "eval_bc_quotes",
    )
    add(
        "hidden_eval", "boundary_conditions", 3, "split_midpoint",
        "Write `def split_midpoint(items: list[int]) -> tuple[list[int], list[int]]:` splitting items into (left, right) where left gets ceil(n/2) elements.",
        "def split_midpoint(items: list[int]) -> tuple[list[int], list[int]]:\n    mid = (len(items) + 1) // 2\n    return (items[:mid], items[mid:])",
        ["assert fn([1, 2, 3]) == ([1, 2], [3])", "assert fn([1, 2, 3, 4]) == ([1, 2], [3, 4])", "assert fn([]) == ([], [])", "assert fn([9]) == ([9], [])"],
        "eval_bc_split",
    )

    # =========================================================================
    # 5. ERROR HANDLING (4 warmup, 12 evolve, 6 hidden_eval)
    # =========================================================================
    add(
        "train_warmup", "error_handling", 1, "require_positive",
        "Write `def require_positive(n: int) -> int:` returning n if n > 0, else raising ValueError.",
        "def require_positive(n: int) -> int:\n    if n <= 0:\n        raise ValueError('n must be positive')\n    return n",
        ["assert fn(5) == 5", "try:\n    fn(0)\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eh_pos",
    )
    add(
        "train_warmup", "error_handling", 1, "strict_divide",
        "Write `def strict_divide(a: float, b: float) -> float:` returning a / b, raising ZeroDivisionError when b == 0.",
        "def strict_divide(a: float, b: float) -> float:\n    if b == 0:\n        raise ZeroDivisionError('division by zero')\n    return a / b",
        ["assert fn(9, 3) == 3.0", "try:\n    fn(1, 0)\n    raise AssertionError('FailedToRaise')\nexcept ZeroDivisionError:\n    pass"],
        "eh_div",
    )
    add(
        "train_warmup", "error_handling", 2, "parse_int_strict",
        "Write `def parse_int_strict(s: str) -> int:` converting s to int; raise TypeError if s is not str, ValueError if invalid.",
        "def parse_int_strict(s: str) -> int:\n    if not isinstance(s, str):\n        raise TypeError('expected str')\n    return int(s.strip())",
        [
            "assert fn(' 42 ') == 42",
            "try:\n    fn(123)\n    raise AssertionError('FailedToRaise')\nexcept TypeError:\n    pass",
            "try:\n    fn('abc')\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass",
        ],
        "eh_parse_int",
    )
    add(
        "train_warmup", "error_handling", 2, "get_required_key",
        "Write `def get_required_key(mapping: dict, key: str):` returning mapping[key] or raising KeyError if missing and TypeError if mapping is not a dict.",
        "def get_required_key(mapping: dict, key: str):\n    if not isinstance(mapping, dict):\n        raise TypeError('mapping must be dict')\n    if key not in mapping:\n        raise KeyError(key)\n    return mapping[key]",
        [
            "assert fn({'k': 1}, 'k') == 1",
            "try:\n    fn({}, 'k')\n    raise AssertionError('FailedToRaise')\nexcept KeyError:\n    pass",
            "try:\n    fn([], 'k')\n    raise AssertionError('FailedToRaise')\nexcept TypeError:\n    pass",
        ],
        "eh_req_key",
    )

    # Evolve Error Handling (12)
    add(
        "train_evolve", "error_handling", 1, "require_non_empty_str",
        "Write `def require_non_empty_str(s: str) -> str:` raising TypeError if not str and ValueError if stripped string is empty.",
        "def require_non_empty_str(s: str) -> str:\n    if not isinstance(s, str):\n        raise TypeError('must be str')\n    stripped = s.strip()\n    if not stripped:\n        raise ValueError('empty string')\n    return stripped",
        [
            "assert fn(' ok ') == 'ok'",
            "try:\n    fn(5)\n    raise AssertionError('FailedToRaise')\nexcept TypeError:\n    pass",
            "try:\n    fn('   ')\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass",
        ],
        "eh_non_empty",
    )
    add(
        "train_evolve", "error_handling", 1, "checked_sqrt",
        "Write `def checked_sqrt(x: float) -> float:` returning x ** 0.5, raising ValueError if x < 0.",
        "def checked_sqrt(x: float) -> float:\n    if x < 0:\n        raise ValueError('negative input')\n    return x ** 0.5",
        ["assert fn(9.0) == 3.0", "assert fn(0.0) == 0.0", "try:\n    fn(-1.0)\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eh_sqrt",
    )
    add(
        "train_evolve", "error_handling", 1, "require_even",
        "Write `def require_even(n: int) -> int:` raising ValueError if n is odd.",
        "def require_even(n: int) -> int:\n    if n % 2 != 0:\n        raise ValueError('must be even')\n    return n",
        ["assert fn(4) == 4", "try:\n    fn(3)\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eh_even",
    )
    add(
        "train_evolve", "error_handling", 1, "safe_index_checked",
        "Write `def safe_index_checked(items: list, idx: int):` returning items[idx] for 0 <= idx < len(items), raising IndexError otherwise.",
        "def safe_index_checked(items: list, idx: int):\n    if idx < 0 or idx >= len(items):\n        raise IndexError('index out of range')\n    return items[idx]",
        ["assert fn(['a', 'b'], 1) == 'b'", "try:\n    fn(['a'], -1)\n    raise AssertionError('FailedToRaise')\nexcept IndexError:\n    pass"],
        "eh_idx",
    )
    add(
        "train_evolve", "error_handling", 2, "validate_port",
        "Write `def validate_port(port: int) -> int:` raising TypeError if not int (or is bool) and ValueError if not in 1..65535.",
        "def validate_port(port: int) -> int:\n    if isinstance(port, bool) or not isinstance(port, int):\n        raise TypeError('port must be int')\n    if not (1 <= port <= 65535):\n        raise ValueError('port out of range')\n    return port",
        [
            "assert fn(8080) == 8080",
            "try:\n    fn(True)\n    raise AssertionError('FailedToRaise')\nexcept TypeError:\n    pass",
            "try:\n    fn(0)\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass",
        ],
        "eh_port",
    )
    add(
        "train_evolve", "error_handling", 2, "average_checked",
        "Write `def average_checked(nums: list[float]) -> float:` raising ValueError on empty list and TypeError if any item is not int/float (excluding bool).",
        "def average_checked(nums: list[float]) -> float:\n    if not nums:\n        raise ValueError('empty list')\n    for x in nums:\n        if isinstance(x, bool) or not isinstance(x, (int, float)):\n            raise TypeError('non-numeric item')\n    return sum(nums) / len(nums)",
        [
            "assert fn([2, 4]) == 3.0",
            "try:\n    fn([])\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass",
            "try:\n    fn(['a'])\n    raise AssertionError('FailedToRaise')\nexcept TypeError:\n    pass",
        ],
        "eh_avg",
    )
    add(
        "train_evolve", "error_handling", 2, "parse_csv_ints",
        "Write `def parse_csv_ints(line: str) -> list[int]:` parsing comma-separated integers; return [] for blank line, raise ValueError on any non-integer token.",
        "def parse_csv_ints(line: str) -> list[int]:\n    if not line.strip():\n        return []\n    return [int(part.strip()) for part in line.split(',')]",
        ["assert fn('1, 2, -3') == [1, 2, -3]", "assert fn('  ') == []", "try:\n    fn('1, x')\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eh_csv_ints",
    )
    add(
        "train_evolve", "error_handling", 2, "factorial_checked",
        "Write `def factorial_checked(n: int) -> int:` raising TypeError if not int (or bool) and ValueError if n < 0.",
        "def factorial_checked(n: int) -> int:\n    if isinstance(n, bool) or not isinstance(n, int):\n        raise TypeError('n must be int')\n    if n < 0:\n        raise ValueError('n must be >= 0')\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res",
        ["assert fn(5) == 120", "assert fn(0) == 1", "try:\n    fn(-1)\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eh_fact",
    )
    add(
        "train_evolve", "error_handling", 3, "parse_kv_pair",
        "Write `def parse_kv_pair(entry: str) -> tuple[str, str]:` splitting 'key=value' on first '='; raise ValueError if '=' missing or key is empty after strip.",
        "def parse_kv_pair(entry: str) -> tuple[str, str]:\n    if '=' not in entry:\n        raise ValueError('missing =')\n    k, v = entry.split('=', 1)\n    k = k.strip()\n    if not k:\n        raise ValueError('empty key')\n    return (k, v.strip())",
        ["assert fn('host = a=b ') == ('host', 'a=b')", "try:\n    fn('invalid')\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass", "try:\n    fn(' =val')\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eh_kv",
    )
    add(
        "train_evolve", "error_handling", 3, "weighted_sum_checked",
        "Write `def weighted_sum_checked(vals: list[float], weights: list[float]) -> float:` raising ValueError if lengths differ or any weight < 0.",
        "def weighted_sum_checked(vals: list[float], weights: list[float]) -> float:\n    if len(vals) != len(weights):\n        raise ValueError('length mismatch')\n    total = 0.0\n    for v, w in zip(vals, weights):\n        if w < 0:\n            raise ValueError('negative weight')\n        total += v * w\n    return total",
        ["assert fn([2.0, 3.0], [0.5, 1.0]) == 4.0", "try:\n    fn([1.0], [1.0, 2.0])\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass", "try:\n    fn([1.0], [-0.1])\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eh_wsum",
    )
    add(
        "train_evolve", "error_handling", 3, "safe_pop_n",
        "Write `def safe_pop_n(items: list[int], n: int) -> list[int]:` raising ValueError if n < 0 or n > len(items), otherwise returning the last n items without mutating input.",
        "def safe_pop_n(items: list[int], n: int) -> list[int]:\n    if n < 0 or n > len(items):\n        raise ValueError('invalid n')\n    return list(items[-n:]) if n > 0 else []",
        ["assert fn([1, 2, 3], 2) == [2, 3]", "assert fn([1], 0) == []", "try:\n    fn([1], 2)\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eh_pop_n",
    )
    add(
        "train_evolve", "error_handling", 3, "validate_matrix_rect",
        "Write `def validate_matrix_rect(mat: list[list[int]]) -> tuple[int, int]:` returning (rows, cols) or raising ValueError if empty or ragged.",
        "def validate_matrix_rect(mat: list[list[int]]) -> tuple[int, int]:\n    if not mat or not mat[0]:\n        raise ValueError('empty matrix')\n    cols = len(mat[0])\n    for row in mat:\n        if len(row) != cols:\n            raise ValueError('ragged matrix')\n    return (len(mat), cols)",
        ["assert fn([[1, 2], [3, 4]]) == (2, 2)", "try:\n    fn([[1, 2], [3]])\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass", "try:\n    fn([])\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eh_mat_rect",
    )

    # Hidden Eval Error Handling (6)
    add(
        "hidden_eval", "error_handling", 1, "require_non_negative",
        "Write `def require_non_negative(x: float) -> float:` returning x if x >= 0 else raising ValueError.",
        "def require_non_negative(x: float) -> float:\n    if x < 0:\n        raise ValueError('negative value')\n    return x",
        ["assert fn(0.0) == 0.0", "assert fn(3.5) == 3.5", "try:\n    fn(-0.5)\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eval_eh_nonneg",
    )
    add(
        "hidden_eval", "error_handling", 1, "ensure_percentage",
        "Write `def ensure_percentage(p: float) -> float:` returning p if 0.0 <= p <= 100.0, else raising ValueError.",
        "def ensure_percentage(p: float) -> float:\n    if not (0.0 <= p <= 100.0):\n        raise ValueError('percentage out of bounds')\n    return p",
        ["assert fn(50.0) == 50.0", "try:\n    fn(101.0)\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eval_eh_pct",
    )
    add(
        "hidden_eval", "error_handling", 2, "safe_modulo",
        "Write `def safe_modulo(a: int, b: int) -> int:` raising TypeError if a or b is not int (or is bool), ZeroDivisionError if b == 0, else returning a % b.",
        "def safe_modulo(a: int, b: int) -> int:\n    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):\n        raise TypeError('int expected')\n    if b == 0:\n        raise ZeroDivisionError('modulo by zero')\n    return a % b",
        ["assert fn(10, 3) == 1", "try:\n    fn(10, 0)\n    raise AssertionError('FailedToRaise')\nexcept ZeroDivisionError:\n    pass", "try:\n    fn(True, 2)\n    raise AssertionError('FailedToRaise')\nexcept TypeError:\n    pass"],
        "eval_eh_mod",
    )
    add(
        "hidden_eval", "error_handling", 2, "decode_hex_byte",
        "Write `def decode_hex_byte(s: str) -> int:` parsing a 2-char hex string into 0..255; raise ValueError if length != 2 or invalid hex.",
        "def decode_hex_byte(s: str) -> int:\n    if not isinstance(s, str) or len(s) != 2:\n        raise ValueError('expected 2-char hex')\n    return int(s, 16)",
        ["assert fn('ff') == 255", "assert fn('0a') == 10", "try:\n    fn('abc')\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eval_eh_hex",
    )
    add(
        "hidden_eval", "error_handling", 3, "parse_semver_tuple",
        "Write `def parse_semver_tuple(ver: str) -> tuple[int, int, int]:` parsing 'MAJOR.MINOR.PATCH' of non-negative ints, raising ValueError otherwise.",
        "def parse_semver_tuple(ver: str) -> tuple[int, int, int]:\n    parts = ver.split('.')\n    if len(parts) != 3:\n        raise ValueError('expected 3 parts')\n    nums = [int(p) for p in parts]\n    if any(n < 0 for n in nums):\n        raise ValueError('negative version')\n    return (nums[0], nums[1], nums[2])",
        ["assert fn('1.2.10') == (1, 2, 10)", "try:\n    fn('1.2')\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass", "try:\n    fn('1.-2.0')\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eval_eh_semver",
    )
    add(
        "hidden_eval", "error_handling", 3, "dot_product_checked",
        "Write `def dot_product_checked(a: list[float], b: list[float]) -> float:` raising ValueError if lengths differ or lists are empty.",
        "def dot_product_checked(a: list[float], b: list[float]) -> float:\n    if not a or len(a) != len(b):\n        raise ValueError('invalid vector lengths')\n    return sum(x * y for x, y in zip(a, b))",
        ["assert fn([1, 2], [3, 4]) == 11", "try:\n    fn([], [])\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass", "try:\n    fn([1], [1, 2])\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
        "eval_eh_dot",
    )

    # =========================================================================
    # 6. DEBUGGING (4 warmup, 12 evolve, 6 hidden_eval)
    # =========================================================================
    add(
        "train_warmup", "debugging", 1, "fix_sum_range",
        "Fix the off-by-one bug in:\n```python\ndef fix_sum_range(n: int) -> int:\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total\n```\nShould sum 1..n inclusive (0 if n <= 0).",
        "def fix_sum_range(n: int) -> int:\n    total = 0\n    for i in range(1, n + 1):\n        total += i\n    return total",
        ["assert fn(5) == 15", "assert fn(0) == 0", "assert fn(1) == 1"],
        "dbg_range",
    )
    add(
        "train_warmup", "debugging", 1, "fix_max_neg",
        "Fix the bug for all-negative lists in:\n```python\ndef fix_max_neg(nums: list[int]) -> int | None:\n    if not nums:\n        return None\n    best = 0\n    for x in nums:\n        if x > best:\n            best = x\n    return best\n```",
        "def fix_max_neg(nums: list[int]):\n    if not nums:\n        return None\n    best = nums[0]\n    for x in nums[1:]:\n        if x > best:\n            best = x\n    return best",
        ["assert fn([-5, -2, -9]) == -2", "assert fn([1, 3]) == 3", "assert fn([]) is None"],
        "dbg_max_neg",
    )
    add(
        "train_warmup", "debugging", 2, "fix_append_item",
        "Fix the mutable default bug in:\n```python\ndef fix_append_item(x: int, target: list[int] = []) -> list[int]:\n    target.append(x)\n    return target\n```",
        "def fix_append_item(x: int, target: list[int] | None = None) -> list[int]:\n    if target is None:\n        target = []\n    target.append(x)\n    return target",
        ["assert fn(1) == [1]", "assert fn(2) == [2]", "assert fn(3, [10]) == [10, 3]"],
        "dbg_mutable_default",
    )
    add(
        "train_warmup", "debugging", 2, "fix_is_sorted",
        "Fix the logic bug in:\n```python\ndef fix_is_sorted(nums: list[int]) -> bool:\n    for i in range(len(nums)):\n        if nums[i] > nums[i + 1]:\n            return False\n    return True\n```",
        "def fix_is_sorted(nums: list[int]) -> bool:\n    for i in range(len(nums) - 1):\n        if nums[i] > nums[i + 1]:\n            return False\n    return True",
        ["assert fn([1, 2, 2, 3]) is True", "assert fn([3, 1]) is False", "assert fn([]) is True"],
        "dbg_sorted",
    )

    # Evolve Debugging (12)
    add(
        "train_evolve", "debugging", 1, "fix_count_even",
        "Fix the condition bug in:\n```python\ndef fix_count_even(nums: list[int]) -> int:\n    return sum(1 for x in nums if x % 2 == 1)\n```",
        "def fix_count_even(nums: list[int]) -> int:\n    return sum(1 for x in nums if x % 2 == 0)",
        ["assert fn([1, 2, 4, 5]) == 2", "assert fn([]) == 0"],
        "dbg_even",
    )
    add(
        "train_evolve", "debugging", 1, "fix_reverse_str",
        "Fix the bug in:\n```python\ndef fix_reverse_str(s: str) -> str:\n    return s[:-1]\n```",
        "def fix_reverse_str(s: str) -> str:\n    return s[::-1]",
        ["assert fn('abc') == 'cba'", "assert fn('') == ''"],
        "dbg_rev",
    )
    add(
        "train_evolve", "debugging", 1, "fix_abs_val",
        "Fix the bug in:\n```python\ndef fix_abs_val(x: int) -> int:\n    if x > 0:\n        return -x\n    return x\n```",
        "def fix_abs_val(x: int) -> int:\n    if x < 0:\n        return -x\n    return x",
        ["assert fn(-7) == 7", "assert fn(4) == 4", "assert fn(0) == 0"],
        "dbg_abs",
    )
    add(
        "train_evolve", "debugging", 1, "fix_avg_two",
        "Fix operator precedence bug in:\n```python\ndef fix_avg_two(a: float, b: float) -> float:\n    return a + b / 2\n```",
        "def fix_avg_two(a: float, b: float) -> float:\n    return (a + b) / 2",
        ["assert fn(4, 6) == 5.0", "assert fn(1, 3) == 2.0"],
        "dbg_prec",
    )
    add(
        "train_evolve", "debugging", 2, "fix_remove_negatives",
        "Fix iteration-mutation bug in:\n```python\ndef fix_remove_negatives(nums: list[int]) -> list[int]:\n    for x in nums:\n        if x < 0:\n            nums.remove(x)\n    return nums\n```",
        "def fix_remove_negatives(nums: list[int]) -> list[int]:\n    return [x for x in nums if x >= 0]",
        ["assert fn([-1, -2, 3, -4, 5]) == [3, 5]", "assert fn([-1, -1]) == []"],
        "dbg_iter_mut",
    )
    add(
        "train_evolve", "debugging", 2, "fix_dict_increment",
        "Fix KeyError bug in:\n```python\ndef fix_dict_increment(keys: list[str]) -> dict[str, int]:\n    d = {}\n    for k in keys:\n        d[k] += 1\n    return d\n```",
        "def fix_dict_increment(keys: list[str]) -> dict[str, int]:\n    d = {}\n    for k in keys:\n        d[k] = d.get(k, 0) + 1\n    return d",
        ["assert fn(['a', 'b', 'a']) == {'a': 2, 'b': 1}", "assert fn([]) == {}"],
        "dbg_keyerr",
    )
    add(
        "train_evolve", "debugging", 2, "fix_power_int",
        "Fix base case bug in:\n```python\ndef fix_power_int(base: int, exp: int) -> int:\n    res = 0\n    for _ in range(exp):\n        res *= base\n    return res\n```",
        "def fix_power_int(base: int, exp: int) -> int:\n    res = 1\n    for _ in range(exp):\n        res *= base\n    return res",
        ["assert fn(2, 4) == 16", "assert fn(5, 0) == 1"],
        "dbg_pow",
    )
    add(
        "train_evolve", "debugging", 2, "fix_find_first",
        "Fix early-return bug in:\n```python\ndef fix_find_first(items: list[int], target: int) -> int:\n    for i, x in enumerate(items):\n        if x == target:\n            return i\n        return -1\n    return -1\n```",
        "def fix_find_first(items: list[int], target: int) -> int:\n    for i, x in enumerate(items):\n        if x == target:\n            return i\n    return -1",
        ["assert fn([4, 7, 9], 9) == 2", "assert fn([1, 2], 5) == -1"],
        "dbg_early_ret",
    )
    add(
        "train_evolve", "debugging", 3, "fix_bsearch_mid",
        "Fix infinite loop bug in:\n```python\ndef fix_bsearch_mid(nums: list[int], target: int) -> bool:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return True\n        elif nums[mid] < target:\n            lo = mid\n        else:\n            hi = mid\n    return False\n```",
        "def fix_bsearch_mid(nums: list[int], target: int) -> bool:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return True\n        elif nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return False",
        ["assert fn([1, 3, 5], 2) is False", "assert fn([1, 3, 5], 5) is True", "assert fn([], 1) is False"],
        "dbg_bsearch_loop",
    )
    add(
        "train_evolve", "debugging", 3, "fix_shallow_grid",
        "Fix aliased row bug in:\n```python\ndef fix_shallow_grid(rows: int, cols: int, val: int) -> list[list[int]]:\n    grid = [[0] * cols] * rows\n    if rows > 0 and cols > 0:\n        grid[0][0] = val\n    return grid\n```",
        "def fix_shallow_grid(rows: int, cols: int, val: int) -> list[list[int]]:\n    grid = [[0] * cols for _ in range(rows)]\n    if rows > 0 and cols > 0:\n        grid[0][0] = val\n    return grid",
        ["assert fn(2, 2, 9) == [[9, 0], [0, 0]]", "assert fn(0, 2, 1) == []"],
        "dbg_grid_alias",
    )
    add(
        "train_evolve", "debugging", 3, "fix_palindrome_two_ptr",
        "Fix loop termination bug in:\n```python\ndef fix_palindrome_two_ptr(s: str) -> bool:\n    l, r = 0, len(s) - 1\n    while l < r:\n        if s[l] != s[r]:\n            return False\n        l += 1\n    return True\n```",
        "def fix_palindrome_two_ptr(s: str) -> bool:\n    l, r = 0, len(s) - 1\n    while l < r:\n        if s[l] != s[r]:\n            return False\n        l += 1\n        r -= 1\n    return True",
        ["assert fn('racecar') is True", "assert fn('abca') is False", "assert fn('') is True"],
        "dbg_two_ptr",
    )
    add(
        "train_evolve", "debugging", 3, "fix_merge_dicts_nested",
        "Fix mutation/overwrite bug in:\n```python\ndef fix_merge_dicts_nested(a: dict[str, list[int]], b: dict[str, list[int]]) -> dict[str, list[int]]:\n    out = dict(a)\n    for k, v in b.items():\n        out[k] = v\n    return out\n```\nShould concatenate lists for shared keys without mutating inputs.",
        "def fix_merge_dicts_nested(a: dict[str, list[int]], b: dict[str, list[int]]) -> dict[str, list[int]]:\n    out = {k: list(v) for k, v in a.items()}\n    for k, v in b.items():\n        out[k] = out.get(k, []) + list(v)\n    return out",
        ["a = {'x': [1]}; b = {'x': [2], 'y': [3]}; assert fn(a, b) == {'x': [1, 2], 'y': [3]} and a == {'x': [1]}"],
        "dbg_dict_merge_list",
    )

    # Hidden Eval Debugging (6)
    add(
        "hidden_eval", "debugging", 1, "fix_count_chars_gt",
        "Fix off-by-one comparison in:\n```python\ndef fix_count_chars_gt(words: list[str], min_len: int) -> int:\n    return sum(1 for w in words if len(w) >= min_len)\n```\nShould count words with length strictly greater than min_len.",
        "def fix_count_chars_gt(words: list[str], min_len: int) -> int:\n    return sum(1 for w in words if len(w) > min_len)",
        ["assert fn(['a', 'ab', 'abc'], 2) == 1", "assert fn([], 0) == 0"],
        "eval_dbg_gt",
    )
    add(
        "hidden_eval", "debugging", 1, "fix_min_pos",
        "Fix initialization bug in:\n```python\ndef fix_min_pos(nums: list[int]) -> int | None:\n    best = 0\n    for x in nums:\n        if x > 0 and x < best:\n            best = x\n    return best if best > 0 else None\n```\nShould return smallest strictly positive integer, or None.",
        "def fix_min_pos(nums: list[int]):\n    best = None\n    for x in nums:\n        if x > 0 and (best is None or x < best):\n            best = x\n    return best",
        ["assert fn([-2, 5, 3, 9]) == 3", "assert fn([-1, 0]) is None", "assert fn([]) is None"],
        "eval_dbg_min_pos",
    )
    add(
        "hidden_eval", "debugging", 2, "fix_dedup_adjacent",
        "Fix IndexError/logic bug in:\n```python\ndef fix_dedup_adjacent(nums: list[int]) -> list[int]:\n    out = []\n    for i in range(len(nums)):\n        if nums[i] != nums[i - 1]:\n            out.append(nums[i])\n    return out\n```",
        "def fix_dedup_adjacent(nums: list[int]) -> list[int]:\n    out = []\n    for x in nums:\n        if not out or out[-1] != x:\n            out.append(x)\n    return out",
        ["assert fn([1, 1, 2, 1]) == [1, 2, 1]", "assert fn([5, 5]) == [5]", "assert fn([]) == []"],
        "eval_dbg_adj",
    )
    add(
        "hidden_eval", "debugging", 2, "fix_word_freq_case",
        "Fix case-sensitivity and punctuation bug in:\n```python\ndef fix_word_freq_case(text: str) -> dict[str, int]:\n    counts = {}\n    for w in text.split():\n        counts[w] = counts.get(w, 0) + 1\n    return counts\n```\nShould lowercase words and strip '.,!?' from both ends.",
        "def fix_word_freq_case(text: str) -> dict[str, int]:\n    counts = {}\n    for w in text.split():\n        clean = w.strip('.,!?').lower()\n        if clean:\n            counts[clean] = counts.get(clean, 0) + 1\n    return counts",
        ["assert fn('Hello, hello! World.') == {'hello': 2, 'world': 1}", "assert fn('...') == {}"],
        "eval_dbg_word_freq",
    )
    add(
        "hidden_eval", "debugging", 3, "fix_rotate_matrix_cw",
        "Fix bug in 90-degree clockwise rotation of square matrix:\n```python\ndef fix_rotate_matrix_cw(mat: list[list[int]]) -> list[list[int]]:\n    n = len(mat)\n    return [[mat[r][c] for r in range(n)] for c in range(n)]\n```",
        "def fix_rotate_matrix_cw(mat: list[list[int]]) -> list[list[int]]:\n    n = len(mat)\n    return [[mat[n - 1 - r][c] for r in range(n)] for c in range(n)]",
        ["assert fn([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]", "assert fn([]) == []"],
        "eval_dbg_rot_cw",
    )
    add(
        "hidden_eval", "debugging", 3, "fix_balanced_substrings",
        "Fix counter bug in counting balanced 'L'/'R' substrings:\n```python\ndef fix_balanced_substrings(s: str) -> int:\n    bal = 0\n    cnt = 0\n    for ch in s:\n        bal += 1 if ch == 'R' else -1\n        if bal == 0:\n            cnt += 1\n            bal = 1\n    return cnt\n```",
        "def fix_balanced_substrings(s: str) -> int:\n    bal = 0\n    cnt = 0\n    for ch in s:\n        bal += 1 if ch == 'R' else -1\n        if bal == 0:\n            cnt += 1\n    return cnt",
        ["assert fn('RLRRLLRLRL') == 4", "assert fn('RLLLLRRRLR') == 3", "assert fn('') == 0"],
        "eval_dbg_bal",
    )

    # =========================================================================
    # 7. CODE TRANSFORMATIONS (4 warmup, 12 evolve, 6 hidden_eval)
    # =========================================================================
    add(
        "train_warmup", "code_transformations", 1, "transform_squares_comp",
        "Transform loop to single-return list comprehension for `def transform_squares_comp(nums: list[int]) -> list[int]:` returning squares of positive ints.",
        "def transform_squares_comp(nums: list[int]) -> list[int]:\n    return [x * x for x in nums if x > 0]",
        ["assert fn([-2, 0, 3, 4]) == [9, 16]", "assert fn([]) == []"],
        "ct_sq_comp",
    )
    add(
        "train_warmup", "code_transformations", 1, "transform_rec_fact_iter",
        "Convert recursive factorial into an iterative function `def transform_rec_fact_iter(n: int) -> int:` (assume n >= 0).",
        "def transform_rec_fact_iter(n: int) -> int:\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res",
        ["assert fn(0) == 1", "assert fn(6) == 720"],
        "ct_fact_iter",
    )
    add(
        "train_warmup", "code_transformations", 2, "transform_nested_if_flat",
        "Refactor nested conditionals into a clean flat function `def transform_nested_if_flat(age: int, has_id: bool) -> str:` returning 'invalid' if age < 0, 'minor' if age < 18, 'no_id' if not has_id, else 'allowed'.",
        "def transform_nested_if_flat(age: int, has_id: bool) -> str:\n    if age < 0:\n        return 'invalid'\n    if age < 18:\n        return 'minor'\n    if not has_id:\n        return 'no_id'\n    return 'allowed'",
        ["assert fn(-1, True) == 'invalid'", "assert fn(15, True) == 'minor'", "assert fn(20, False) == 'no_id'", "assert fn(20, True) == 'allowed'"],
        "ct_flat_if",
    )
    add(
        "train_warmup", "code_transformations", 2, "transform_zip_dict",
        "Convert parallel index loop into dict comprehension `def transform_zip_dict(keys: list[str], vals: list[int]) -> dict[str, int]:` pairing keys and vals.",
        "def transform_zip_dict(keys: list[str], vals: list[int]) -> dict[str, int]:\n    return {k: v for k, v in zip(keys, vals)}",
        ["assert fn(['a', 'b'], [1, 2]) == {'a': 1, 'b': 2}", "assert fn([], []) == {}"],
        "ct_zip_dict",
    )

    # Evolve Code Transformations (12)
    add(
        "train_evolve", "code_transformations", 1, "transform_upper_short",
        "Rewrite as a list comprehension `def transform_upper_short(words: list[str]) -> list[str]:` uppercasing words of length <= 3.",
        "def transform_upper_short(words: list[str]) -> list[str]:\n    return [w.upper() for w in words if len(w) <= 3]",
        ["assert fn(['hi', 'hello', 'cat']) == ['HI', 'CAT']", "assert fn([]) == []"],
        "ct_upper_short",
    )
    add(
        "train_evolve", "code_transformations", 1, "transform_sum_iter_rec",
        "Write an iterative `def transform_sum_iter_rec(nums: list[int]) -> int:` replacing recursion with a loop.",
        "def transform_sum_iter_rec(nums: list[int]) -> int:\n    total = 0\n    for x in nums:\n        total += x\n    return total",
        ["assert fn([1, 2, 3]) == 6", "assert fn([]) == 0"],
        "ct_sum_iter",
    )
    add(
        "train_evolve", "code_transformations", 1, "transform_bool_any",
        "Refactor manual flag loop into `any(...)` in `def transform_bool_any(nums: list[int], target: int) -> bool:` checking if any element exceeds target.",
        "def transform_bool_any(nums: list[int], target: int) -> bool:\n    return any(x > target for x in nums)",
        ["assert fn([1, 5, 2], 4) is True", "assert fn([1, 2], 4) is False"],
        "ct_bool_any",
    )
    add(
        "train_evolve", "code_transformations", 1, "transform_bool_all",
        "Refactor manual flag loop into `all(...)` in `def transform_bool_all(words: list[str]) -> bool:` checking if all words are non-empty.",
        "def transform_bool_all(words: list[str]) -> bool:\n    return all(len(w) > 0 for w in words)",
        ["assert fn(['a', 'b']) is True", "assert fn(['a', '']) is False", "assert fn([]) is True"],
        "ct_bool_all",
    )
    add(
        "train_evolve", "code_transformations", 2, "transform_dict_filter_comp",
        "Convert loop into dict comprehension `def transform_dict_filter_comp(scores: dict[str, int], cutoff: int) -> dict[str, int]:` keeping items with score >= cutoff.",
        "def transform_dict_filter_comp(scores: dict[str, int], cutoff: int) -> dict[str, int]:\n    return {k: v for k, v in scores.items() if v >= cutoff}",
        ["assert fn({'a': 80, 'b': 50}, 60) == {'a': 80}", "assert fn({}, 10) == {}"],
        "ct_dict_filter",
    )
    add(
        "train_evolve", "code_transformations", 2, "transform_rec_pow_iter",
        "Convert recursive power into iterative binary exponentiation `def transform_rec_pow_iter(base: int, exp: int) -> int:` (exp >= 0).",
        "def transform_rec_pow_iter(base: int, exp: int) -> int:\n    res = 1\n    while exp > 0:\n        if exp % 2 == 1:\n            res *= base\n        base *= base\n        exp //= 2\n    return res",
        ["assert fn(3, 5) == 243", "assert fn(2, 0) == 1"],
        "ct_binpow",
    )
    add(
        "train_evolve", "code_transformations", 2, "transform_enumerate_join",
        "Transform index loop into enumerate/join in `def transform_enumerate_join(items: list[str]) -> str:` formatting '0:a, 1:b'.",
        "def transform_enumerate_join(items: list[str]) -> str:\n    return ', '.join(f'{i}:{v}' for i, v in enumerate(items))",
        ["assert fn(['a', 'b']) == '0:a, 1:b'", "assert fn([]) == ''"],
        "ct_enum_join",
    )
    add(
        "train_evolve", "code_transformations", 2, "transform_set_comp",
        "Transform loop into a sorted list from a set comprehension `def transform_set_comp(words: list[str]) -> list[int]:` returning sorted unique word lengths.",
        "def transform_set_comp(words: list[str]) -> list[int]:\n    return sorted({len(w) for w in words})",
        ["assert fn(['hi', 'a', 'to', 'cat']) == [1, 2, 3]", "assert fn([]) == []"],
        "ct_set_comp",
    )
    add(
        "train_evolve", "code_transformations", 3, "transform_rec_tree_sum_iter",
        "Convert recursive nested-list sum into iterative stack traversal `def transform_rec_tree_sum_iter(tree: list) -> int:` summing all ints in arbitrarily nested lists.",
        "def transform_rec_tree_sum_iter(tree: list) -> int:\n    total = 0\n    stack = list(tree)\n    while stack:\n        item = stack.pop()\n        if isinstance(item, list):\n            stack.extend(item)\n        else:\n            total += item\n    return total",
        ["assert fn([1, [2, [3, 4]], 5]) == 15", "assert fn([]) == 0"],
        "ct_tree_iter",
    )
    add(
        "train_evolve", "code_transformations", 3, "transform_table_lookup",
        "Refactor long if/elif chain into dict lookup `def transform_table_lookup(grade: str) -> int:` mapping 'A'->4, 'B'->3, 'C'->2, 'D'->1, 'F'->0, others->-1.",
        "def transform_table_lookup(grade: str) -> int:\n    table = {'A': 4, 'B': 3, 'C': 2, 'D': 1, 'F': 0}\n    return table.get(grade, -1)",
        ["assert fn('A') == 4", "assert fn('F') == 0", "assert fn('Z') == -1"],
        "ct_lookup",
    )
    add(
        "train_evolve", "code_transformations", 3, "transform_flatten_comp",
        "Convert nested for-loops filtering even numbers into a single list comprehension `def transform_flatten_comp(matrix: list[list[int]]) -> list[int]:`.",
        "def transform_flatten_comp(matrix: list[list[int]]) -> list[int]:\n    return [x for row in matrix for x in row if x % 2 == 0]",
        ["assert fn([[1, 2], [3, 4, 5]]) == [2, 4]", "assert fn([]) == []"],
        "ct_flat_even",
    )
    add(
        "train_evolve", "code_transformations", 3, "transform_rec_dfs_iter",
        "Convert recursive DFS reachability into iterative stack DFS `def transform_rec_dfs_iter(graph: dict[int, list[int]], start: int) -> list[int]:` returning sorted reachable nodes.",
        "def transform_rec_dfs_iter(graph: dict[int, list[int]], start: int) -> list[int]:\n    seen = set()\n    stack = [start]\n    while stack:\n        u = stack.pop()\n        if u in seen:\n            continue\n        seen.add(u)\n        for v in graph.get(u, []):\n            if v not in seen:\n                stack.append(v)\n    return sorted(seen)",
        ["assert fn({0: [1, 2], 1: [3], 2: [], 3: []}, 0) == [0, 1, 2, 3]"],
        "ct_dfs_iter",
    )

    # Hidden Eval Code Transformations (6)
    add(
        "hidden_eval", "code_transformations", 1, "transform_negate_comp",
        "Rewrite loop as list comprehension `def transform_negate_comp(nums: list[int]) -> list[int]:` negating only negative numbers (keeping non-negatives unchanged).",
        "def transform_negate_comp(nums: list[int]) -> list[int]:\n    return [-x if x < 0 else x for x in nums]",
        ["assert fn([-3, 0, 4, -1]) == [3, 0, 4, 1]", "assert fn([]) == []"],
        "eval_ct_neg",
    )
    add(
        "hidden_eval", "code_transformations", 1, "transform_rec_len_iter",
        "Convert recursive length counter into iterative `def transform_rec_len_iter(items: list) -> int:` without calling len().",
        "def transform_rec_len_iter(items: list) -> int:\n    cnt = 0\n    for _ in items:\n        cnt += 1\n    return cnt",
        ["assert fn([10, 20, 30]) == 3", "assert fn([]) == 0"],
        "eval_ct_len",
    )
    add(
        "hidden_eval", "code_transformations", 2, "transform_nested_guard_grade",
        "Flatten nested conditionals into early returns in `def transform_nested_guard_grade(score: int) -> str:` returning 'invalid' if <0 or >100, 'pass' if >=60, else 'fail'.",
        "def transform_nested_guard_grade(score: int) -> str:\n    if score < 0 or score > 100:\n        return 'invalid'\n    if score >= 60:\n        return 'pass'\n    return 'fail'",
        ["assert fn(-5) == 'invalid'", "assert fn(105) == 'invalid'", "assert fn(60) == 'pass'", "assert fn(59) == 'fail'"],
        "eval_ct_grade",
    )
    add(
        "hidden_eval", "code_transformations", 2, "transform_pairs_dict_comp",
        "Transform loop over (k, v) tuples into dict comprehension `def transform_pairs_dict_comp(pairs: list[tuple[str, int]]) -> dict[str, int]:` keeping positive values doubled.",
        "def transform_pairs_dict_comp(pairs: list[tuple[str, int]]) -> dict[str, int]:\n    return {k: v * 2 for k, v in pairs if v > 0}",
        ["assert fn([('a', 3), ('b', -1), ('c', 0)]) == {'a': 6}", "assert fn([]) == {}"],
        "eval_ct_pairs",
    )
    add(
        "hidden_eval", "code_transformations", 3, "transform_rec_flatten_iter",
        "Convert recursive arbitrary-depth list flattener into iterative stack `def transform_rec_flatten_iter(nested: list) -> list[int]:` preserving left-to-right order.",
        "def transform_rec_flatten_iter(nested: list) -> list[int]:\n    out = []\n    stack = list(reversed(nested))\n    while stack:\n        item = stack.pop()\n        if isinstance(item, list):\n            stack.extend(reversed(item))\n        else:\n            out.append(item)\n    return out",
        ["assert fn([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]", "assert fn([]) == []"],
        "eval_ct_flat_iter",
    )
    add(
        "hidden_eval", "code_transformations", 3, "transform_matrix_map_comp",
        "Convert nested loops into nested list comprehension `def transform_matrix_map_comp(mat: list[list[int]], scale: int) -> list[list[int]]:` multiplying every element by scale.",
        "def transform_matrix_map_comp(mat: list[list[int]], scale: int) -> list[list[int]]:\n    return [[x * scale for x in row] for row in mat]",
        ["assert fn([[1, 2], [3, 4]], 3) == [[3, 6], [9, 12]]", "assert fn([], 5) == []"],
        "eval_ct_mat_scale",
    )

    # =========================================================================
    # 8. COMPOSITIONAL PARAMETERIZED EXPANSION (train_warmup & train_evolve ONLY)
    # =========================================================================
    # Warmup compositional tasks (+42 -> 70 total warmup tasks)
    for split_name, thresholds in [("train_warmup", [0, 5, 10]), ("train_evolve", [1, 3, 7, 12, 20, -5])]:
        for th in thresholds:
            tag_n = f"neg_{-th}" if th < 0 else str(th)
            add(
                split_name, "functions", 1, f"count_gt_{tag_n}",
                f"Write `def count_gt_{tag_n}(nums: list[int]) -> int:` returning count of integers strictly greater than {th}.",
                f"def count_gt_{tag_n}(nums: list[int]) -> int:\n    return sum(1 for x in nums if x > {th})",
                [f"assert fn([{th - 1}, {th}, {th + 1}, {th + 2}]) == 2", "assert fn([]) == 0"],
                f"comp_cnt_gt_{tag_n}",
            )
            add(
                split_name, "functions", 1, f"sum_lt_{tag_n}",
                f"Write `def sum_lt_{tag_n}(nums: list[int]) -> int:` returning the sum of integers strictly less than {th}.",
                f"def sum_lt_{tag_n}(nums: list[int]) -> int:\n    return sum(x for x in nums if x < {th})",
                [f"assert fn([{th - 2}, {th - 1}, {th}, {th + 1}]) == {2 * th - 3}", "assert fn([]) == 0"],
                f"comp_sum_lt_{tag_n}",
            )
            add(
                split_name, "code_transformations", 1, f"transform_scale_add_{tag_n}",
                f"Rewrite as list comprehension `def transform_scale_add_{tag_n}(nums: list[int]) -> list[int]:` adding {th} to each element.",
                f"def transform_scale_add_{tag_n}(nums: list[int]) -> list[int]:\n    return [x + {th} for x in nums]",
                [f"assert fn([1, 2]) == [{1 + th}, {2 + th}]", "assert fn([]) == []"],
                f"comp_ct_add_{tag_n}",
            )

    # Warmup & evolve boundary/error/debugging/data-structure parameterized families
    for split_name, pairs in [
        ("train_warmup", [(0, 50), (-5, 5), (1, 100)]),
        ("train_evolve", [(0, 255), (-100, 100), (10, 20), (1, 12), (0, 10), (-1, 1)]),
    ]:
        for lo_b, hi_b in pairs:
            btag = f"{'n' + str(-lo_b) if lo_b < 0 else lo_b}_{hi_b}"
            add(
                split_name, "boundary_conditions", 1, f"clip_to_{btag}",
                f"Write `def clip_to_{btag}(x: int) -> int:` clamping integer x into [{lo_b}, {hi_b}].",
                f"def clip_to_{btag}(x: int) -> int:\n    return max({lo_b}, min({hi_b}, x))",
                [f"assert fn({lo_b - 5}) == {lo_b}", f"assert fn({hi_b + 5}) == {hi_b}", f"assert fn({lo_b}) == {lo_b}"],
                f"comp_clip_{btag}",
            )
            add(
                split_name, "error_handling", 1, f"check_bounds_{btag}",
                f"Write `def check_bounds_{btag}(x: int) -> int:` returning x if {lo_b} <= x <= {hi_b}, else raising ValueError.",
                f"def check_bounds_{btag}(x: int) -> int:\n    if not ({lo_b} <= x <= {hi_b}):\n        raise ValueError('out of bounds')\n    return x",
                [f"assert fn({lo_b}) == {lo_b}", f"try:\n    fn({hi_b + 1})\n    raise AssertionError('FailedToRaise')\nexcept ValueError:\n    pass"],
                f"comp_eh_bounds_{btag}",
            )

    for split_name, chars_specs in [
        ("train_warmup", [("digits", "'0' <= ch <= '9'"), ("lowercase", "'a' <= ch <= 'z'"), ("spaces", "ch == ' '")]),
        ("train_evolve", [("alphabetic", "ch.isalpha()"), ("alnum", "ch.isalnum()"), ("punctuation", "ch in '.,!?;:'"), ("hex_digits", "ch.lower() in '0123456789abcdef'")]),
    ]:
        for cname, pred in chars_specs:
            add(
                split_name, "functions", 1, f"count_{cname}_chars",
                f"Write `def count_{cname}_chars(s: str) -> int:` counting characters in s matching `{pred}`.",
                f"def count_{cname}_chars(s: str) -> int:\n    return sum(1 for ch in s if {pred})",
                ["assert fn('abc123 .,!') >= 0", "assert fn('') == 0"],
                f"comp_char_{cname}",
            )

    # Extra train_evolve compositional variations across algorithms, data structures, debugging, transformations
    for split_name, seps in [("train_warmup", [(":", "colon"), ("-", "dash")]), ("train_evolve", [("|", "pipe"), (",", "comma"), ("/", "slash"), (".", "dot")])]:
        for sep, sname in seps:
            add(
                split_name, "functions", 2, f"join_non_empty_{sname}",
                f"Write `def join_non_empty_{sname}(items: list[str]) -> str:` stripping each item and joining non-empty strings with '{sep}'.",
                f"def join_non_empty_{sname}(items: list[str]) -> str:\n    return '{sep}'.join(x.strip() for x in items if x.strip())",
                [f"assert fn([' a ', '', 'b']) == 'a{sep}b'", "assert fn([]) == ''"],
                f"comp_join_{sname}",
            )

    for split_name, lims in [("train_warmup", [2, 4]), ("train_evolve", [1, 3, 5, 6])]:
        for m in lims:
            add(
                split_name, "debugging", 1, f"fix_strict_lt_{m}",
                f"Fix off-by-one comparison in:\n```python\ndef fix_strict_lt_{m}(nums: list[int]) -> int:\n    return sum(1 for x in nums if x <= {m})\n```\nShould count elements strictly less than {m}.",
                f"def fix_strict_lt_{m}(nums: list[int]) -> int:\n    return sum(1 for x in nums if x < {m})",
                [f"assert fn([{m - 1}, {m}, {m + 1}]) == 1", "assert fn([]) == 0"],
                f"comp_dbg_lt_{m}",
            )
            add(
                split_name, "code_transformations", 2, f"transform_filter_mul_{m}",
                f"Rewrite as list comprehension `def transform_filter_mul_{m}(nums: list[int]) -> list[int]:` keeping positive integers and multiplying each by {m}.",
                f"def transform_filter_mul_{m}(nums: list[int]) -> list[int]:\n    return [x * {m} for x in nums if x > 0]",
                [f"assert fn([-1, 0, 2, 3]) == [{2 * m}, {3 * m}]", "assert fn([]) == []"],
                f"comp_ct_mul_{m}",
            )

    for split_name, divisors in [("train_warmup", [2.0, 10.0]), ("train_evolve", [1.0, 3.0, 4.0, 5.0])]:
        for div in divisors:
            dtag = int(div)
            add(
                split_name, "error_handling", 2, f"safe_scale_div_{dtag}",
                f"Write `def safe_scale_div_{dtag}(x: float, y: float) -> float:` returning (x * {div}) / y, raising ZeroDivisionError if y == 0.",
                f"def safe_scale_div_{dtag}(x: float, y: float) -> float:\n    if y == 0:\n        raise ZeroDivisionError('division by zero')\n    return (x * {div}) / y",
                [f"assert fn(2.0, 2.0) == {div}", "try:\n    fn(1.0, 0.0)\n    raise AssertionError('FailedToRaise')\nexcept ZeroDivisionError:\n    pass"],
                f"comp_eh_sdiv_{dtag}",
            )
            add(
                split_name, "boundary_conditions", 2, f"fallback_div_{dtag}",
                f"Write `def fallback_div_{dtag}(x: float, y: float) -> float:` returning x / y or {div} when y == 0.",
                f"def fallback_div_{dtag}(x: float, y: float) -> float:\n    return x / y if y != 0 else {div}",
                ["assert fn(8.0, 2.0) == 4.0", f"assert fn(5.0, 0.0) == {div}"],
                f"comp_bc_fdiv_{dtag}",
            )

    for split_name, ks in [("train_warmup", [1, 2]), ("train_evolve", [3, 4, 5])]:
        for k in ks:
            add(
                split_name, "algorithms", 2, f"rotate_left_by_{k}",
                f"Write `def rotate_left_by_{k}(nums: list[int]) -> list[int]:` rotating nums left by {k} positions (empty list returns []).",
                f"def rotate_left_by_{k}(nums: list[int]) -> list[int]:\n    if not nums:\n        return []\n    s = {k} % len(nums)\n    return nums[s:] + nums[:s]",
                ["assert fn([]) == []", "assert len(fn([1, 2, 3, 4, 5, 6])) == 6"],
                f"comp_alg_rotl_{k}",
            )
            add(
                split_name, "data_structures", 2, f"top_{k}_keys_by_val",
                f"Write `def top_{k}_keys_by_val(d: dict[str, int]) -> list[str]:` returning up to {k} keys sorted by descending value then ascending key.",
                f"def top_{k}_keys_by_val(d: dict[str, int]) -> list[str]:\n    return sorted(d.keys(), key=lambda x: (-d[x], x))[:{k}]",
                ["assert fn({}) == []", f"assert len(fn({{'a': 1, 'b': 2, 'c': 3, 'd': 4, 'e': 5}})) == {k}"],
                f"comp_ds_top_{k}",
            )

    return tasks


def verify_no_split_leakage(train_tasks: list[CodingTask], eval_tasks: list[CodingTask]) -> dict[str, Any]:
    """Verify zero overlap between training and hidden evaluation tasks."""
    train_ids = {t.task_id for t in train_tasks}
    eval_ids = {t.task_id for t in eval_tasks}
    train_eps = {t.entry_point for t in train_tasks}
    eval_eps = {t.entry_point for t in eval_tasks}
    train_hashes = {t.provenance_hash for t in train_tasks}
    eval_hashes = {t.provenance_hash for t in eval_tasks}

    id_overlap = sorted(train_ids & eval_ids)
    ep_overlap = sorted(train_eps & eval_eps)
    hash_overlap = sorted(train_hashes & eval_hashes)

    if id_overlap or ep_overlap or hash_overlap:
        raise AssertionError(
            f"Split leakage detected! ids={id_overlap}, entry_points={ep_overlap}, hashes={hash_overlap}"
        )

    return {
        "train_count": len(train_tasks),
        "eval_count": len(eval_tasks),
        "task_id_overlap": 0,
        "entry_point_overlap": 0,
        "provenance_hash_overlap": 0,
        "verified_disjoint": True,
    }


def build_task_suite(verify_references: bool = False) -> dict[str, list[CodingTask]]:
    """Build all task splits and optionally verify every reference solution in sandbox."""
    all_tasks = _build_raw_tasks()

    if verify_references:
        for t in all_tasks:
            res = execute_in_sandbox(t.reference_solution, t.entry_point, t.test_cases, timeout_sec=2.0)
            if not res.passed:
                raise RuntimeError(f"Reference solution failed for {t.task_id}: {res}")

    splits: dict[str, list[CodingTask]] = {
        "train_warmup": [t for t in all_tasks if t.split == "train_warmup"],
        "train_evolve": [t for t in all_tasks if t.split == "train_evolve"],
        "hidden_eval": [t for t in all_tasks if t.split == "hidden_eval"],
    }
    verify_no_split_leakage(
        splits["train_warmup"] + splits["train_evolve"],
        splits["hidden_eval"],
    )
    return splits
