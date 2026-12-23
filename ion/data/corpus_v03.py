"""Phase 11 Task 3: Programming-focused v0.3 corpus builder & quality diagnostics.

Extends v0.2 source-isolated pipeline with:
- Multi-language code identification (Python, C, C++, Rust)
- Stateful data structure & multi-step programming examples (stacks, queues,
  linked lists, trees, graphs, hash maps, debugging, code repair, transformations)
- Strict hidden_eval anti-leakage sanitization (prompts, solutions, and homonyms)
- Dataset quality report generation
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ion.data.pipeline_v02 import (
    RawSourceDocument,
    identify_language,
    run_v02_pipeline,
)
from ion.evolve.tasks import CodingTask


def identify_language_v03(text: str, domain: str = "general", hint: str = "") -> str:
    """Identify natural language or specific programming language (python, c, cpp, rust)."""
    h = hint.lower()
    if h in ("python", "py"):
        return "python"
    if h in ("c",):
        return "c"
    if h in ("cpp", "c++", "cxx"):
        return "cpp"
    if h in ("rust", "rs"):
        return "rust"

    if domain in ("programming", "code_repair", "debugging", "algorithms", "data_structures"):
        if re.search(r"\bfn\s+\w+\s*\(", text) and ("let mut " in text or "impl " in text or "Vec<" in text):
            return "rust"
        if "#include <iostream>" in text or "std::" in text or "template<" in text:
            return "cpp"
        if "#include <stdio.h>" in text or "#include <stdlib.h>" in text or re.search(r"\bint\s+main\s*\(", text):
            return "c"
        if re.search(r"^\s*(def |class |import |from .+ import )", text, flags=re.MULTILINE):
            return "python"

    return identify_language(text, domain=domain)


def sanitize_against_eval_tasks(
    docs: list[RawSourceDocument],
    eval_tasks: list[CodingTask],
) -> tuple[list[RawSourceDocument], dict[str, int]]:
    """Remove any document containing hidden_eval prompts, solutions, or homonym entry points."""
    eval_prompts = [t.prompt.strip() for t in eval_tasks]
    eval_solutions = [t.reference_solution.strip() for t in eval_tasks]
    eval_defs = [f"def {t.entry_point}(" for t in eval_tasks]

    kept: list[RawSourceDocument] = []
    dropped = {"prompt_match": 0, "solution_match": 0, "homonym_def_match": 0}

    for d in docs:
        txt = d.text
        if any(p in txt for p in eval_prompts):
            dropped["prompt_match"] += 1
            continue
        if any(s in txt for s in eval_solutions):
            dropped["solution_match"] += 1
            continue
        if any(df in txt for df in eval_defs):
            dropped["homonym_def_match"] += 1
            continue
        kept.append(d)

    return kept, dropped


def build_stateful_and_reasoning_programming_docs() -> list[RawSourceDocument]:
    """Curated, license-clean (MIT/CC0 internal) stateful & multi-step programming docs.

    Covers stacks, queues, linked lists, binary trees, graphs, hash maps,
    debugging, code repair, transformations, and multi-language (Python/C++/Rust) idioms.
    All entry points are disjoint from hidden_eval.
    """
    entries: list[tuple[str, str, str, str]] = [
        (
            "stateful_stack_python",
            "data_structures",
            "python",
            """# Stateful LIFO Stack with Min-Tracking in Python
Problem: Design a bounded stack supporting push, pop, peek, and O(1) minimum lookup.
Step 1: Maintain two synchronized lists: `items` for values and `mins` for the running minimum.
Step 2: On push(x), append x to `items` and append min(x, mins[-1]) if `mins` is non-empty else x.
Step 3: On pop(), guard against empty stack before popping both `items` and `mins`.

```python
class StatefulMinStack:
    def __init__(self, capacity: int = 1024) -> None:
        self.capacity = capacity
        self.items: list[int] = []
        self.mins: list[int] = []

    def push(self, val: int) -> bool:
        if len(self.items) >= self.capacity:
            return False
        self.items.append(val)
        self.mins.append(val if not self.mins else min(val, self.mins[-1]))
        return True

    def pop(self) -> int | None:
        if not self.items:
            return None
        self.mins.pop()
        return self.items.pop()

    def get_min(self) -> int | None:
        return self.mins[-1] if self.mins else None
```""",
        ),
        (
            "stateful_ring_queue_python",
            "data_structures",
            "python",
            """# Stateful Circular Ring-Buffer Queue in Python
Problem: Implement a fixed-capacity FIFO queue without O(n) list.pop(0) shifts.
Step 1: Preallocate a fixed buffer of length `cap` with `head`, `tail`, and `count` pointers.
Step 2: Wrap indices modulo `cap`; distinguish full vs empty via `count`.

```python
class RingQueue:
    def __init__(self, cap: int) -> None:
        if cap <= 0:
            raise ValueError("capacity must be positive")
        self.buf: list[int | None] = [None] * cap
        self.cap = cap
        self.head = 0
        self.tail = 0
        self.count = 0

    def enqueue(self, value: int) -> bool:
        if self.count == self.cap:
            return False
        self.buf[self.tail] = value
        self.tail = (self.tail + 1) % self.cap
        self.count += 1
        return True

    def dequeue(self) -> int | None:
        if self.count == 0:
            return None
        val = self.buf[self.head]
        self.buf[self.head] = None
        self.head = (self.head + 1) % self.cap
        self.count -= 1
        return val
```""",
        ),
        (
            "stateful_linked_list_python",
            "data_structures",
            "python",
            """# Singly Linked List: Insert, Reverse In-Place, and Cycle Detection
Step 1: Represent each node with `val` and `next` pointer.
Step 2: Reverse iteratively using three pointers (`prev`, `cur`, `nxt`) in O(n) time and O(1) space.
Step 3: Detect cycles using Floyd's slow/fast pointer invariant.

```python
class ListNode:
    def __init__(self, val: int, nxt: "ListNode | None" = None) -> None:
        self.val = val
        self.next = nxt

def reverse_linked_list(head: ListNode | None) -> ListNode | None:
    prev = None
    cur = head
    while cur is not None:
        nxt = cur.next
        cur.next = prev
        prev = cur
        cur = nxt
    return prev

def has_cycle(head: ListNode | None) -> bool:
    slow = fast = head
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False
```""",
        ),
        (
            "stateful_bst_tree_python",
            "data_structures",
            "python",
            """# Binary Search Tree: Insertion, Iterative In-Order Traversal, and Height
Step 1: Insert nodes preserving the left < node < right BST invariant.
Step 2: Perform iterative in-order traversal with an explicit stack to yield sorted values.

```python
class TreeNode:
    def __init__(self, key: int) -> None:
        self.key = key
        self.left: TreeNode | None = None
        self.right: TreeNode | None = None

def bst_insert(root: TreeNode | None, key: int) -> TreeNode:
    if root is None:
        return TreeNode(key)
    cur = root
    while True:
        if key < cur.key:
            if cur.left is None:
                cur.left = TreeNode(key)
                break
            cur = cur.left
        elif key > cur.key:
            if cur.right is None:
                cur.right = TreeNode(key)
                break
            cur = cur.right
        else:
            break
    return root

def bst_inorder(root: TreeNode | None) -> list[int]:
    out: list[int] = []
    stack: list[TreeNode] = []
    cur = root
    while cur is not None or stack:
        while cur is not None:
            stack.append(cur)
            cur = cur.left
        cur = stack.pop()
        out.append(cur.key)
        cur = cur.right
    return out
```""",
        ),
        (
            "stateful_graph_dijkstra_python",
            "algorithms",
            "python",
            """# Weighted Graph Shortest Paths with Dijkstra's Algorithm
Step 1: Represent weighted adjacency lists `graph[u] -> list[(v, weight)]`.
Step 2: Maintain a `dist` hash map and min-heap priority queue `(d, u)`.
Step 3: Skip stale heap entries where `d > dist[u]` to keep complexity O((V + E) log V).

```python
import heapq

def shortest_distances(graph: dict[int, list[tuple[int, int]]], start: int) -> dict[int, int]:
    dist: dict[int, int] = {start: 0}
    heap: list[tuple[int, int]] = [(0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist
```""",
        ),
        (
            "stateful_hashmap_chaining_python",
            "data_structures",
            "python",
            """# Open-Bucket Chained Hash Map with Dynamic Resizing
Step 1: Store `(key, value)` pairs inside `buckets[hash(key) % capacity]`.
Step 2: Rehash into a 2x table when load factor `size / capacity > 0.75`.

```python
class ChainedHashMap:
    def __init__(self, initial_cap: int = 8) -> None:
        self.buckets: list[list[tuple[str, int]]] = [[] for _ in range(initial_cap)]
        self.size = 0

    def put(self, key: str, val: int) -> None:
        idx = hash(key) % len(self.buckets)
        bucket = self.buckets[idx]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, val)
                return
        bucket.append((key, val))
        self.size += 1
        if self.size / len(self.buckets) > 0.75:
            self._resize()

    def get(self, key: str, default: int | None = None) -> int | None:
        bucket = self.buckets[hash(key) % len(self.buckets)]
        for k, v in bucket:
            if k == key:
                return v
        return default

    def _resize(self) -> None:
        old = self.buckets
        self.buckets = [[] for _ in range(len(old) * 2)]
        self.size = 0
        for bucket in old:
            for k, v in bucket:
                self.put(k, v)
```""",
        ),
        (
            "debugging_repair_off_by_one_python",
            "code_repair",
            "python",
            """# Code Debugging & Repair: Binary Search & Sliding Window Edge Cases
Buggy snippet:
```python
def search_insert_pos(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid
        else:
            hi = mid
    return lo
```
Diagnosis:
1. `hi` must start at `len(nums)` so `target` larger than all elements returns `len(nums)`.
2. `lo = mid` stalls in an infinite loop when `hi == lo + 1` and `nums[mid] < target`; use `lo = mid + 1`.

Repaired solution:
```python
def search_insert_pos(nums: list[int], target: int) -> int:
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
```""",
        ),
        (
            "transformation_rec_to_iter_python",
            "code_transformations",
            "python",
            """# Code Transformation: Recursive Post-Order Tree Sum -> Iterative Stack
Original recursive version risks RecursionError on skewed trees of depth > 1000.
Transformed iterative version uses `(node, visited)` tuples on an explicit stack:

```python
def iter_tree_eval(root) -> int:
    if root is None:
        return 0
    total = 0
    stack = [root]
    while stack:
        node = stack.pop()
        total += node.key
        if node.left is not None:
            stack.append(node.left)
        if node.right is not None:
            stack.append(node.right)
    return total
```""",
        ),
        (
            "stateful_stack_cpp",
            "data_structures",
            "cpp",
            """// C++ Stateful Monotonic Stack & Hash Map Frequency Counter
#include <iostream>
#include <unordered_map>
#include <vector>

std::vector<int> next_greater_elements(const std::vector<int>& nums) {
    std::vector<int> res(nums.size(), -1);
    std::vector<int> st;
    for (int i = 0; i < static_cast<int>(nums.size()); ++i) {
        while (!st.empty() && nums[st.back()] < nums[i]) {
            res[st.back()] = nums[i];
            st.pop_back();
        }
        st.push_back(i);
    }
    return res;
}

std::unordered_map<int, int> count_values(const std::vector<int>& nums) {
    std::unordered_map<int, int> freq;
    for (int x : nums) {
        freq[x] += 1;
    }
    return freq;
}""",
        ),
        (
            "c_linked_list_and_ring_buffer",
            "data_structures",
            "c",
            """/* C Dynamic Stack and Ring Buffer with Bounds Checking */
#include <stdbool.h>
#include <stdlib.h>

typedef struct {
    int *data;
    size_t len;
    size_t cap;
} IntStack;

bool stack_push(IntStack *s, int val) {
    if (!s) return false;
    if (s->len == s->cap) {
        size_t next_cap = s->cap == 0 ? 8 : s->cap * 2;
        int *buf = (int *)realloc(s->data, next_cap * sizeof(int));
        if (!buf) return false;
        s->data = buf;
        s->cap = next_cap;
    }
    s->data[s->len++] = val;
    return true;
}

bool stack_pop(IntStack *s, int *out) {
    if (!s || s->len == 0) return false;
    if (out) *out = s->data[s->len - 1];
    s->len--;
    return true;
}""",
        ),
        (
            "rust_stateful_bfs_and_hashmap",
            "algorithms",
            "rust",
            """// Rust Graph BFS Shortest Hops and HashMap Word Counter
use std::collections::{HashMap, HashSet, VecDeque};

pub fn bfs_hops(adj: &HashMap<usize, Vec<usize>>, start: usize, goal: usize) -> Option<usize> {
    if start == goal {
        return Some(0);
    }
    let mut visited: HashSet<usize> = HashSet::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    visited.insert(start);
    queue.push_back((start, 0));

    while let Some((node, dist)) = queue.pop_front() {
        if let Some(neighbors) = adj.get(&node) {
            for &nxt in neighbors {
                if nxt == goal {
                    return Some(dist + 1);
                }
                if visited.insert(nxt) {
                    queue.push_back((nxt, dist + 1));
                }
            }
        }
    }
    None
}

pub fn word_counts(words: &[&str]) -> HashMap<String, usize> {
    let mut map = HashMap::new();
    for &w in words {
        *map.entry(w.to_lowercase()).or_insert(0) += 1;
    }
    map
}""",
        ),
    ]

    docs: list[RawSourceDocument] = []
    for idx, (name, domain, lang, body) in enumerate(entries):
        docs.append(
            RawSourceDocument(
                doc_id=f"ion_stateful_{idx:02d}_{name}",
                source_group=f"ion_curated:{name}",
                text=body.strip(),
                source=f"ion-v03-curated:{lang}:{name}",
                license="MIT",
                domain=domain,
            )
        )
    return docs


def generate_corpus_quality_report(out_dir: Path) -> dict[str, Any]:
    """Produce detailed language, domain, license, and length diagnostics over v0.3 splits."""
    prov = json.loads((out_dir / "provenance_v02.json").read_text(encoding="utf-8"))
    split_details: dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        fp = out_dir / f"{split_name}.jsonl"
        if not fp.exists():
            continue
        langs: Counter[str] = Counter()
        domains: Counter[str] = Counter()
        char_lens: list[int] = []
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                dom = row["domain"]
                lang = identify_language_v03(row["text"], domain=dom, hint=row.get("language", ""))
                langs[lang] += 1
                domains[dom] += 1
                char_lens.append(len(row["text"]))
        char_lens.sort()
        split_details[split_name] = {
            "chunks": len(char_lens),
            "languages": dict(langs),
            "domains": dict(domains),
            "char_len_min": char_lens[0] if char_lens else 0,
            "char_len_median": char_lens[len(char_lens) // 2] if char_lens else 0,
            "char_len_max": char_lens[-1] if char_lens else 0,
        }

    report = {
        "provenance": prov,
        "split_quality_details": split_details,
    }
    (out_dir / "quality_report_v03.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
