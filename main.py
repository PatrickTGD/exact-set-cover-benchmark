"""Exact set cover by iterative deepening on the cover size.

Subsets are bit masks over a universe of at most 40 elements. Empty,
repeated and dominated subsets are removed first. A lower bound on
the answer comes from a packing of elements that pairwise share no
subset, and from the universe size over the largest subset. The
solver then asks, for k = bound, bound + 1, ...: can k subsets cover
everything? Each question is a depth-limited search that branches on
the uncovered element contained in the fewest subsets, tries those
subsets largest-gain first with dominated options removed, and cuts a
branch when the largest gains the remaining subsets could make do not
add up to the uncovered count, or when a packing of the uncovered
elements needs more subsets than are left. The first k that answers
yes is the exact minimum; a greedy cover (the best one starting from
each subset in turn) caps how far k ever has to climb.
"""

import os
import sys

sys.setrecursionlimit(10000)


class Instance:
    def __init__(self, universe_size, subsets):
        self.full = (1 << universe_size) - 1
        unique = []
        seen = set()
        union = 0
        for mask in subsets:
            union |= mask
            if mask and mask not in seen:
                seen.add(mask)
                unique.append(mask)
        self.possible = union == self.full
        unique.sort(key=lambda mask: -mask.bit_count())
        self.masks = []
        for mask in unique:
            if not any(mask | kept == kept for kept in self.masks):
                self.masks.append(mask)
        self.by_element = [[] for _ in range(universe_size)]
        self.conflict = [0] * universe_size
        for mask in self.masks:
            rest = mask
            while rest:
                low = rest & -rest
                element = low.bit_length() - 1
                self.by_element[element].append(mask)
                self.conflict[element] |= mask
                rest ^= low
        self.failed = {}

    def packing_bound(self, uncovered):
        count = 0
        pool = uncovered
        while pool:
            low = pool & -pool
            element = low.bit_length() - 1
            count += 1
            pool &= ~self.conflict[element]
        return count

    def can_cover(self, uncovered, slots):
        if not uncovered:
            return True
        if slots == 0:
            return False
        if slots == 1:
            return any(mask & uncovered == uncovered for mask in self.masks)
        known = self.failed.get(uncovered)
        if known is not None and known >= slots:
            return False
        gains = sorted(
            ((mask & uncovered).bit_count() for mask in self.masks),
            reverse=True,
        )
        if sum(gains[:slots]) < uncovered.bit_count():
            self.failed[uncovered] = slots
            return False
        if self.packing_bound(uncovered) > slots:
            self.failed[uncovered] = slots
            return False
        chosen = None
        rest = uncovered
        while rest:
            low = rest & -rest
            element = low.bit_length() - 1
            options = self.by_element[element]
            if chosen is None or len(options) < len(chosen):
                chosen = options
                if len(options) <= 2:
                    break
            rest ^= low
        options = []
        for mask in chosen:
            reduced = mask & uncovered
            if any(reduced | kept == kept for kept in options):
                continue
            options = [kept for kept in options if kept | reduced != reduced]
            options.append(reduced)
        options.sort(key=lambda mask: -mask.bit_count())
        for reduced in options:
            if self.can_cover(uncovered & ~reduced, slots - 1):
                return True
        self.failed[uncovered] = slots
        return False

    def answer(self):
        if not self.possible:
            return -1
        if self.full in self.masks:
            return 1
        largest = max(mask.bit_count() for mask in self.masks)
        size = self.full.bit_count()
        lower = max(
            self.packing_bound(self.full),
            (size + largest - 1) // largest,
        )
        def greedy_from(first):
            uncovered = self.full & ~first
            count = 1
            while uncovered:
                best_mask = max(
                    self.masks,
                    key=lambda mask: (mask & uncovered).bit_count(),
                )
                uncovered &= ~best_mask
                count += 1
            return count

        upper = min(greedy_from(mask) for mask in self.masks)
        slots = lower
        while slots < upper and not self.can_cover(self.full, slots):
            slots += 1
        return slots


def main():
    input_directory = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_directory = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(input_directory)[0]
    with open(os.path.join(input_directory, name), "rb") as handle:
        numbers = iter(map(int, handle.read().split()))
    answers = []
    total = next(numbers, 0)
    for _ in range(total):
        universe_size = next(numbers)
        subset_count = next(numbers)
        subsets = []
        for _ in range(subset_count):
            size = next(numbers)
            mask = 0
            for _ in range(size):
                mask |= 1 << next(numbers)
            subsets.append(mask)
        answers.append(str(Instance(universe_size, subsets).answer()))
    os.makedirs(output_directory, exist_ok=True)
    output_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(output_directory, output_name), "w") as handle:
        handle.write("\n".join(answers) + ("\n" if answers else ""))


if __name__ == "__main__":
    main()
