# LeetCode

A collection of my LeetCode solutions in Python, organized by problem topic instead of by submission order.

## Purpose

This repository is where I keep my LeetCode practice as I work through data structures and algorithms. Grouping solutions by topic makes it easier to review a specific pattern (for example, all sliding window problems) instead of scrolling through solutions in the order they were solved.

## Topics Covered

- Array
- Binary Search
- Bit Manipulation
- Dynamic Programming
- Enumeration
- Graph
- Greedy
- Hash Table
- Heap
- Linked List
- Math
- Prefix Sum
- Segment Tree
- Sliding Window
- Sorting
- Stack
- String
- Trees
- Trie
- Two Pointers

## Repository Structure

```
LeetCode/
├── array/
├── binary_search/
├── bit_manipulation/
├── dynamic_programming/
├── enumeration/
├── graph/
├── greedy/
├── hash_table/
├── heap/
├── linked_list/
├── math/
├── prefix_sum/
├── segment_tree/
├── sliding_window/
├── sorting/
├── stack/
├── string/
├── trees/
├── trie/
├── two_pointers/
├── .gitignore
├── LICENSE
└── README.md
```

Each topic folder only exists if there is at least one solved problem for it.

## How Solutions Are Organized

- Every problem has its own folder, named as `NNNN-problem-slug`, where `NNNN` is the LeetCode problem number.
- Inside each problem folder:
  - `NNNN-problem-slug.py` — the solution.
  - `README.md` — the original problem statement, as provided by LeetCode.
- A problem folder lives under the topic folder that best matches the technique used in its solution (for example, a two-pointer solution goes under `two_pointers/`, a solution using a segment tree goes under `segment_tree/`).
- A few problems have more than one solution with a different approach (for example, a brute-force version alongside an optimized one). In those cases, both files are kept in the same problem folder with a suffix describing the approach, such as `-brute-force` or `-sorting`.

## Python Version

The repository does not declare a specific Python version (no `requirements.txt` or version file). Based on the type hints used across the solutions (`typing.List`, and in some files the newer built-in generics like `list[int]`), the code targets Python 3.9 or newer.

## Progress

- Problems solved: 100
- Topics covered: 20

<!---LeetCode Topics Start-->
# LeetCode Topics
## Hash Table
|  |
| ------- |
| [1096-brace-expansion-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1096-brace-expansion-ii) |
| [1202-smallest-string-with-swaps](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1202-smallest-string-with-swaps) |
| [1357-apply-discount-every-n-orders](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1357-apply-discount-every-n-orders) |
| [1807-evaluate-the-bracket-pairs-of-a-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1807-evaluate-the-bracket-pairs-of-a-string) |
| [2747-count-zero-request-servers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2747-count-zero-request-servers) |
| [2897-apply-operations-on-array-to-maximize-sum-of-squares](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2897-apply-operations-on-array-to-maximize-sum-of-squares) |
| [2913-subarrays-distinct-element-sum-of-squares-i](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2913-subarrays-distinct-element-sum-of-squares-i) |
| [2916-subarrays-distinct-element-sum-of-squares-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2916-subarrays-distinct-element-sum-of-squares-ii) |
| [3331-find-subtree-sizes-after-changes](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3331-find-subtree-sizes-after-changes) |
| [3505-minimum-operations-to-make-elements-within-k-subarrays-equal](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3505-minimum-operations-to-make-elements-within-k-subarrays-equal) |
| [3551-minimum-swaps-to-sort-by-digit-sum](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3551-minimum-swaps-to-sort-by-digit-sum) |
| [3934-smallest-unique-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3934-smallest-unique-subarray) |
## String
|  |
| ------- |
| [0020-valid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0020-valid-parentheses) |
| [0022-generate-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0022-generate-parentheses) |
| [0032-longest-valid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0032-longest-valid-parentheses) |
| [0301-remove-invalid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0301-remove-invalid-parentheses) |
| [0678-valid-parenthesis-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0678-valid-parenthesis-string) |
| [0856-score-of-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0856-score-of-parentheses) |
| [0921-minimum-add-to-make-parentheses-valid](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0921-minimum-add-to-make-parentheses-valid) |
| [1021-remove-outermost-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1021-remove-outermost-parentheses) |
| [1096-brace-expansion-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1096-brace-expansion-ii) |
| [1111-maximum-nesting-depth-of-two-valid-parentheses-strings](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1111-maximum-nesting-depth-of-two-valid-parentheses-strings) |
| [1190-reverse-substrings-between-each-pair-of-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1190-reverse-substrings-between-each-pair-of-parentheses) |
| [1202-smallest-string-with-swaps](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1202-smallest-string-with-swaps) |
| [1541-minimum-insertions-to-balance-a-parentheses-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1541-minimum-insertions-to-balance-a-parentheses-string) |
| [1614-maximum-nesting-depth-of-the-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1614-maximum-nesting-depth-of-the-parentheses) |
| [1807-evaluate-the-bracket-pairs-of-a-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1807-evaluate-the-bracket-pairs-of-a-string) |
| [2086-minimum-number-of-food-buckets-to-feed-the-hamsters](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2086-minimum-number-of-food-buckets-to-feed-the-hamsters) |
| [2124-check-if-all-as-appears-before-all-bs](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2124-check-if-all-as-appears-before-all-bs) |
| [2243-calculate-digit-sum-of-a-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2243-calculate-digit-sum-of-a-string) |
| [2409-count-days-spent-together](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2409-count-days-spent-together) |
| [2914-minimum-number-of-changes-to-make-binary-string-beautiful](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2914-minimum-number-of-changes-to-make-binary-string-beautiful) |
| [3331-find-subtree-sizes-after-changes](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3331-find-subtree-sizes-after-changes) |
| [3561-resulting-string-after-adjacent-removals](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3561-resulting-string-after-adjacent-removals) |
| [3841-palindromic-path-queries-in-a-tree](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3841-palindromic-path-queries-in-a-tree) |
| [3863-minimum-operations-to-sort-a-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3863-minimum-operations-to-sort-a-string) |
| [3970-shortest-path-with-at-most-k-consecutive-identical-characters](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3970-shortest-path-with-at-most-k-consecutive-identical-characters) |
## Backtracking
|  |
| ------- |
| [0022-generate-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0022-generate-parentheses) |
| [0301-remove-invalid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0301-remove-invalid-parentheses) |
| [1096-brace-expansion-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1096-brace-expansion-ii) |
## Stack
|  |
| ------- |
| [0020-valid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0020-valid-parentheses) |
| [0032-longest-valid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0032-longest-valid-parentheses) |
| [0678-valid-parenthesis-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0678-valid-parenthesis-string) |
| [0856-score-of-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0856-score-of-parentheses) |
| [0921-minimum-add-to-make-parentheses-valid](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0921-minimum-add-to-make-parentheses-valid) |
| [1021-remove-outermost-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1021-remove-outermost-parentheses) |
| [1096-brace-expansion-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1096-brace-expansion-ii) |
| [1111-maximum-nesting-depth-of-two-valid-parentheses-strings](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1111-maximum-nesting-depth-of-two-valid-parentheses-strings) |
| [1190-reverse-substrings-between-each-pair-of-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1190-reverse-substrings-between-each-pair-of-parentheses) |
| [1541-minimum-insertions-to-balance-a-parentheses-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1541-minimum-insertions-to-balance-a-parentheses-string) |
| [1614-maximum-nesting-depth-of-the-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1614-maximum-nesting-depth-of-the-parentheses) |
| [3420-count-non-decreasing-subarrays-after-k-operations](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3420-count-non-decreasing-subarrays-after-k-operations) |
| [3561-resulting-string-after-adjacent-removals](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3561-resulting-string-after-adjacent-removals) |
## Breadth-First Search
|  |
| ------- |
| [0301-remove-invalid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0301-remove-invalid-parentheses) |
| [1096-brace-expansion-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1096-brace-expansion-ii) |
| [1202-smallest-string-with-swaps](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1202-smallest-string-with-swaps) |
| [1203-sort-items-by-groups-respecting-dependencies](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1203-sort-items-by-groups-respecting-dependencies) |
| [1254-number-of-closed-islands](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1254-number-of-closed-islands) |
| [1267-count-servers-that-communicate](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1267-count-servers-that-communicate) |
| [3619-count-islands-with-total-value-divisible-by-k](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3619-count-islands-with-total-value-divisible-by-k) |
## Sorting
|  |
| ------- |
| [0462-minimum-moves-to-equal-array-elements-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0462-minimum-moves-to-equal-array-elements-ii) |
| [1096-brace-expansion-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1096-brace-expansion-ii) |
| [1202-smallest-string-with-swaps](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1202-smallest-string-with-swaps) |
| [1385-find-the-distance-value-between-two-arrays](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1385-find-the-distance-value-between-two-arrays) |
| [2089-find-target-indices-after-sorting-array](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2089-find-target-indices-after-sorting-array) |
| [2333-minimum-sum-of-squared-difference](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2333-minimum-sum-of-squared-difference) |
| [2567-minimum-score-by-changing-two-elements](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2567-minimum-score-by-changing-two-elements) |
| [2747-count-zero-request-servers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2747-count-zero-request-servers) |
| [3041-maximize-consecutive-elements-in-an-array-after-modification](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3041-maximize-consecutive-elements-in-an-array-after-modification) |
| [3551-minimum-swaps-to-sort-by-digit-sum](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3551-minimum-swaps-to-sort-by-digit-sum) |
| [3727-maximum-alternating-sum-of-squares](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3727-maximum-alternating-sum-of-squares) |
| [3886-sum-of-sortable-integers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3886-sum-of-sortable-integers) |
| [3947-maximum-number-of-items-from-sale-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3947-maximum-number-of-items-from-sale-ii) |
## Array
|  |
| ------- |
| [0453-minimum-moves-to-equal-array-elements](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0453-minimum-moves-to-equal-array-elements) |
| [0462-minimum-moves-to-equal-array-elements-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0462-minimum-moves-to-equal-array-elements-ii) |
| [1202-smallest-string-with-swaps](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1202-smallest-string-with-swaps) |
| [1254-number-of-closed-islands](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1254-number-of-closed-islands) |
| [1267-count-servers-that-communicate](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1267-count-servers-that-communicate) |
| [1352-product-of-the-last-k-numbers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1352-product-of-the-last-k-numbers) |
| [1357-apply-discount-every-n-orders](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1357-apply-discount-every-n-orders) |
| [1385-find-the-distance-value-between-two-arrays](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1385-find-the-distance-value-between-two-arrays) |
| [1524-number-of-sub-arrays-with-odd-sum](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1524-number-of-sub-arrays-with-odd-sum) |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
| [1606-find-servers-that-handled-most-number-of-requests](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1606-find-servers-that-handled-most-number-of-requests) |
| [1807-evaluate-the-bracket-pairs-of-a-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1807-evaluate-the-bracket-pairs-of-a-string) |
| [1882-process-tasks-using-servers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1882-process-tasks-using-servers) |
| [1929-concatenation-of-array](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1929-concatenation-of-array) |
| [2089-find-target-indices-after-sorting-array](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2089-find-target-indices-after-sorting-array) |
| [2097-valid-arrangement-of-pairs](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2097-valid-arrangement-of-pairs) |
| [2256-minimum-average-difference](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2256-minimum-average-difference) |
| [2267-check-if-there-is-a-valid-parentheses-string-path](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2267-check-if-there-is-a-valid-parentheses-string-path) |
| [2333-minimum-sum-of-squared-difference](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2333-minimum-sum-of-squared-difference) |
| [2567-minimum-score-by-changing-two-elements](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2567-minimum-score-by-changing-two-elements) |
| [2747-count-zero-request-servers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2747-count-zero-request-servers) |
| [2778-sum-of-squares-of-special-elements](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2778-sum-of-squares-of-special-elements) |
| [2897-apply-operations-on-array-to-maximize-sum-of-squares](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2897-apply-operations-on-array-to-maximize-sum-of-squares) |
| [2913-subarrays-distinct-element-sum-of-squares-i](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2913-subarrays-distinct-element-sum-of-squares-i) |
| [2916-subarrays-distinct-element-sum-of-squares-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2916-subarrays-distinct-element-sum-of-squares-ii) |
| [3041-maximize-consecutive-elements-in-an-array-after-modification](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3041-maximize-consecutive-elements-in-an-array-after-modification) |
| [3105-longest-strictly-increasing-or-strictly-decreasing-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3105-longest-strictly-increasing-or-strictly-decreasing-subarray) |
| [3331-find-subtree-sizes-after-changes](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3331-find-subtree-sizes-after-changes) |
| [3364-minimum-positive-sum-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3364-minimum-positive-sum-subarray) |
| [3411-maximum-subarray-with-equal-products](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3411-maximum-subarray-with-equal-products) |
| [3420-count-non-decreasing-subarrays-after-k-operations](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3420-count-non-decreasing-subarrays-after-k-operations) |
| [3505-minimum-operations-to-make-elements-within-k-subarrays-equal](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3505-minimum-operations-to-make-elements-within-k-subarrays-equal) |
| [3551-minimum-swaps-to-sort-by-digit-sum](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3551-minimum-swaps-to-sort-by-digit-sum) |
| [3619-count-islands-with-total-value-divisible-by-k](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3619-count-islands-with-total-value-divisible-by-k) |
| [3644-maximum-k-to-sort-a-permutation](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3644-maximum-k-to-sort-a-permutation) |
| [3665-twisted-mirror-path-count](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3665-twisted-mirror-path-count) |
| [3693-climbing-stairs-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3693-climbing-stairs-ii) |
| [3727-maximum-alternating-sum-of-squares](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3727-maximum-alternating-sum-of-squares) |
| [3736-minimum-moves-to-equal-array-elements-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3736-minimum-moves-to-equal-array-elements-iii) |
| [3841-palindromic-path-queries-in-a-tree](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3841-palindromic-path-queries-in-a-tree) |
| [3886-sum-of-sortable-integers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3886-sum-of-sortable-integers) |
| [3934-smallest-unique-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3934-smallest-unique-subarray) |
| [3942-minimum-operations-to-sort-a-permutation](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3942-minimum-operations-to-sort-a-permutation) |
| [3946-maximum-number-of-items-from-sale-i](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3946-maximum-number-of-items-from-sale-i) |
| [3947-maximum-number-of-items-from-sale-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3947-maximum-number-of-items-from-sale-ii) |
## Bracket Sequences
|  |
| ------- |
| [0020-valid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0020-valid-parentheses) |
| [0022-generate-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0022-generate-parentheses) |
| [0032-longest-valid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0032-longest-valid-parentheses) |
| [0678-valid-parenthesis-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0678-valid-parenthesis-string) |
| [0856-score-of-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0856-score-of-parentheses) |
| [0921-minimum-add-to-make-parentheses-valid](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0921-minimum-add-to-make-parentheses-valid) |
| [1021-remove-outermost-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1021-remove-outermost-parentheses) |
| [1111-maximum-nesting-depth-of-two-valid-parentheses-strings](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1111-maximum-nesting-depth-of-two-valid-parentheses-strings) |
| [1190-reverse-substrings-between-each-pair-of-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1190-reverse-substrings-between-each-pair-of-parentheses) |
| [1541-minimum-insertions-to-balance-a-parentheses-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1541-minimum-insertions-to-balance-a-parentheses-string) |
| [1614-maximum-nesting-depth-of-the-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1614-maximum-nesting-depth-of-the-parentheses) |
| [2267-check-if-there-is-a-valid-parentheses-string-path](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2267-check-if-there-is-a-valid-parentheses-string-path) |
## Dynamic Programming
|  |
| ------- |
| [0022-generate-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0022-generate-parentheses) |
| [0032-longest-valid-parentheses](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0032-longest-valid-parentheses) |
| [0678-valid-parenthesis-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0678-valid-parenthesis-string) |
| [1524-number-of-sub-arrays-with-odd-sum](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1524-number-of-sub-arrays-with-odd-sum) |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
| [2086-minimum-number-of-food-buckets-to-feed-the-hamsters](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2086-minimum-number-of-food-buckets-to-feed-the-hamsters) |
| [2267-check-if-there-is-a-valid-parentheses-string-path](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2267-check-if-there-is-a-valid-parentheses-string-path) |
| [3041-maximize-consecutive-elements-in-an-array-after-modification](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3041-maximize-consecutive-elements-in-an-array-after-modification) |
| [3505-minimum-operations-to-make-elements-within-k-subarrays-equal](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3505-minimum-operations-to-make-elements-within-k-subarrays-equal) |
| [3665-twisted-mirror-path-count](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3665-twisted-mirror-path-count) |
| [3693-climbing-stairs-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3693-climbing-stairs-ii) |
| [3946-maximum-number-of-items-from-sale-i](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3946-maximum-number-of-items-from-sale-i) |
## Matrix
|  |
| ------- |
| [1254-number-of-closed-islands](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1254-number-of-closed-islands) |
| [1267-count-servers-that-communicate](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1267-count-servers-that-communicate) |
| [2267-check-if-there-is-a-valid-parentheses-string-path](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2267-check-if-there-is-a-valid-parentheses-string-path) |
| [3619-count-islands-with-total-value-divisible-by-k](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3619-count-islands-with-total-value-divisible-by-k) |
| [3665-twisted-mirror-path-count](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3665-twisted-mirror-path-count) |
## Greedy
|  |
| ------- |
| [0678-valid-parenthesis-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0678-valid-parenthesis-string) |
| [0921-minimum-add-to-make-parentheses-valid](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0921-minimum-add-to-make-parentheses-valid) |
| [1541-minimum-insertions-to-balance-a-parentheses-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1541-minimum-insertions-to-balance-a-parentheses-string) |
| [2086-minimum-number-of-food-buckets-to-feed-the-hamsters](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2086-minimum-number-of-food-buckets-to-feed-the-hamsters) |
| [2333-minimum-sum-of-squared-difference](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2333-minimum-sum-of-squared-difference) |
| [2567-minimum-score-by-changing-two-elements](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2567-minimum-score-by-changing-two-elements) |
| [2897-apply-operations-on-array-to-maximize-sum-of-squares](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2897-apply-operations-on-array-to-maximize-sum-of-squares) |
| [3723-maximize-sum-of-squares-of-digits](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3723-maximize-sum-of-squares-of-digits) |
| [3727-maximum-alternating-sum-of-squares](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3727-maximum-alternating-sum-of-squares) |
| [3789-minimum-cost-to-acquire-required-items](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3789-minimum-cost-to-acquire-required-items) |
| [3946-maximum-number-of-items-from-sale-i](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3946-maximum-number-of-items-from-sale-i) |
| [3947-maximum-number-of-items-from-sale-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3947-maximum-number-of-items-from-sale-ii) |
## Simulation
|  |
| ------- |
| [1606-find-servers-that-handled-most-number-of-requests](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1606-find-servers-that-handled-most-number-of-requests) |
| [1929-concatenation-of-array](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1929-concatenation-of-array) |
| [2243-calculate-digit-sum-of-a-string](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2243-calculate-digit-sum-of-a-string) |
| [3360-stone-removal-game](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3360-stone-removal-game) |
| [3561-resulting-string-after-adjacent-removals](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3561-resulting-string-after-adjacent-removals) |
## Binary Search
|  |
| ------- |
| [1201-ugly-number-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1201-ugly-number-iii) |
| [1385-find-the-distance-value-between-two-arrays](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1385-find-the-distance-value-between-two-arrays) |
| [2089-find-target-indices-after-sorting-array](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2089-find-target-indices-after-sorting-array) |
| [2333-minimum-sum-of-squared-difference](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2333-minimum-sum-of-squared-difference) |
| [3934-smallest-unique-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3934-smallest-unique-subarray) |
## Heap (Priority Queue)
|  |
| ------- |
| [1606-find-servers-that-handled-most-number-of-requests](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1606-find-servers-that-handled-most-number-of-requests) |
| [1882-process-tasks-using-servers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1882-process-tasks-using-servers) |
| [2333-minimum-sum-of-squared-difference](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2333-minimum-sum-of-squared-difference) |
| [3505-minimum-operations-to-make-elements-within-k-subarrays-equal](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3505-minimum-operations-to-make-elements-within-k-subarrays-equal) |
| [3947-maximum-number-of-items-from-sale-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3947-maximum-number-of-items-from-sale-ii) |
| [3970-shortest-path-with-at-most-k-consecutive-identical-characters](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3970-shortest-path-with-at-most-k-consecutive-identical-characters) |
## Enumeration
|  |
| ------- |
| [2778-sum-of-squares-of-special-elements](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2778-sum-of-squares-of-special-elements) |
| [3411-maximum-subarray-with-equal-products](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3411-maximum-subarray-with-equal-products) |
| [3886-sum-of-sortable-integers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3886-sum-of-sortable-integers) |
## Bit Manipulation
|  |
| ------- |
| [2897-apply-operations-on-array-to-maximize-sum-of-squares](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2897-apply-operations-on-array-to-maximize-sum-of-squares) |
| [3644-maximum-k-to-sort-a-permutation](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3644-maximum-k-to-sort-a-permutation) |
| [3841-palindromic-path-queries-in-a-tree](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3841-palindromic-path-queries-in-a-tree) |
## Math
|  |
| ------- |
| [0453-minimum-moves-to-equal-array-elements](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0453-minimum-moves-to-equal-array-elements) |
| [0462-minimum-moves-to-equal-array-elements-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/0462-minimum-moves-to-equal-array-elements-ii) |
| [1201-ugly-number-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1201-ugly-number-iii) |
| [1352-product-of-the-last-k-numbers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1352-product-of-the-last-k-numbers) |
| [1524-number-of-sub-arrays-with-odd-sum](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1524-number-of-sub-arrays-with-odd-sum) |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
| [2409-count-days-spent-together](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2409-count-days-spent-together) |
| [3360-stone-removal-game](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3360-stone-removal-game) |
| [3411-maximum-subarray-with-equal-products](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3411-maximum-subarray-with-equal-products) |
| [3505-minimum-operations-to-make-elements-within-k-subarrays-equal](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3505-minimum-operations-to-make-elements-within-k-subarrays-equal) |
| [3723-maximize-sum-of-squares-of-digits](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3723-maximize-sum-of-squares-of-digits) |
| [3736-minimum-moves-to-equal-array-elements-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3736-minimum-moves-to-equal-array-elements-iii) |
| [3789-minimum-cost-to-acquire-required-items](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3789-minimum-cost-to-acquire-required-items) |
| [3886-sum-of-sortable-integers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3886-sum-of-sortable-integers) |
## Binary Indexed Tree
|  |
| ------- |
| [2913-subarrays-distinct-element-sum-of-squares-i](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2913-subarrays-distinct-element-sum-of-squares-i) |
| [2916-subarrays-distinct-element-sum-of-squares-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2916-subarrays-distinct-element-sum-of-squares-ii) |
| [3841-palindromic-path-queries-in-a-tree](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3841-palindromic-path-queries-in-a-tree) |
## Segment Tree
|  |
| ------- |
| [2913-subarrays-distinct-element-sum-of-squares-i](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2913-subarrays-distinct-element-sum-of-squares-i) |
| [2916-subarrays-distinct-element-sum-of-squares-ii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2916-subarrays-distinct-element-sum-of-squares-ii) |
| [3420-count-non-decreasing-subarrays-after-k-operations](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3420-count-non-decreasing-subarrays-after-k-operations) |
| [3841-palindromic-path-queries-in-a-tree](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3841-palindromic-path-queries-in-a-tree) |
## Divide and Conquer
|  |
| ------- |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
| [3841-palindromic-path-queries-in-a-tree](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3841-palindromic-path-queries-in-a-tree) |
## Tree
|  |
| ------- |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
| [3331-find-subtree-sizes-after-changes](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3331-find-subtree-sizes-after-changes) |
| [3841-palindromic-path-queries-in-a-tree](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3841-palindromic-path-queries-in-a-tree) |
## Union-Find
|  |
| ------- |
| [1202-smallest-string-with-swaps](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1202-smallest-string-with-swaps) |
| [1254-number-of-closed-islands](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1254-number-of-closed-islands) |
| [1267-count-servers-that-communicate](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1267-count-servers-that-communicate) |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
| [2076-process-restricted-friend-requests](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2076-process-restricted-friend-requests) |
| [3619-count-islands-with-total-value-divisible-by-k](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3619-count-islands-with-total-value-divisible-by-k) |
## Binary Search Tree
|  |
| ------- |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
## Memoization
|  |
| ------- |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
## Combinatorics
|  |
| ------- |
| [1201-ugly-number-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1201-ugly-number-iii) |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
## Binary Tree
|  |
| ------- |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
## Fermat's Little Theorem
|  |
| ------- |
| [1569-number-of-ways-to-reorder-array-to-get-same-bst](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1569-number-of-ways-to-reorder-array-to-get-same-bst) |
## Depth-First Search
|  |
| ------- |
| [1202-smallest-string-with-swaps](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1202-smallest-string-with-swaps) |
| [1203-sort-items-by-groups-respecting-dependencies](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1203-sort-items-by-groups-respecting-dependencies) |
| [1254-number-of-closed-islands](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1254-number-of-closed-islands) |
| [1267-count-servers-that-communicate](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1267-count-servers-that-communicate) |
| [2097-valid-arrangement-of-pairs](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2097-valid-arrangement-of-pairs) |
| [3331-find-subtree-sizes-after-changes](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3331-find-subtree-sizes-after-changes) |
| [3619-count-islands-with-total-value-divisible-by-k](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3619-count-islands-with-total-value-divisible-by-k) |
| [3841-palindromic-path-queries-in-a-tree](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3841-palindromic-path-queries-in-a-tree) |
## Graph Theory
|  |
| ------- |
| [1203-sort-items-by-groups-respecting-dependencies](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1203-sort-items-by-groups-respecting-dependencies) |
| [2076-process-restricted-friend-requests](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2076-process-restricted-friend-requests) |
| [2097-valid-arrangement-of-pairs](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2097-valid-arrangement-of-pairs) |
| [3970-shortest-path-with-at-most-k-consecutive-identical-characters](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3970-shortest-path-with-at-most-k-consecutive-identical-characters) |
## Shortest Path
|  |
| ------- |
| [3970-shortest-path-with-at-most-k-consecutive-identical-characters](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3970-shortest-path-with-at-most-k-consecutive-identical-characters) |
## Sliding Window
|  |
| ------- |
| [2747-count-zero-request-servers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2747-count-zero-request-servers) |
| [3364-minimum-positive-sum-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3364-minimum-positive-sum-subarray) |
| [3411-maximum-subarray-with-equal-products](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3411-maximum-subarray-with-equal-products) |
| [3420-count-non-decreasing-subarrays-after-k-operations](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3420-count-non-decreasing-subarrays-after-k-operations) |
| [3505-minimum-operations-to-make-elements-within-k-subarrays-equal](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3505-minimum-operations-to-make-elements-within-k-subarrays-equal) |
## Two Pointers
|  |
| ------- |
| [1385-find-the-distance-value-between-two-arrays](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1385-find-the-distance-value-between-two-arrays) |
## Counting
|  |
| ------- |
| [1267-count-servers-that-communicate](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1267-count-servers-that-communicate) |
## Ordered Set
|  |
| ------- |
| [1606-find-servers-that-handled-most-number-of-requests](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1606-find-servers-that-handled-most-number-of-requests) |
## Queue
|  |
| ------- |
| [3420-count-non-decreasing-subarrays-after-k-operations](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3420-count-non-decreasing-subarrays-after-k-operations) |
## Monotonic Stack
|  |
| ------- |
| [3420-count-non-decreasing-subarrays-after-k-operations](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3420-count-non-decreasing-subarrays-after-k-operations) |
## Monotonic Queue
|  |
| ------- |
| [3420-count-non-decreasing-subarrays-after-k-operations](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3420-count-non-decreasing-subarrays-after-k-operations) |
## Prefix Sum
|  |
| ------- |
| [1352-product-of-the-last-k-numbers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1352-product-of-the-last-k-numbers) |
| [1524-number-of-sub-arrays-with-odd-sum](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1524-number-of-sub-arrays-with-odd-sum) |
| [2256-minimum-average-difference](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2256-minimum-average-difference) |
| [3364-minimum-positive-sum-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3364-minimum-positive-sum-subarray) |
## Design
|  |
| ------- |
| [1352-product-of-the-last-k-numbers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1352-product-of-the-last-k-numbers) |
| [1357-apply-discount-every-n-orders](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1357-apply-discount-every-n-orders) |
## Data Stream
|  |
| ------- |
| [1352-product-of-the-last-k-numbers](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1352-product-of-the-last-k-numbers) |
## Number Theory
|  |
| ------- |
| [1201-ugly-number-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1201-ugly-number-iii) |
| [3411-maximum-subarray-with-equal-products](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3411-maximum-subarray-with-equal-products) |
## Rolling Hash
|  |
| ------- |
| [3934-smallest-unique-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3934-smallest-unique-subarray) |
## Suffix Array
|  |
| ------- |
| [3934-smallest-unique-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3934-smallest-unique-subarray) |
## Hash Function
|  |
| ------- |
| [3934-smallest-unique-subarray](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/3934-smallest-unique-subarray) |
## Least Common Multiple
|  |
| ------- |
| [1201-ugly-number-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1201-ugly-number-iii) |
## Euclidean Algorithm
|  |
| ------- |
| [1201-ugly-number-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1201-ugly-number-iii) |
## Greatest Common Divisor
|  |
| ------- |
| [1201-ugly-number-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1201-ugly-number-iii) |
## Inclusion-Exclusion Principle
|  |
| ------- |
| [1201-ugly-number-iii](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1201-ugly-number-iii) |
## Topological Sort
|  |
| ------- |
| [1203-sort-items-by-groups-respecting-dependencies](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1203-sort-items-by-groups-respecting-dependencies) |
## Directed Acyclic Graph
|  |
| ------- |
| [1203-sort-items-by-groups-respecting-dependencies](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/1203-sort-items-by-groups-respecting-dependencies) |
## Eulerian Circuit
|  |
| ------- |
| [2097-valid-arrangement-of-pairs](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2097-valid-arrangement-of-pairs) |
## Eulerian Path
|  |
| ------- |
| [2097-valid-arrangement-of-pairs](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2097-valid-arrangement-of-pairs) |
## Semi-Eulerian Graph
|  |
| ------- |
| [2097-valid-arrangement-of-pairs](https://github.com/Shiva-Kumar-S-M/LeetCode/tree/master/2097-valid-arrangement-of-pairs) |
<!---LeetCode Topics End-->