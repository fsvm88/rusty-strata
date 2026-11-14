"""S02-O9 golden: libstdc++'s std::sort order on length keys, for crates/strata-tok/src/stdsort.rs.

Writes testdata/tokenizer/std_sort.json: seeded random length vectors (heavy ties, sizes from 0 to 500 across the
insertion threshold of 16 and the depth limit), each with the permutation std::sort leaves (std_sort_order.cpp, built
with the system C++ compiler's libstdc++, the same family llama.cpp was built with).

Usage: gen_std_sort.py STD_SORT_ORDER_BIN OUT_JSON
"""
import json
import random
import subprocess
import sys

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (2 <= len(sys.argv) - 1 <= 2):
    sys.exit("usage: gen_std_sort.py <binary> <out.json>")

sys.dont_write_bytecode = True


def main():
    binary, out_json = sys.argv[1], sys.argv[2]
    rng = random.Random(20261103)
    sizes = list(range(0, 40)) + [63, 64, 65, 100, 127, 128, 200, 300, 500]
    lens_list = []
    for n in sizes:
        for _ in range(3 if n < 40 else 2):
            hi = rng.choice([1, 2, 4, 8, 30])
            lens_list.append([rng.randrange(hi + 1) for _ in range(n)])
    # structured inputs: sorted, reversed, sawtooth, organ pipe, two-valued. These drive libstdc++'s depth limit into its
    # heap fallback (partial_sort), which random inputs of this size never reach
    for n in (17, 40, 100, 257, 399):
        lens_list += [
            list(range(n)),
            list(range(n))[::-1],
            [i % 7 for i in range(n)],
            [i if i < n // 2 else n - i for i in range(n)],
            [(i * 37) % 11 for i in range(n)],
            [i if i % 2 == 0 else n - i for i in range(n)],
            [int(i > n // 2) for i in range(n)],
        ]
    stdin = "".join(f"{len(v)} " + " ".join(map(str, v)) + "\n" for v in lens_list)
    out = subprocess.run([binary], input=stdin, capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()
    assert len(lines) == len(lens_list)
    cases = []
    for v, line in zip(lens_list, lines):
        order = [int(x) for x in line.split()]
        assert sorted(order) == list(range(len(v)))
        cases.append({"lens": v, "order": order})
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "provenance": {
                "generator": "tools/oracle/gen_std_sort.py",
                "oracle": "tools/oracle/std_sort_order.cpp (std::sort, key = length, longest first)",
            },
            "cases": cases,
        }, f, separators=(",", ":"))
        f.write("\n")
    print(f"{len(cases)} cases")


if __name__ == "__main__":
    main()
