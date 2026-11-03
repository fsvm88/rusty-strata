// S02-O9 helper: the order std::sort leaves a vector of ids in, when the key is the text length (longest first), the
// comparator llama.cpp uses for its special-token cache (llama-vocab.cpp, the `cache_special_tokens` sort).
// Input (stdin): lines of "n len_0 ... len_{n-1}". Output: one line per input, the sorted ids (the ids start as 0..n-1,
// in order, as llama.cpp builds the cache). Build: c++ -O2 -std=c++17 std_sort_order.cpp -o std_sort_order
#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
    long n;
    while (std::scanf("%ld", &n) == 1) {
        std::vector<size_t> len(n);
        for (long i = 0; i < n; i++) {
            unsigned long v;
            std::scanf("%lu", &v);
            len[i] = v;
        }
        std::vector<int> ids(n);
        for (long i = 0; i < n; i++) ids[i] = (int)i;
        std::sort(ids.begin(), ids.end(), [&](int a, int b) { return len[a] > len[b]; });
        for (long i = 0; i < n; i++) std::printf(i ? " %d" : "%d", ids[i]);
        std::printf("\n");
    }
    return 0;
}
