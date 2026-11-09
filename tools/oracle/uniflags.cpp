// Dumps llama.cpp's own code point classes (unicode_cpt_flags_from_cpt) as ranges: lines "NAME lo hi" (hex) for L, M, N, P, S and
// whitespace over every code point below 0x110000 (surrogates skipped). Used to generate the strata-tok class tables, so the
// tables are llama.cpp's, not the Unicode version of whatever regex library generated them.
// Build: c++ -O2 -std=c++17 -I<llama>/src uniflags.cpp -L<build>/bin -lllama -Wl,-rpath,<build>/bin -o uniflags
#include <cstdio>
#include "unicode.h"
int main() {
    struct { const char * n; bool (*f)(const unicode_cpt_flags &); } cl[] = {
        {"LETTER", [](const unicode_cpt_flags & x) { return (bool) x.is_letter; }},
        {"MARK", [](const unicode_cpt_flags & x) { return (bool) x.is_accent_mark; }},
        {"NUMBER", [](const unicode_cpt_flags & x) { return (bool) x.is_number; }},
        {"PUNCT", [](const unicode_cpt_flags & x) { return (bool) x.is_punctuation; }},
        {"SYMBOL", [](const unicode_cpt_flags & x) { return (bool) x.is_symbol; }},
        {"SPACE", [](const unicode_cpt_flags & x) { return (bool) x.is_whitespace; }},
    };
    for (auto & c : cl) {
        long start = -1;
        for (long cp = 0; cp <= 0x110000; cp++) {
            bool in = cp < 0x110000 && !(cp >= 0xD800 && cp < 0xE000) && c.f(unicode_cpt_flags_from_cpt((uint32_t) cp));
            if (in && start < 0) start = cp;
            if (!in && start >= 0) { std::printf("%s %lx %lx\n", c.n, start, cp - 1); start = -1; }
        }
    }
}
