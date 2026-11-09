// S02-R048 helper: llama.cpp's own `unicode_regex_split` (the multi-regex splitter behind the deepseek-* pre-tokenizers),
// called through libllama's exported symbol. The regex lists are copied verbatim from llama-vocab.cpp (the strings the
// DEEPSEEK_LLM, DEEPSEEK_CODER and DEEPSEEK3_LLM cases assign to regex_exprs).
// Input (stdin): lines "NAME HEXTEXT" ("-" for the empty text) (NAME one of llm, coder, v3). Output: one line per input, the pieces as hex joined by spaces.
// Build: c++ -O2 -std=c++17 -I<llama>/src regex_split_batch.cpp -L<build>/bin -lllama -Wl,-rpath,<build>/bin -o regex_split_batch
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include "unicode.h"

static std::string unhex(const std::string & h) {
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) out.push_back((char) std::stoi(h.substr(i, 2), nullptr, 16));
    return out;
}

int main() {
    const std::map<std::string, std::vector<std::string>> sets = {
        {"llm", {
                    "[\r\n]",
                    "\\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
                    "\\s?[!-/:-~！-／：-～‘-‟　-。]+",
                    "\\s+$",
                    "[一-龥ࠀ-一가-퟿]+",
                    "\\p{N}+",
        }},
        {"coder", {
                    "[\r\n]",
                    "\\s?\\p{L}+",
                    "\\s?\\p{P}+",
                    "[一-龥ࠀ-一가-퟿]+",
                    "\\p{N}",
        }},
        {"v3", {
                    "\\p{N}{1,3}",
                    "[一-龥぀-ゟ゠-ヿ]+",
                    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
        }},
    };
    char name[32];
    static char buf[1 << 20];
    while (std::scanf("%31s %1048575s", name, buf) == 2) {
        std::string hex = buf[0] == '-' ? "" : buf; // "-" stands for the empty text
        auto words = unicode_regex_split(unhex(hex), sets.at(name), false);
        bool first = true;
        for (auto & w : words) {
            if (!first) std::printf(" ");
            first = false;
            for (unsigned char c : w) std::printf("%02x", c);
        }
        std::printf("\n");
    }
    return 0;
}
