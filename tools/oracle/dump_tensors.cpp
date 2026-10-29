// Runs one decode of a prompt (given as token ids) through llama.cpp's CPU graph and dumps every graph tensor whose name
// matches a regex to OUTDIR/<name>.f32 at full f32 precision. Used to produce layer-level fixtures for the Rust engine (S04/S11).
// Build: g++ -O1 -std=c++17 dump_tensors.cpp -I$O/src/include -I$O/src/ggml/include -L$O/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$O/build/bin
// Usage: dump_tensors MODEL.gguf OUTDIR IDS(comma separated) REGEX [n_threads]
// File: "TFX1", i32 ne[4], f32 data (ne[0] fastest). Quantised/f16 tensors are converted to f32; non-contiguous views are gathered.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <sstream>
#include <string>
#include <vector>
#include <sys/stat.h>

struct Ctx { std::regex re; std::string dir; int dumped = 0; };

static bool cb(struct ggml_tensor *t, bool ask, void *ud) {
    Ctx *c = (Ctx *) ud;
    std::string name = t->name;
    if (!std::regex_search(name, c->re)) return !ask ? true : false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 && !ggml_get_type_traits(t->type)->to_float) return true;
    int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        size_t row = t->ne[0] * sizeof(float); int64_t k = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++) for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
            ggml_backend_tensor_get(t, out.data() + k, i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], row); k += t->ne[0];
        }
    } else {
        std::vector<uint8_t> raw(ggml_nbytes(t)); ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        const ggml_type_traits *tr = ggml_get_type_traits(t->type); int64_t rowb = ggml_row_size(t->type, t->ne[0]);
        for (int64_t r = 0; r < n / t->ne[0]; r++) tr->to_float(raw.data() + r * rowb, out.data() + r * t->ne[0], t->ne[0]);
    }
    std::string safe = name; for (auto &ch : safe) if (ch == '/' || ch == ' ') ch = '_';
    std::string path = c->dir + "/" + safe + ".f32";
    FILE *f = fopen(path.c_str(), "wb"); fwrite("TFX1", 1, 4, f);
    int32_t ne[4] = {(int32_t) t->ne[0], (int32_t) t->ne[1], (int32_t) t->ne[2], (int32_t) t->ne[3]}; fwrite(ne, 4, 4, f);
    fwrite(out.data(), sizeof(float), n, f); fclose(f); c->dumped++;
    return true;
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s MODEL OUTDIR IDS REGEX [threads]\n", argv[0]); return 2; }
    Ctx c{std::regex(argv[4]), argv[2]}; mkdir(argv[2], 0755);
    std::vector<llama_token> ids; std::stringstream ss(argv[3]); std::string tok; while (std::getline(ss, tok, ',')) ids.push_back(atoi(tok.c_str()));
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model *m = llama_model_load_from_file(argv[1], mp); if (!m) { fprintf(stderr, "load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params(); const uint32_t need = (uint32_t) ids.size() + 16; const uint32_t sz = need > 2048 ? need : 2048; // prompts over 2048 tokens (QSA tests) get a context and ubatch that fit
    cp.n_ctx = sz; cp.n_batch = sz; cp.n_ubatch = sz; cp.cb_eval = cb; cp.cb_eval_user_data = &c;
    cp.n_threads = cp.n_threads_batch = argc > 5 ? atoi(argv[5]) : 8;
    llama_context *ctx = llama_init_from_model(m, cp); if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    llama_batch b = llama_batch_get_one(ids.data(), (int32_t) ids.size());
    int rc = llama_decode(ctx, b);
    fprintf(stderr, "decode rc=%d, dumped %d tensors\n", rc, c.dumped);
    llama_free(ctx); llama_model_free(m); return rc;
}
