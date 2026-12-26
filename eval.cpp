// For every sequence of 129 tokens: log-probability of the real next token and the most likely token.
// Optional: layers on the GPU (4th argument) and maximum number of sequences (5th). An existing output is continued.
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4 || argc > 6) { fprintf(stderr, "usage: eval model.gguf tokens.bin output.bin [gpu_layers] [sequences]\n"); return 2; }
    FILE * f = fopen(argv[2], "rb");
    std::vector<int32_t> tokens;
    int32_t v;
    while (fread(&v, 4, 1, f) == 1) tokens.push_back(v);
    fclose(f);
    const int L = 129, n_seq = tokens.size() / L;

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = argc > 4 ? atoi(argv[4]) : 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 512;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_batch b = llama_batch_init(L - 1, 0, 1);
    long done = 0;                              // complete sequences from an earlier run
    if (FILE * previous = fopen(argv[3], "rb")) {
        fseek(previous, 0, SEEK_END);
        done = ftell(previous) / (2 * 4 * (L - 1));
        fclose(previous);
    }
    FILE * out = fopen(argv[3], done ? "r+b" : "wb");
    fseek(out, done * 2 * 4 * (L - 1), SEEK_SET);
    const int limit = argc > 5 && atoi(argv[5]) < n_seq ? atoi(argv[5]) : n_seq;
    const time_t t0 = time(nullptr);
    std::vector<float> lp(L - 1);
    std::vector<int32_t> arg(L - 1);
    for (int s = (int) done; s < limit; s++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        b.n_tokens = L - 1;
        for (int i = 0; i < L - 1; i++) {
            b.token[i] = tokens[s * L + i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        if (llama_decode(ctx, b)) return 1;
        std::vector<const float *> z(L - 1);
        for (int i = 0; i < L - 1; i++) z[i] = llama_get_logits_ith(ctx, i);
        #pragma omp parallel for
        for (int i = 0; i < L - 1; i++) {
            int best = 0;
            for (int k = 1; k < nv; k++) if (z[i][k] > z[i][best]) best = k;
            double sum = 0;
            for (int k = 0; k < nv; k++) sum += std::exp((double) (z[i][k] - z[i][best]));
            lp[i] = (float) (z[i][tokens[s * L + i + 1]] - z[i][best] - std::log(sum));
            arg[i] = best;
        }
        fwrite(lp.data(), 4, L - 1, out);
        fwrite(arg.data(), 4, L - 1, out);
        fflush(out);
        printf("sequence %d/%d %ld s\n", s + 1, limit, (long) (time(nullptr) - t0));
        fflush(stdout);
    }
    fclose(out);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
