// C interface of mimir_tree.hpp for scripts/mimir_engine.py. Token buffers are int32; one engine per arm, not thread-safe.
#include "mimir_tree.hpp"

struct Handle { Engine e; vector<mt19937_64> rng; };
static Seq seq(const int* t, int n) { return Seq(t, t + n); }

extern "C" {
void* me_new(const char* kind, int width, const double* prior, int stores, int fakes, double noise_prior, double draft_prior, int with_drafts,
             double lr, int vocab, const int* eos, int neos, int seed) {
    auto* h = new Handle{{kind, width, vector<double>(prior, prior + stores), fakes, noise_prior, draft_prior, with_drafts != 0, lr, vocab, seq(eos, neos)}, {}};
    for (int k = 0; k < fakes; k++) h->rng.emplace_back((uint64_t)seed * 1000 + k);
    return h;
}
void me_free(void* h) { delete (Handle*)h; }
void me_add(void* h, int store, const int* t, int n) { ((Handle*)h)->e.add(store, seq(t, n)); }
void me_add_noise(void* h, const int* t, int n) { auto& x = *(Handle*)h; for (size_t k = 0; k < x.rng.size(); k++) x.e.add_noise(k, seq(t, n), x.rng[k]); }
void me_start(void* h, const int* t, int n) { ((Handle*)h)->e.start(seq(t, n)); }
// writes the paths best first: lengths into len, tokens back to back into out (room for width * 16); returns the number of paths
int me_build(void* h, const int* ctx, int n, int depth, int* out, int* len) {
    const auto& nodes = ((Handle*)h)->e.build(seq(ctx, n), depth).nodes; int i = 0;
    for (auto& p : nodes) { len[i++] = p.len; out = copy(p.tok, p.tok + p.len, out); }
    return i;
}
// stop learning for good; memories keep growing
void me_freeze(void* h) { auto* r = ((Handle*)h)->e.rec; if (r) r->lr = 0; }
void me_learn(void* h, const int* g, int n) { ((Handle*)h)->e.learn(g, n); }
void me_observe(void* h, const int* d, int nd, int accepted, const int* em, int ne) { ((Handle*)h)->e.observe(seq(d, nd), accepted, seq(em, ne)); }
int me_weights(void* h, double* out, const double* in) {
    auto* r = ((Handle*)h)->e.rec; if (!r) return 0;
    if (in) copy(in, in + r->P, r->w.begin());
    if (out) copy(r->w.begin(), r->w.end(), out);
    return r->P;
}
// calls of the current request: 4 numbers a call (tokens, nodes, missed, number of losses) and mass, then all losses back to back
int me_calls(void* h, int* info, double* mass, double* losses) {
    auto& c = ((Handle*)h)->e.calls; if (info) for (auto& x : c) {
        *info++ = x.tokens; *info++ = x.nodes; *info++ = x.missed; *info++ = x.losses.size(); *mass++ = x.mass; losses = copy(x.losses.begin(), x.losses.end(), losses);
    }
    return c.size();
}
}
