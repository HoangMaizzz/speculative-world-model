// C interface of mimir_tree.hpp and mimir_select.hpp for scripts/mimir_engine.py. Token buffers are int32; one engine per arm, not thread-safe.
#include "mimir_select.hpp"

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

// the next tokens of a useless source for one document, as add_noise draws them (the generator of source k starts from seed * 1000 + k)
void* rng_new(int seed, int k) { return new mt19937_64((uint64_t)seed * 1000 + k); }
void rng_free(void* g) { delete (mt19937_64*)g; }
void rng_next(void* g, const int* t, int n, int* out) { for (int i = 0; i < n; i++) out[i] = t[(*(mt19937_64*)g)() % n]; }

// ---- scenario 9: K policies on one shared memory. kinds: comma separated
void* ms_new(const char* kinds, int width, double store, int fakes, double noise_prior, double bucket_drafts, double lr, int vocab, const int* eos, int neos, int guide, int seed) {
    vector<string> names; stringstream in(kinds); for (string x; getline(in, x, ',');) names.push_back(x);
    return new Select(names, width, store, fakes, noise_prior, bucket_drafts, lr, vocab, seq(eos, neos), guide, seed);
}
void ms_free(void* h) { delete (Select*)h; }
void ms_add(void* h, const int* t, int n) { ((Select*)h)->add(seq(t, n)); }
void ms_add_noise(void* h, const int* t, int n) { ((Select*)h)->add_noise(seq(t, n)); }
void ms_start(void* h, const int* t, int n) { ((Select*)h)->start(seq(t, n)); }
int ms_build(void* h, int k, const int* ctx, int n, int depth, int* out, int* len) {
    const auto& nodes = ((Select*)h)->build(k, seq(ctx, n), depth).nodes; int i = 0;
    for (auto& p : nodes) { len[i++] = p.len; out = copy(p.tok, p.tok + p.len, out); }
    return i;
}
void ms_learn(void* h, int k, const int* g, int n) { ((Select*)h)->learn(k, g, n); }
void ms_begin(void* h, int who, int horizon) { ((Select*)h)->begin(who, horizon); }
int ms_follow(void* h, int token) { return ((Select*)h)->follow(token); }
// replays the draft with every policy that has calls[k] < 0 and writes its number of drafter calls; returns the time in ms
double ms_replay(void* h, const int* d, int n, int horizon, int* calls) {
    auto& s = *(Select*)h; auto t = Clock::now(); Seq draft = seq(d, n);
    for (size_t k = 0; k < s.members.size(); k++) if (calls[k] < 0) calls[k] = s.replay(k, draft, horizon);
    return ms_since(t);
}
void ms_observe(void* h, const int* d, int nd, int accepted, const int* em, int ne) { ((Select*)h)->observe(seq(d, nd), accepted, seq(em, ne)); }
// the learned weights of all policies, back to back
int ms_weights(void* h, double* out) {
    int n = 0; for (auto& m : ((Select*)h)->members) if (m.rec) { if (out) copy(m.rec->w.begin(), m.rec->w.end(), out + n); n += m.rec->P; }
    return n;
}
}
