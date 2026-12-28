// Scenario 9 (script of 28/12/2026, evening): one decoder that owns K ranking policies and can replay a finished draft with each of them.
// For a fixed draft a policy only decides how many drafter calls produce it, so the calls V_k of every policy follow from the draft alone:
// a call yields its first token plus the part of the draft that lies in the tree built for it.
// All policies read one shared memory: keys of up to 8 tokens for tuned, mimir and mimirx, of up to 4 for fixed and bucket, the same tables
// that each of them has as a separate Engine (tests/test_mimir9.py: every member stays equal to its own Engine).
#pragma once
#include "mimir_tree.hpp"

struct Memory {
    bool wide; int maxn; Table bank, all_drafts, hist, rejected; vector<Table> fake, tails;
    explicit Memory(bool w, int fakes) : wide(w), maxn(w ? 8 : 4), bank(maxn, w, 1 << 20), all_drafts(maxn, w, 1 << 16), hist(maxn, w), rejected(maxn, w) {
        for (int k = 0; k < fakes; k++) fake.emplace_back(maxn, w, 1 << 20);
    }
    void start(const Seq& prompt) { hist = Table(maxn, wide); rejected = Table(maxn, wide); tails.clear(); hist.append(prompt); }
    void observe(const Seq& full, const Seq& d, int accepted, const Seq& emitted, const vector<char>& eos) {      // as Engine::observe
        Seq before(full.end() - min<size_t>(maxn, full.size()), full.end()); size_t a = accepted;
        if (a < min(d.size(), emitted.size()) && a + 1 < d.size()) {
            size_t e = a + 1; while (e < d.size() && !eos[d[e]]) e++;
            if (e > a + 1) {
                Seq s = before; size_t b = s.size() + a + 1; s.insert(s.end(), d.begin(), d.begin() + e);
                if (b > (size_t)maxn) { s.erase(s.begin(), s.begin() + (b - maxn)); b = maxn; }
                if (wide) rejected.append(s, b);
                tails.emplace_back(maxn, wide, 1 << 7); tails.back().append(s, b); if (tails.size() > 4) tails.erase(tails.begin());
            }
        }
        Seq s = before; size_t e = d.size(); if (!wide) for (e = 0; e < d.size() && !eos[d[e]];) e++;
        s.insert(s.end(), d.begin(), d.begin() + e); all_drafts.append(s, before.size());
        s = before; s.insert(s.end(), emitted.begin(), emitted.end()); hist.append(s, before.size());
    }
};

struct Member { string kind; bool noisy; double old; Policy* pol; Mimir* rec; vector<Source> src; Result last; Seq ctx; };

struct Select {
    vector<char> eos; Memory narrow, wide; vector<Member> members; vector<mt19937_64> rng; Seq full, tail; int guide; double store, noise_prior;
    // the guide's replay inside the draft being written: where its current call began, its place in that call's tree
    Seq draft; int room = 0, begun = -1, active = -1; vector<int> alive;
    vector<double> losses;

    // kinds: "tuned", "bucket", ...; a trailing "+" gives the policy the useless sources too
    Select(const vector<string>& kinds, int width, double store_prior, int fakes, double np, double bucket_drafts, double lr, int vocab, const Seq& ends, int g, int seed)
        : eos(1 << 18, 0), narrow(false, fakes), wide(true, fakes), guide(g), store(store_prior), noise_prior(np) {
        for (int e : ends) eos[e] = 1;
        for (int k = 0; k < fakes; k++) rng.emplace_back((uint64_t)seed * 1000 + k);
        for (string kind : kinds) {
            bool noisy = kind.back() == '+'; if (noisy) kind.pop_back();
            Member m{kind, noisy, kind == "bucket" ? bucket_drafts : 0., nullptr, nullptr, {}, {}, {}}; int S = 1 + 1 + (noisy ? fakes : 0) + 1 + 1;
            if (kind == "mimir" || kind == "mimirx") m.pol = m.rec = new Mimir(width, S, lr, vocab, kind == "mimirx");
            else if (kind == "tuned") m.pol = new Fixed(width, TUNED); else if (kind == "bucket") m.pol = new Bucket(width); else m.pol = new Fixed(width);
            members.push_back(m);
        }
    }
    Select(const Select&) = delete;
    ~Select() { for (auto& m : members) delete m.pol; }
    void add(const Seq& doc) { narrow.bank.append(doc); wide.bank.append(doc); }
    void add_noise(const Seq& doc) {
        for (size_t k = 0; k < rng.size(); k++) { Seq next(doc.size()); for (int& x : next) x = doc[rng[k]() % doc.size()]; narrow.fake[k].append(doc, 0, &next); wide.fake[k].append(doc, 0, &next); }
    }
    void start(const Seq& prompt) { full = prompt; narrow.start(prompt); wide.start(prompt); link(); }
    static void weighted(vector<Source>& to, Memory& m, bool noisy, double store, double noise, double old, double x) {
        to.clear(); to.push_back({&m.hist, 1., 1}); to.push_back({&m.bank, store, 2});
        if (noisy) for (auto& f : m.fake) to.push_back({&f, noise, 2});
        if (old > 0) to.push_back({&m.all_drafts, old, 8});
        for (int k = (int)m.tails.size() - 1; k >= 0; k--, x *= .75) to.push_back({&m.tails[k], x, 4});
    }
    void link() {
        for (auto& m : members) {
            if (m.rec) {
                m.src.clear(); m.src.push_back({&wide.hist, 0, 1}); m.src.push_back({&wide.bank, 0, 2});
                if (m.noisy) for (auto& f : wide.fake) m.src.push_back({&f, 0, 2});
                m.src.push_back({&wide.rejected, 0, 4}); m.src.push_back({&wide.all_drafts, 0, 8});
                if (m.rec->extra) weighted(m.rec->tuned, wide, m.noisy, TUNED_STORE, TUNED_STORE, TUNED_DRAFTS, TUNED_REJECTED);
            } else if (m.kind == "tuned") weighted(m.src, wide, m.noisy, TUNED_STORE, TUNED_STORE, TUNED_DRAFTS, TUNED_REJECTED);
            else weighted(m.src, narrow, m.noisy, store, noise_prior, m.old, 1.5);
        }
    }
    const Result& build(int k, const Seq& context, int depth) { auto& m = members[k]; m.ctx = context; m.pol->build(context, m.src, min(depth, MAXD), m.last); return m.last; }
    int learn(int k, const int* g, int n) { auto& m = members[k]; losses.clear(); int missed = 0; m.pol->learn(m.ctx, m.src, g, n, eos, losses, missed); return missed; }
    Seq context(const Seq& d, int i) const {
        Seq c(full.end() - min<size_t>(8, full.size()), full.end()); c.insert(c.end(), d.begin(), d.begin() + i);
        if (c.size() > 8) c.erase(c.begin(), c.end() - 8);
        return c;
    }
    // drafter calls that policy k needs for this draft; the policy learns as if it had written the draft
    int replay(int k, const Seq& d, int horizon) {
        int calls = 0, D = d.size();
        for (int i = 0; i < D; calls++) {
            int deep = 0; for (auto& p : build(k, context(d, i), horizon - i - 1).nodes) if (p.len > deep && p.len <= D - i && equal(p.tok, p.tok + p.len, d.begin() + i)) deep = p.len;
            int n = min(1 + deep, D - i); learn(k, d.data() + i, n); i += n;
        }
        return calls;
    }
    // ---- the guide while a draft is being written by policy `who`
    void begin(int who, int horizon) { active = who; room = horizon; draft.clear(); begun = -1; }
    // the next token of the draft; returns the number of tokens of the guide's call when that call ends here, else 0
    int follow(int token) {
        int i = draft.size(); draft.push_back(token);
        if (begun < 0) {        // when the guide itself drafts, its tree for this call is the one the drafter has just run
            begun = i; if (active != guide) build(guide, context(draft, i), room - i - 1);
            alive.clear(); const auto& nodes = members[guide].last.nodes; for (size_t a = 0; a < nodes.size(); a++) alive.push_back(a);
        }
        int at = i - begun; bool in = false; vector<int> keep; const auto& nodes = members[guide].last.nodes;
        for (int a : alive) if (nodes[a].len > at && nodes[a].tok[at] == token) { keep.push_back(a); in |= nodes[a].len == at + 1; }
        alive.swap(keep);
        if (in && !eos[token] && i + 1 < room) return 0;
        int n = at + 1; if (active != guide) learn(guide, draft.data() + begun, n);
        begun = -1; return n;
    }
    void observe(const Seq& d, int accepted, const Seq& emitted) {
        narrow.observe(full, d, accepted, emitted, eos); wide.observe(full, d, accepted, emitted, eos);
        full.insert(full.end(), emitted.begin(), emitted.end()); link();
    }
};
