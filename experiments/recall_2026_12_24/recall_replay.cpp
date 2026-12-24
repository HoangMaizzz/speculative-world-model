// CPU replay of drafter calls on logged drafts, with the retrieval trees of scripts/mimir_tree.hpp (the code the GPU runs use).
// The tree never changes the drafter's greedy tokens, so on fixed-horizon logs the call count is exact.
//
// usage: recall_replay INPUT.txt OUT_PREFIX key=value ...
//   policy=fixed|bucket|recall width=32 order=FILE(prompt ids) prior=0.75[,0.75...](one per store) noise=K noise_prior=x
//   seed=1 lr=0.2 freeze=N(learn on the first N prompts only) drafts=1|0 (source of all old drafts) outto=all|first|none
//   vocab=151936 calls=1|0 weights=1|0 init=WEIGHTS.csv draft_prior=x
#include "../../scripts/mimir_tree.hpp"

// ------------------------------------------------------------------ data
struct Round { int offset, accepted, logged; Seq draft, emitted; };
struct Prompt { Seq pre, y; vector<Round> rounds; };
static Seq read_seq(istream& in) { int n; in >> n; Seq s(n); for (int& x : s) in >> x; return s; }

int main(int argc, char** argv) {
    map<string, string> o = {{"policy", "fixed"}, {"width", "32"}, {"order", ""}, {"prior", "0.75"}, {"noise", "0"}, {"noise_prior", "0.75"}, {"seed", "1"},
        {"lr", "0.2"}, {"freeze", "-1"}, {"drafts", "1"}, {"outto", "all"}, {"vocab", "151936"}, {"calls", "0"}, {"weights", "0"}, {"store", "1"}, {"init", ""}, {"draft_prior", "0"}};
    for (int i = 3; i < argc; i++) { string a = argv[i]; size_t e = a.find('='); if (e == string::npos || !o.count(a.substr(0, e))) { fprintf(stderr, "bad option %s\n", argv[i]); return 1; } o[a.substr(0, e)] = a.substr(e + 1); }
    ifstream in(argv[1]); string prefix = argv[2]; int horizon, max_new, stores, np; in >> horizon >> max_new; Seq eos_ids = read_seq(in);
    vector<char> eos(1 << 18, 0); for (int e : eos_ids) eos[e] = 1;
    in >> stores; vector<vector<Seq>> seeds(stores), docs(stores);
    for (int s = 0; s < stores; s++) for (auto* v : {&seeds[s], &docs[s]}) { int n; in >> n; v->resize(n); for (auto& d : *v) d = read_seq(in); }
    in >> np; vector<Prompt> P(np);
    for (auto& p : P) { p.pre = read_seq(in); p.y = read_seq(in); int r; in >> r; p.rounds.resize(r);
        for (auto& x : p.rounds) { in >> x.offset >> x.accepted >> x.logged; x.draft = read_seq(in); x.emitted = read_seq(in); } }
    if (!in) { fprintf(stderr, "truncated input\n"); return 1; }
    Seq order; if (o["order"].empty()) { order.resize(np); iota(order.begin(), order.end(), 0); } else { ifstream f(o["order"]); int x; while (f >> x) order.push_back(x); }

    const string kind = o["policy"] == "recall" ? "mimir" : o["policy"]; const int freeze = stoi(o["freeze"]), width = stoi(o["width"]);
    vector<double> prior; { stringstream s(o["prior"]); string x; while (getline(s, x, ',')) prior.push_back(stod(x)); while ((int)prior.size() < stores) prior.push_back(prior.back()); }
    prior.resize(stores);
    Engine en(kind, width, prior, stoi(o["noise"]), stod(o["noise_prior"]), stod(o["draft_prior"]), o["drafts"] == "1", stod(o["lr"]), stoi(o["vocab"]), eos_ids);
    for (int s = 0; s < stores; s++) { for (auto& d : seeds[s]) en.add(s, d); if (o["store"] == "1") for (auto& d : docs[s]) en.add(s, d); }
    for (int k = 0; k < en.noise; k++) { mt19937_64 g(stoull(o["seed"]) * 1000 + k); for (auto* v : {&seeds[0], &docs[0]}) for (auto& d : *v) en.add_noise(k, d, g); }
    Mimir* rec = en.rec;
    if (rec && !o["init"].empty()) {        // start from the last weights of another run (its .weights.csv)
        ifstream f(o["init"]); string line, last, x; while (getline(f, line)) if (!line.empty()) last = line;
        stringstream q(last); getline(q, x, ','); for (double& v : rec->w) { if (!getline(q, x, ',')) { fprintf(stderr, "bad init\n"); return 1; } v = stod(x); }
    }
    FILE* out = fopen((prefix + ".csv").c_str(), "w"); fprintf(out, "prompt,position,tokens,rounds,draft_tokens,calls,logged,rounds_same,nodes,mass,missed,loss,build_ms,learn_ms,update_ms\n");
    FILE* calls = o["calls"] == "1" ? fopen((prefix + ".calls.jsonl").c_str(), "w") : nullptr;
    FILE* wf = rec && o["weights"] == "1" ? fopen((prefix + ".weights.csv").c_str(), "w") : nullptr;
    for (size_t at = 0; at < order.size(); at++) {
        const Prompt& p = P[order[at]]; if (rec && freeze >= 0 && (int)at >= freeze) rec->lr = 0;
        double update = 0, build_ms = 0, learn_ms = 0; auto t = Clock::now(); en.start(p.pre); update += ms_since(t);
        long n = 0, logged = 0, same = 0, nodes = 0, miss = 0, dtok = 0; double mass = 0, loss = 0;
        for (size_t ri = 0; ri < p.rounds.size(); ri++) {
            const Round& rd = p.rounds[ri]; const Seq& d = rd.draft; int H = min(horizon, max_new - rd.offset), ci = 0; long before = n;
            Seq ctx(en.full.end() - min<size_t>(8, en.full.size()), en.full.end());
            for (size_t i = 0; i < d.size(); ci++) {
                t = Clock::now(); const auto& nd = en.build(ctx, H - (int)i - 1).nodes; build_ms += ms_since(t);
                size_t j = i;
                while (j + 1 < d.size() && !eos[d[j]]) {
                    int len = j - i + 1; bool in = false;
                    for (auto& q : nd) if (q.len == len && !memcmp(q.tok, d.data() + i, len * sizeof(int))) { in = true; break; }
                    if (!in) break;
                    j++;
                }
                t = Clock::now(); en.learn(d.data() + i, j - i + 1); learn_ms += ms_since(t);
                const Call& c = en.calls.back(); n++; nodes += c.nodes; mass += c.mass; miss += c.missed; for (double x : c.losses) loss += x;
                if (calls) {
                    fprintf(calls, "{\"prompt\":%d,\"round\":%zu,\"call\":%d,\"nodes\":%d,\"width\":%d,\"mass\":%.6f,\"losses\":[", order[at], ri, ci, c.nodes, width, c.mass);
                    for (size_t k = 0; k < c.losses.size(); k++) fprintf(calls, "%s%.5f", k ? "," : "", c.losses[k]);
                    fprintf(calls, "],\"missed\":%d,\"ends_draft\":%s}\n", c.missed, j + 1 >= d.size() ? "true" : "false");
                }
                ctx.insert(ctx.end(), d.begin() + i, d.begin() + j + 1); i = j + 1;
            }
            logged += rd.logged; same += n - before == rd.logged; dtok += d.size();
            t = Clock::now(); en.observe(d, rd.accepted, rd.emitted); update += ms_since(t);
        }
        t = Clock::now(); if (o["outto"] != "none") for (int s = 0; s < (o["outto"] == "first" ? 1 : stores); s++) en.add(s, p.y); update += ms_since(t);
        fprintf(out, "%d,%zu,%zu,%zu,%ld,%ld,%ld,%ld,%ld,%.4f,%ld,%.4f,%.4f,%.4f,%.4f\n", order[at], at, p.y.size(), p.rounds.size(), dtok, n, logged, same, nodes, mass, miss, loss, build_ms, learn_ms, update);
        if (wf) { fprintf(wf, "%zu", at); for (double x : rec->w) fprintf(wf, ",%.5f", x); fputc('\n', wf); }
    }
    fclose(out); if (calls) fclose(calls); if (wf) fclose(wf);
}
