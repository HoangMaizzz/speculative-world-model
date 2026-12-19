"""Run the paired Spec-Bench evaluation on two Tesla T4 GPUs.

Copied from review_2026-12-17/SpecBench_2_nhom (run of 19/12) and extended for the cap-512 rerun (P82-P86):
--limit, --arms, --schedule, --skip-pilot, --protocol-suffix and --checkpoint-name. With no new flags it behaves as the
original runner."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

from specbench_common import (ARMS, CHECKPOINT, EOS, HERE, LIMIT, MODELS, REVISION,
                              atomic_json, checkpoint, digest, key, question_rows, restore, stable_json)
from analyze import schedule

REPO = HERE/"repo"
sys.path[:0] = [str(REPO/"scripts"), str(REPO/"src")]


def render(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_request(tok, user, assistant=None, next_user=None):
    messages = [{"role":"user", "content":user}]
    if assistant is not None:
        messages += [{"role":"assistant", "content":assistant}, {"role":"user", "content":next_user}]
        marker = ["QzxPlaceholderUserOne71", "QzxPlaceholderAssistantOne92"]
        if any(m in user+assistant+next_user for m in marker):
            raise ValueError("Unexpected marker collision")
        stub = render(tok, [{"role":r["role"], "content":marker[i] if i<2 else r["content"]}
                            for i,r in enumerate(messages)])
        actual = render(tok, messages)
        template_with_markers = stub
        left = 0
        regions = []
        for i,m in enumerate(marker):
            a, sep, stub = stub.partition(m)
            if not sep:
                raise ValueError("Template did not preserve marker")
            left += len(a)
            body = messages[i]["content"]
            regions.append((left, left+len(body)))
            left += len(body)
        if template_with_markers.replace(marker[0], user).replace(marker[1], assistant) != actual:
            raise ValueError("Template transformed message text; review segment offsets")
        enc = tok(actual, add_special_tokens=False, return_offsets_mapping=True)
        omit = [i for i,(a,b) in enumerate(enc.offset_mapping) if b>a and
                any(a<end and b>start for start,end in regions)]
        content = set(tok(user+ "\n"+assistant+"\n"+next_user,add_special_tokens=False).input_ids)
        return list(enc.input_ids), omit, sorted(content.difference(tok.all_special_ids))
    ids = list(tok(render(tok, messages), add_special_tokens=False).input_ids)
    content = set(tok(user,add_special_tokens=False).input_ids)
    return ids, [], sorted(content.difference(tok.all_special_ids))


def checked_input(tok, p, messages, limit):
    tokens, omit, content = encode_request(tok, *messages)
    if len(tokens)<2 or tokens[-1] in EOS or len(tokens)+limit > p.config.max_position_embeddings:
        raise ValueError("Unsupported length or EOS at the end of the input")
    return tokens, omit, content


def corpus_audit(tok, questions, seed_docs, docs, out):
    """Check exact normalized input/output text and near-duplicate token 5-grams."""
    from collections import Counter

    def grams(x):
        return set(zip(x,x[1:],x[2:],x[3:],x[4:]))

    def norm(s):
        return " ".join(s.casefold().split())

    texts = [s for q in questions.values() for s in q["turns"]]
    exact = {norm(t) for t in texts}
    tests = [grams(x) for x in tok(texts, add_special_tokens=False).input_ids]
    refs = defaultdict(list)
    for i,g in enumerate(tests):
        for n in g:
            refs[n].append(i)

    def duplicate(text, tokens):
        if norm(text) in exact:
            return True
        gram = grams(tokens)
        overlap = Counter(i for n in gram for i in refs.get(n, ()))
        return any(matches/(len(gram)+len(tests[i])-matches) >= .8 for i,matches in overlap.items())

    skipped = []
    kept = []
    for d in docs:
        items = [d[k] for k in ("prompt_tokens","output_tokens")]
        if any(duplicate(tok.decode(item, skip_special_tokens=True), item) for item in items):
            skipped.append(d["id"])
        else:
            kept.append(d["output_tokens"])
    if any(duplicate(tok.decode(s, skip_special_tokens=True), s) for s in seed_docs):
        raise ValueError("A seed overlaps the test. Revise the frozen seed manifest before running.")
    atomic_json(out/"corpus_audit.json", dict(input_count=len(docs), dropped=skipped, remaining=len(kept)))
    return kept


def pilot_items():
    tasks = [
        ("a neighborhood library expansion", "rewrite for a resident who has only one minute"),
        ("why wax repels water", "revise your explanation using a kitchen example"),
        ("a disappointing weekend trip", "rewrite the description in a friendly first-person tone"),
        ("a park bench repair schedule", "extract the decisions into a short table"),
        ("a plan to reduce cafeteria waste", "give a short message to send to volunteers"),
        ("how ships navigate with landmarks", "simplify your previous explanation for a child"),
        ("costs of a local bus service", "address a counterargument about frequency"),
        ("a festival with unexpected rain", "outline how organizers could improve next year"),
    ]
    blocks = [
        "Work crews surveyed the eastern viaduct after residents reported cracks below the footpath. "
        "The engineering team recommended localized repairs instead of replacing the entire span.",
        "The finance board considered a reserve fund on Tuesday evening. Its agenda included staffing, "
        "insurance, and maintenance for two small municipal buildings.",
        "Researchers tagged juvenile fish in three tributaries. A seasonal change in water temperature "
        "complicated comparisons with earlier counts, and the team requested another year of observations.",
        "A museum opened its collection storage for a community tour Saturday. The hosts showed how "
        "humidity control protects painted wood and why some objects are rotated off display.",
        "Several neighborhood grocers agreed to donate unsold produce after a trial at the central market. "
        "Refrigerated pickup will start in June and cover four streets on the west side.",
        "Volunteers counted bikes at a downtown crossing before the new signal was installed. On a dry "
        "weekday about one rider in seven continued along the river rather than turning north.",
        "The school orchestra moved its rehearsal from the auditorium to a church hall. Students carried "
        "their stands on the bus, and a local shop supplied batteries for the recording equipment.",
        "A regional train was delayed when a tree fell across a siding. Staff diverted outbound travelers "
        "onto buses and reopened the tracks after removing damaged fencing.",
    ]
    return ([{"question_id": -i, "turns":[f"Describe {a} in detail.", f"Please {b}."]}
             for i,(a,b) in enumerate(tasks,1)] +
            [{"question_id": -100-i, "turns":["Summarize: "+ " ".join(
                f"Field dispatch {j+1}. {blocks[(j+i)%len(blocks)]} "
                f"The report recorded {11+j*7+i} observations at location {1+(3*j+i)%19}."
                for j in range(4+3*i))]} for i in range(1,9)])




def load_schedule(path, arms):
    """A custom schedule (e.g. the cap-512 MT-Bench rerun): columns run, group, question_id, turn, arm1..armN."""
    import csv
    with Path(path).open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    for r in rows:
        order = [r[f"arm{i}"] for i in range(1, len(arms)+1)]
        if sorted(order) != sorted(arms):
            raise ValueError(f"Schedule row {r['run']} is not a permutation of {arms}")
    if len({(int(r["question_id"]), int(r["turn"])) for r in rows}) != len(rows):
        raise ValueError("Duplicate (question_id, turn) in the schedule")
    return rows

def main(args):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from benchmark_full_eval import RunState, make_infer, p_choice, seed_documents
    from benchmark_online_corpus import load_data
    from build_suffix_decoding import load as load_suffix
    import frontier_e2e_core as core
    from memory_bank import load_corpus
    from related_baselines import SuffixProposer, TokenRecyclingProposer, hf_generate
    from suffix_lab.runtime import load_model, load_target, tokenizers

    out = args.output
    limit = args.limit
    arms = tuple(args.arms.split(",")) if args.arms else ARMS
    if "AR" not in arms or not set(arms) <= set(ARMS):
        raise ValueError(f"Bad arm list {arms}")
    schedule_path = args.schedule or HERE/"schedule.csv"
    plan = (lambda: load_schedule(schedule_path, arms)) if args.schedule else schedule
    for d in ("history","rows","checks"):
        (out/d).mkdir(parents=True,exist_ok=True)
    if not args.pilot_only:
        restore(args.resume,out)
    tr = ("Tesla T4", "Tesla T4")
    if torch.cuda.device_count()!=2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError(f"Select {tr} in Kaggle.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    names = list(MODELS)
    paths = {n:snapshot_download(n,revision=MODELS[n],
             allow_patterns=["*.json","*.safetensors","*.txt","*.model"]) for n in names}
    tok, identity = tokenizers(paths,names[1])
    seed_docs = seed_documents(load_data(HERE/"retrieval_alignment_data.json"))
    docs = load_corpus()
    if len(seed_docs)!=16 or len(docs)!=3000:
        raise ValueError(f"Unexpected corpus sizes {len(seed_docs)}, {len(docs)}")
    data = question_rows(HERE/"question.jsonl")
    kept = corpus_audit(tok, data, seed_docs, docs, out)
    atomic_json(out/"corpus_tokens.json", dict(seeds=seed_docs, corpus=kept))
    start_index = time.perf_counter()
    banks = {0:core.Index(), 1:core.Index()}
    for level,bank in banks.items():
        for doc in list(seed_docs)+(kept if level else []):
            bank.append((),doc)
    print(f"Built frozen stores in {time.perf_counter()-start_index:.1f}s",flush=True)
    q = load_model(paths[names[0]],"cuda:1")
    p,_,_ = load_target(paths[names[1]],dict(target_precision="fp16",target_gpu0_layers=18,
                                           exclude_inter_gpu_transfer_time=False))
    if not tok.is_fast or q.config.max_position_embeddings < max(
            len(checked_input(tok,p,(d["turns"][0],),limit)[0])+2*limit+128 for d in data.values()):
        raise ValueError("Expected fast tokenizer and enough Q context for the selected samples")
    suffix = load_suffix(Path("/kaggle/temp/specbench_suffix"))
    state = RunState()
    infer = make_infer(q,p,EOS,limit,state)
    spec = {"F11":("fuse_only",1,True), "F01":("fuse_only",1,False),
            "A11":("fixed2_stop",1,True),"A01":("fixed2_stop",1,False),
            "A10":("fixed2_stop",0,True)}
    manifest = dict(protocol="specbench-two-v1"+args.protocol_suffix, upstream=REVISION, models=MODELS, eos=sorted(EOS),
        limit=limit, arms=list(arms), torch=str(torch.__version__), transformers=transformers.__version__,
        cuda=torch.version.cuda, devices=[torch.cuda.get_device_name(i) for i in range(2)],
        special_ids=sorted(set(tok.all_special_ids)),
        p_attention=p.config._attn_implementation, q_attention=q.config._attn_implementation,
        placement=p.hf_device_map, tokenizer_sha256=identity["shared_vocab_sha256"],
        template_sha256=digest(tok.chat_template.encode()), schedule_sha256=digest(Path(schedule_path).read_bytes()),
        bundle_sha256=digest((HERE/"bundle_manifest.json").read_bytes()),
        corpus_sha256=digest((out/"corpus_tokens.json").read_bytes()), gaps=args.gaps)
    manifest = json.loads(stable_json(manifest))
    mp = out/"manifest.json"
    if mp.is_file() and json.loads(mp.read_bytes())!=manifest:
        raise ValueError("Resume manifest differs from the current code, data or environment")
    atomic_json(mp,manifest)

    @torch.inference_mode()
    def run(ids, arm):
        if arm=="TR":
            state.recycling = TokenRecyclingProposer(p.config.vocab_size)
        if arm=="SD":
            state.suffix = SuffixProposer(suffix, seed_documents=seed_docs)
        if arm in spec:
            name,c,include = spec[arm]
            core.HANDOFF.pop(name,None)
            # Fresh LRU cache for document lookups at each request.
            banks[c].cache.clear()
            omit = () if include else range(len(ids))
            before = [torch.cuda.memory_allocated(i) for i in range(2)]
            for i in range(2):
                torch.cuda.reset_peak_memory_stats(i)
            result = core.run(q,p,ids,banks[c],EOS,limit,name,prompt_omit=omit)
            for i in range(2):
                result["counts"][f"peak_extra_gpu{i}_bytes"] = torch.cuda.max_memory_allocated(i)-before[i]
        elif arm=="PLD":
            before = [torch.cuda.memory_allocated(i) for i in range(2)]
            for i in range(2):
                torch.cuda.reset_peak_memory_stats(i)
            result = hf_generate(p,ids,EOS,limit,lookup=10,profile_prefill=True)
            for i in range(2):
                result["counts"][f"peak_extra_gpu{i}_bytes"] = torch.cuda.max_memory_allocated(i)-before[i]
        else:
            result = infer(ids,None,dict(AR="target_ar",TR="token_recycling",SD="suffix_decoding")[arm])
        counts = result["counts"]
        tokens = result["tokens"]
        if not tokens or len(tokens)>limit or EOS.intersection(tokens[:-1]):
            raise ValueError(f"Output violates cap or EOS in {arm}")
        if not 0 < counts["prefill_ms"] < counts["wall_ms"]:
            raise ValueError(f"Invalid timing in {arm}")
        if arm not in ("F11","F01"):
            result["rounds"] = []
        return result

    def prepare(item, turn, history_path):
        first = item["turns"][0]
        if turn==1:
            return checked_input(tok,p,(first,),limit)
        if history_path.is_file():
            history = json.loads(history_path.read_bytes())
        else:
            ids1,_,_ = checked_input(tok,p,(first,),limit)
            result = run(ids1,"AR")
            ids_out = result["tokens"]
            final = ids_out[:-1] if ids_out[-1] in EOS else ids_out
            history = dict(tokens=ids_out, text=tok.decode(final,skip_special_tokens=False,
                clean_up_tokenization_spaces=False), input_sha256=digest(stable_json(ids1).encode()))
            atomic_json(history_path,history)
        return checked_input(tok,p,(first,history["text"],item["turns"][1]),limit)

    def measure(item, turn, order, history_path, expected_group):
        begin = time.perf_counter()
        ids,omit,content = prepare(item,turn,history_path)
        runs = {arm:run(ids,arm) for arm in order}
        baseline = runs["AR"]["tokens"]
        match = {}
        gap_cache = {}
        for arm,r in runs.items():
            y = r["tokens"]
            if y==baseline:
                match[arm] = dict(exact=True)
            else:
                k = next((i for i,(a,b) in enumerate(zip(baseline,y)) if a!=b),min(len(baseline),len(y)))
                entry = dict(exact=False,first_difference=k)
                if args.gaps and k<min(len(baseline),len(y)) and expected_group!="warmup":
                    signature = (k,y[k])
                    if signature not in gap_cache:
                        with torch.inference_mode():
                            gap_cache[signature] = p_choice(p,ids,baseline,y,k)
                    entry["target_check"] = gap_cache[signature]
                match[arm] = entry
        return dict(question_id=item["question_id"],turn=turn,group=expected_group,
            order=list(order),prompt_tokens=ids,input_sha256=digest(stable_json(ids).encode()),
            prev_omit=omit,content_tokens=content,runs=runs, match=match, wall_s=time.perf_counter()-begin)

    # A warmup in all arms is excluded. Each new session uses the same warmup.
    dev = pilot_items()
    path = out/"history"/"90001.json"
    warm = dict(dev[0],question_id=90001)
    measure(warm,1,arms,path,"warmup")
    stage_start = time.monotonic()
    pilot_file = out/"pilot.json"
    if pilot_file.is_file() and not args.pilot_only:
        pilot = json.loads(pilot_file.read_bytes())
    elif args.skip_pilot:
        pilot = dict(seconds_by_group={"assumed": [args.assumed_row_s]}, mean_seconds={}, main_machine_hours=None,
                     pilot_wall_s=0.0, local_phase_wall_s=time.monotonic()-stage_start, skipped=True)
        atomic_json(pilot_file,pilot)
    else:
        times = defaultdict(list)
        t = time.monotonic()
        for i,item in enumerate(dev):
            if i%8>=args.pilot_n:
                continue
            turns = (1,2) if len(item["turns"])==2 else (1,)
            for turn in turns:
                group = f"mt{turn}" if len(turns)==2 else "sum"
                hist = out/"history"/f"{91000+abs(item['question_id'])}.json"
                r = measure(item,turn,arms,hist,group)
                times[group].append(r["wall_s"])
                print(f"pilot {group}: input={len(r['prompt_tokens'])} time={r['wall_s']:.1f}s",flush=True)
        means = {g:statistics.mean(values) for g,values in times.items()}
        pilot = dict(seconds_by_group=times,mean_seconds=means,
                     main_machine_hours=80*sum(means.values())/3600,
                     pilot_wall_s=time.monotonic()-t,
                     local_phase_wall_s=time.monotonic()-stage_start)
        atomic_json(pilot_file,pilot)
    print(json.dumps(pilot,indent=2),flush=True)
    if args.pilot_only:
        return 0

    archive = out.parent/(args.checkpoint_name or CHECKPOINT)
    completed = 0
    worst_row = max(max(v) for v in pilot["seconds_by_group"].values())
    try:
        for planned in plan():
            completed_path = out/"rows"/(key(planned)+".json")
            if completed_path.exists():
                continue
            if time.time()+max(120,2*worst_row) >= args.deadline:
                print("Pausing before the session budget. Save and mount the checkpoint to resume.",flush=True)
                return 3
            question_id, turn = int(planned["question_id"]), int(planned["turn"])
            order = [planned[f"arm{i}"] for i in range(1,len(arms)+1)]
            row = measure(data[question_id],turn,order,out/"history"/f"{question_id}.json",planned["group"])
            atomic_json(completed_path,row)
            worst_row = max(worst_row,row["wall_s"])
            completed += 1
            print(f"row {planned['run']}/{len(plan())} {question_id}:{turn} {row['wall_s']:.1f}s",flush=True)
            if completed % 10 == 0:
                checkpoint(out,archive)
        for planned in plan():
            question_id,turn = int(planned["question_id"]),int(planned["turn"])
            if question_id%4!=1 or args.skip_crosscheck:
                continue
            dest = out/"checks"/(key(planned)+".json")
            if dest.is_file():
                continue
            if time.time()+max(120,2*worst_row) >= args.deadline:
                print("Main measurements complete. Cross-check paused.",flush=True)
                return 3
            row = json.loads((out/"rows"/(key(planned)+".json")).read_bytes())
            r = run(row["prompt_tokens"],"F01")
            atomic_json(dest,dict(question_id=question_id,turn=turn,group=planned["group"],
                                  input_sha256=row["input_sha256"],result=r))
    finally:
        checkpoint(out,archive)
        print(f"Checkpoint: {archive}",flush=True)
    return 0


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--pilot-only",action="store_true")
    parser.add_argument("--pilot-n",type=int,choices=range(1,9),default=8)
    parser.add_argument("--gaps",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--skip-crosscheck",action="store_true")
    parser.add_argument("--deadline",type=float,default=float("inf"))
    parser.add_argument("--limit",type=int,default=LIMIT,help="max new tokens per turn (256 in the main run)")
    parser.add_argument("--arms",default="",help="comma-separated subset of ARMS; must include AR")
    parser.add_argument("--schedule",type=Path,help="custom schedule CSV (see load_schedule)")
    parser.add_argument("--skip-pilot",action="store_true")
    parser.add_argument("--assumed-row-s",type=float,default=150.0,help="row-time guess used for the deadline when the pilot is skipped")
    parser.add_argument("--protocol-suffix",default="")
    parser.add_argument("--checkpoint-name",default="")
    return parser


if __name__=="__main__":
    raise SystemExit(main(build_parser().parse_args()))
