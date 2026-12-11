"""Re-run every language-model experiment that reads the admission record, with sex removed.

Why: in the public COVID-19-NY-SBU release, sex is blank for every patient aged 18-59 who died
(21 of 21), so "Sex not recorded" in the record leaked the outcome. data/records.csv no longer
mentions sex. X-ray-only runs never saw the record and are not re-run.

Run on Kaggle (GPU T4 x2, Internet on, the sbu-covid PNG dataset attached) with two notebook lines:
    !wget -q -O rerun.py https://raw.githubusercontent.com/hamid-shams/covid-cxr-llm-vlm/main/kaggle/rerun_nosex.py
    !python rerun.py
Job A (GPU 0): zero-shot runs that read the record, LLM fine-tuning, VLM fine-tuning on the record.
Job B (GPU 1): VLM fine-tuning on record + X-ray.
Outputs: /kaggle/working/pred/*.csv (same names and format as before).
"""
import os, sys, subprocess, time, glob

OUT = "/kaggle/working"
RAW = "https://raw.githubusercontent.com/hamid-shams/covid-cxr-llm-vlm/main/data/records.csv"

if len(sys.argv) == 1:                                   # launcher: install, then run both jobs side by side
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "transformers>=4.57", "accelerate", "peft", "bitsandbytes"], check=True)
    os.makedirs(f"{OUT}/pred", exist_ok=True)
    procs = {}
    for job, gpu in (("A", "0"), ("B", "1")):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        procs[job] = subprocess.Popen([sys.executable, __file__, job], env=env, stdout=open(f"{OUT}/log_{job}.txt", "w"), stderr=subprocess.STDOUT)
    while any(p.poll() is None for p in procs.values()):
        time.sleep(600)
        print(time.strftime("%H:%M"), "| files:", sorted(os.path.basename(f) for f in glob.glob(f"{OUT}/pred/*.csv")), flush=True)
    for job, p in procs.items():
        print(f"===== job {job} exit code {p.returncode}; last lines of its log:")
        print("".join(open(f"{OUT}/log_{job}.txt").readlines()[-25:]))
    sys.exit(0)

JOB = sys.argv[1]
import gc, random, numpy as np, pandas as pd, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from tqdm.auto import tqdm
from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer,
                          BitsAndBytesConfig, get_linear_schedule_with_warmup)
from peft import LoraConfig, get_peft_model
assert torch.cuda.is_available(), "No GPU"
df = pd.read_csv(RAW, index_col="PatientID")
assert len(df) == 925 and not df.record.str.contains("Sex|Male|Female").any(), "records.csv is not the sex-free version"
print(JOB, len(df), "patients,", df.died.sum(), "deaths |", df.record.iloc[0][:60], flush=True)
PNG = {os.path.basename(f)[:-4]: f for f in glob.glob("/kaggle/input/**/*.png", recursive=True) if "/png_chest" in f}
EPOCHS, LR, ACC = 3, 1e-4, 8
LLM, VLM = "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct"


def prompt(p, record, rag, image):
    t = "You are helping estimate risk for a patient hospitalized with COVID-19.\n\n"
    if rag:
        t += "Similar past patients and what happened to them:\n"
        for i, q in enumerate(df.similar[p].split(), 1):
            t += f"{i}. {df.record[q]} Outcome: {'died' if df.died[q] else 'survived'} in hospital.\n"
        t += "\n"
    if image: t += "The image is this patient's chest X-ray from admission.\n"
    if record: t += f"Current patient at admission: {df.record[p]}\n"
    return t + "\nWill the current patient die in the hospital? Answer with one word, Yes or No."


def images():
    assert len(PNG) >= 900, "X-rays not found: attach the sbu-covid dataset"
    get = lambda p: Image.open(PNG[p]).convert("RGB").resize((448, 448))
    with ThreadPoolExecutor(8) as ex: return dict(zip(df.index, ex.map(get, df.index)))


def save(name, ids, s):
    pd.DataFrame({"PatientID": ids, "score": s}).to_csv(f"{OUT}/pred/{name}.csv", index=False)


def q4(dt):
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt)


# ---------------- zero-shot (job A) ----------------
@torch.inference_mode()
def zero_shot(IMG):
    runs = [("LLM_record", LLM, True, False, False), ("LLM_record_RAG", LLM, True, True, False),
            ("VLM_record", VLM, True, False, False), ("VLM_record_X-ray", VLM, True, False, True),
            ("VLM_record_X-ray_RAG", VLM, True, True, True)]
    for mid in (LLM, VLM):
        todo = [r for r in runs if r[1] == mid and not os.path.exists(f"{OUT}/pred/zeroshot_{r[0]}.csv")]
        if not todo: continue
        vis = mid == VLM
        for dt in (torch.float16, torch.bfloat16):
            proc = (AutoProcessor if vis else AutoTokenizer).from_pretrained(mid)
            net = (AutoModelForImageTextToText if vis else AutoModelForCausalLM).from_pretrained(mid, dtype=dt, device_map={"": 0}).eval()
            tok = getattr(proc, "tokenizer", proc); Y, N = tok.encode("Yes")[0], tok.encode("No")[0]
            def one(p, record, rag, image):
                text = prompt(p, record, rag, image)
                content = text if not vis else ([{"type": "image"}] if image else []) + [{"type": "text", "text": text}]
                s = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
                x = proc(text=[s], return_tensors="pt", **({"images": [IMG[p]]} if image else {})).to(net.device)
                z = net(**x, logits_to_keep=1).logits[0, -1].float(); return (z[Y] - z[N]).item()
            if all(np.isfinite(one(df.index[0], *r[2:])) for r in todo): break
            print("switching to bfloat16", flush=True); del net; gc.collect(); torch.cuda.empty_cache()
        for name, _, *opt in todo:
            save(f"zeroshot_{name}", df.index, [one(p, *opt) for p in tqdm(df.index, desc=name, mininterval=60)])
            print("saved zeroshot", name, flush=True)
        del net, proc; gc.collect(); torch.cuda.empty_cache()


# ---------------- fine-tuning (same settings as the paper) ----------------
def finetune(kind, rec, img, IMG=None):
    vis = kind != "LLM"
    proc = AutoProcessor.from_pretrained(VLM) if vis else AutoTokenizer.from_pretrained(LLM)
    tok = getattr(proc, "tokenizer", proc); Y, N = tok.encode("Yes")[0], tok.encode("No")[0]
    name = f"LLM_record" if not vis else f"VLM_{kind}"

    def diff(net, p, dt):
        if not vis:
            s = tok.apply_chat_template([{"role": "user", "content": prompt(p, True, False, False)}], tokenize=False, add_generation_prompt=True)
            x = tok(text=[s], return_tensors="pt").to("cuda")
        else:
            c = ([{"type": "image"}] if img else []) + [{"type": "text", "text": prompt(p, rec, False, img)}]
            s = proc.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True)
            x = proc(text=[s], return_tensors="pt", **({"images": [IMG[p]]} if img else {})).to("cuda")
        for d in dict.fromkeys((dt, torch.bfloat16)):
            for m in net.modules():
                if hasattr(m, "compute_dtype"): m.compute_dtype = d
            with torch.autocast("cuda", dtype=d): o = net(**x, logits_to_keep=1).logits[0, -1].float()
            z = o[Y] - o[N]
            if torch.isfinite(z): return z
        raise RuntimeError(f"non-finite score for {p}")

    for f in range(5):
        fn = f"{OUT}/pred/ft_{name}_fold{f}.csv"
        if os.path.exists(fn): continue
        random.seed(f); torch.manual_seed(f); t0 = time.time()
        if not vis:
            b = AutoModelForCausalLM.from_pretrained(LLM, quantization_config=q4(torch.float16), dtype=torch.float16, device_map={"": 0})
            net = get_peft_model(b, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        else:
            b = AutoModelForImageTextToText.from_pretrained(VLM, quantization_config=q4(torch.float16), dtype=torch.float16, device_map={"": 0})
            for q in b.parameters():
                q.requires_grad = False
                if q.dtype in (torch.float16, torch.bfloat16): q.data = q.data.float()
            net = get_peft_model(b, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=r".*(q_proj|k_proj|v_proj|o_proj|attn\.qkv)$"))
            if img: net.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        ps = [q for q in net.parameters() if q.requires_grad]
        for q in ps: q.data = q.data.float()
        ids = df.index[df.fold != f].tolist(); per = -(-len(ids) // ACC)
        opt = torch.optim.AdamW(ps, LR, weight_decay=0.01); sch = get_linear_schedule_with_warmup(opt, EPOCHS * per // 10, EPOCHS * per)
        sc = torch.amp.GradScaler("cuda")
        for ep in range(EPOCHS):
            net.train(); order = ids[:]; (random.shuffle(order) if not vis else random.Random(100 * f + ep).shuffle(order)); tot = 0
            for i, p in enumerate(order):
                loss = F.binary_cross_entropy_with_logits(diff(net, p, torch.float16), torch.tensor(float(df.died[p]), device="cuda"))
                sc.scale(loss / ACC).backward(); tot += loss.item()
                if i % ACC == ACC - 1 or i == len(order) - 1:
                    sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.0); sc.step(opt); sc.update(); sch.step(); opt.zero_grad()
            assert np.isfinite(tot), "training loss is not finite"
            print(f"{name} fold {f} epoch {ep+1}: loss {tot/len(order):.3f} ({(time.time()-t0)/60:.0f} min)", flush=True)
        net.eval(); test = df.index[df.fold == f]
        with torch.inference_mode(): s = [diff(net, p, torch.float16).item() for p in test]
        save(f"ft_{name}_fold{f}", test, s)
        print(f"saved {name} fold {f}: {(time.time()-t0)/60:.0f} min, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
        del net, b, opt, ps; gc.collect(); torch.cuda.empty_cache()


if JOB == "A":
    IMG = images()
    zero_shot(IMG)
    finetune("LLM", True, False)
    finetune("record", True, False)
else:
    IMG = images()
    finetune("record_xray", True, True, IMG)
print("JOB", JOB, "DONE", flush=True)
