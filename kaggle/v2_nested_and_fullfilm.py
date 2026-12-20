"""Version-2 GPU runs requested in revision (post hoc).

1. Zero-shot VLM on the FULL (uncropped) admission film, image only. The predictions of the original full-film run
   were not kept; this re-creates them so the result has a confidence interval.
   Output: pred/zeroshot_VLM_X-ray_full.csv
2. Fully nested stacking for XGBoost + LLM. For every outer fold f and every other fold g, the LLM is fine-tuned on the
   three folds that are neither f nor g and scores fold g. These inner out-of-fold scores (never touched by fold f)
   are what the combiner for outer fold f is trained on (src/10_nested_stacking.py).
   20 fine-tuning runs, identical settings to the paper; seed = 10*f + g.
   Output: pred/nested/ft_LLM_record_inner_f{f}_g{g}.csv

Run on Kaggle (GPU T4 x2, Internet on, the sbu-covid dataset attached):
    !wget -q -O v2.py https://raw.githubusercontent.com/hamid-shams/covid-cxr-llm-vlm/main/kaggle/v2_nested_and_fullfilm.py
    !python v2.py
Job A (GPU 0): full-film zero-shot, then inner runs 0-9.  Job B (GPU 1): inner runs 10-19.
Finished files are skipped, so a stopped session can be resumed by running it again with the outputs attached.
"""
import os, sys, subprocess, time, glob

OUT = "/kaggle/working"
RAW = "https://raw.githubusercontent.com/hamid-shams/covid-cxr-llm-vlm/main/data/records.csv"
PAIRS = [(f, g) for f in range(5) for g in range(5) if g != f]          # 20 inner runs

if len(sys.argv) == 1:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "transformers>=4.57", "accelerate", "peft", "bitsandbytes"], check=True)
    os.makedirs(f"{OUT}/pred/nested", exist_ok=True)
    procs = {}
    for job, gpu in (("A", "0"), ("B", "1")):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        procs[job] = subprocess.Popen([sys.executable, __file__, job], env=env, stdout=open(f"{OUT}/log_{job}.txt", "w"), stderr=subprocess.STDOUT)
    while any(p.poll() is None for p in procs.values()):
        time.sleep(600)
        print(time.strftime("%H:%M"), "| done:", len(glob.glob(f"{OUT}/pred/nested/*.csv")), "inner runs;",
              "full film", os.path.exists(f"{OUT}/pred/zeroshot_VLM_X-ray_full.csv"), flush=True)
    for job, p in procs.items():
        print(f"===== job {job} exit code {p.returncode}; last lines of its log:")
        print("".join(open(f"{OUT}/log_{job}.txt").readlines()[-25:]))
    sys.exit(0)

JOB = sys.argv[1]
import gc, random, numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm
from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer,
                          BitsAndBytesConfig, get_linear_schedule_with_warmup)
from peft import LoraConfig, get_peft_model
assert torch.cuda.is_available(), "No GPU"
df = pd.read_csv(RAW, index_col="PatientID")
assert len(df) == 925 and not df.record.str.contains("Sex|Male|Female").any(), "records.csv is not the sex-free version"
EPOCHS, LR, ACC = 3, 1e-4, 8
LLM, VLM = "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct"
q4 = lambda dt: BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt)


def prompt(p, record, image):            # identical wording to rerun_nosex.py (no retrieval)
    t = "You are helping estimate risk for a patient hospitalized with COVID-19.\n\n"
    if image: t += "The image is this patient's chest X-ray from admission.\n"
    if record: t += f"Current patient at admission: {df.record[p]}\n"
    return t + "\nWill the current patient die in the hospital? Answer with one word, Yes or No."


def save(fn, ids, s):
    pd.DataFrame({"PatientID": ids, "score": s}).to_csv(fn, index=False)


# ---------------- 1. zero-shot, full film, image only ----------------
@torch.inference_mode()
def full_film():
    fn = f"{OUT}/pred/zeroshot_VLM_X-ray_full.csv"
    if os.path.exists(fn): return
    PNG = {os.path.basename(f)[:-4]: f for f in glob.glob("/kaggle/input/**/png_natural/*.png", recursive=True)}
    missing = [p for p in df.index if p not in PNG]
    assert not missing, f"{len(missing)} full films not found: attach the sbu-covid dataset (png_natural folder)"
    proc = AutoProcessor.from_pretrained(VLM)
    for dt in (torch.float16, torch.bfloat16):
        net = AutoModelForImageTextToText.from_pretrained(VLM, dtype=dt, device_map={"": 0}).eval()
        tok = proc.tokenizer; Y, N = tok.encode("Yes")[0], tok.encode("No")[0]
        def one(p):
            img = Image.open(PNG[p]).convert("RGB").resize((448, 448))          # same input size as the cropped runs
            s = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt(p, False, True)}]}],
                                         tokenize=False, add_generation_prompt=True)
            x = proc(text=[s], images=[img], return_tensors="pt").to(net.device)
            z = net(**x, logits_to_keep=1).logits[0, -1].float(); return (z[Y] - z[N]).item()
        if np.isfinite(one(df.index[0])): break
        print("switching to bfloat16", flush=True); del net; gc.collect(); torch.cuda.empty_cache()
    save(fn, df.index, [one(p) for p in tqdm(df.index, desc="full film", mininterval=60)])
    print("saved full-film zero-shot", flush=True)
    del net; gc.collect(); torch.cuda.empty_cache()


# ---------------- 2. inner LLM fine-tuning (same settings as the paper) ----------------
tok = AutoTokenizer.from_pretrained(LLM); Y, N = tok.encode("Yes")[0], tok.encode("No")[0]


def diff(net, p):
    s = tok.apply_chat_template([{"role": "user", "content": prompt(p, True, False)}], tokenize=False, add_generation_prompt=True)
    x = tok(text=[s], return_tensors="pt").to("cuda")
    for d in (torch.float16, torch.bfloat16):
        for m in net.modules():
            if hasattr(m, "compute_dtype"): m.compute_dtype = d
        with torch.autocast("cuda", dtype=d): o = net(**x, logits_to_keep=1).logits[0, -1].float()
        z = o[Y] - o[N]
        if torch.isfinite(z): return z
    raise RuntimeError(f"non-finite score for {p}")


def inner(f, g):
    fn = f"{OUT}/pred/nested/ft_LLM_record_inner_f{f}_g{g}.csv"
    if os.path.exists(fn): return
    seed = 10 * f + g; random.seed(seed); torch.manual_seed(seed); t0 = time.time()
    b = AutoModelForCausalLM.from_pretrained(LLM, quantization_config=q4(torch.float16), dtype=torch.float16, device_map={"": 0})
    net = get_peft_model(b, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    ps = [q for q in net.parameters() if q.requires_grad]
    for q in ps: q.data = q.data.float()
    ids = df.index[~df.fold.isin([f, g])].tolist(); per = -(-len(ids) // ACC)
    opt = torch.optim.AdamW(ps, LR, weight_decay=0.01); sch = get_linear_schedule_with_warmup(opt, EPOCHS * per // 10, EPOCHS * per)
    sc = torch.amp.GradScaler("cuda")
    for ep in range(EPOCHS):
        net.train(); order = ids[:]; random.shuffle(order); tot = 0
        for i, p in enumerate(order):
            loss = F.binary_cross_entropy_with_logits(diff(net, p), torch.tensor(float(df.died[p]), device="cuda"))
            sc.scale(loss / ACC).backward(); tot += loss.item()
            if i % ACC == ACC - 1 or i == len(order) - 1:
                sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(ps, 1.0); sc.step(opt); sc.update(); sch.step(); opt.zero_grad()
        assert np.isfinite(tot), "training loss is not finite"
        print(f"inner f{f} g{g} epoch {ep+1}: loss {tot/len(order):.3f} ({(time.time()-t0)/60:.0f} min)", flush=True)
    net.eval(); test = df.index[df.fold == g]
    with torch.inference_mode(): s = [diff(net, p).item() for p in test]
    save(fn, test, s)
    print(f"saved inner f{f} g{g} (train {len(ids)}, test {len(test)}): {(time.time()-t0)/60:.0f} min", flush=True)
    del net, b, opt, ps; gc.collect(); torch.cuda.empty_cache()


if JOB == "A":
    full_film()
    for f, g in PAIRS[:10]: inner(f, g)
else:
    for f, g in PAIRS[10:]: inner(f, g)
print("JOB", JOB, "DONE", flush=True)
