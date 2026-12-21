#!/usr/bin/env python3
"""Build the Phase 2 Kaggle notebooks (phase2/01-seeds5.ipynb and
phase2/02-new-baselines.ipynb) from readable cell sources.

Edit this file, then run:
    python3 scripts/build_phase2_notebooks.py

The generated notebooks are self-contained and run on Kaggle with a T4 GPU.
They reuse the data from notebook 02:
    /kaggle/input/notebooks/venkatkolluu/02-data-preprocessingv2/data/processed
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "phase2"


def build(cells, path):
    nb = nbf.v4.new_notebook()
    for kind, src in cells:
        src = src.strip("\n") + "\n"
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(src))
        else:
            nb.cells.append(nbf.v4.new_code_cell(src))
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12.0"},
    }
    nbf.validate(nb)
    nbf.write(nb, str(path))
    print("wrote", path.relative_to(ROOT), f"({len(nb.cells)} cells)")


# ---------------------------------------------------------------------------
# Shared code blocks
# ---------------------------------------------------------------------------

INSTALL_CELL = r'''
# ================================
# Environment (same installs as notebook 05)
# ================================
!pip uninstall -y torchao
!pip install -q peft --no-deps
!pip install -q trl --no-deps
!pip install -q accelerate

import json, platform
import torch, transformers, datasets, peft, sklearn

print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("peft:", peft.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

env = {
    "phase": "__PHASE__",
    "python": platform.python_version(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "datasets": datasets.__version__,
    "peft": peft.__version__,
    "sklearn": sklearn.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
with open("/kaggle/working/__ENV_FILE__", "w") as f:
    json.dump(env, f, indent=2)
print("Saved __ENV_FILE__")
'''

BUILD_LOADERS = r'''
_LOADER_CACHE = {}

def build_loaders(language, budget):
    key = (language, budget)
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    train_df = pd.read_parquet(f"{DATA_ROOT}/{language}/train_{budget}.parquet")
    valid_df = pd.read_parquet(f"{DATA_ROOT}/{language}/valid.parquet")
    assert len(train_df) == budget, (language, budget, len(train_df))

    def tokenize(batch):
        return tokenizer(
            batch["premise"], batch["hypothesis"],
            truncation=True, padding="max_length", max_length=MAX_LENGTH
        )

    train_ds = Dataset.from_pandas(train_df).rename_column("label", "labels")
    valid_ds = Dataset.from_pandas(valid_df).rename_column("label", "labels")
    train_ds = train_ds.map(tokenize, batched=True)
    valid_ds = valid_ds.map(tokenize, batched=True)

    keep = ["input_ids", "attention_mask", "labels"]
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep])
    valid_ds = valid_ds.remove_columns([c for c in valid_ds.column_names if c not in keep])
    train_ds.set_format("torch")
    valid_ds.set_format("torch")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=64)
    _LOADER_CACHE[key] = (train_loader, valid_loader)
    return train_loader, valid_loader

def load_base_model():
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    ).cuda()

def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
'''

SAVE_ADAPTER = r'''
def save_adapter_and_classifier(model, save_dir):
    # Explicit classifier head save (same as notebook 05).
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    classifier_state = {
        k: v.cpu() for k, v in model.named_parameters() if "classifier" in k
    }
    torch.save(classifier_state, os.path.join(save_dir, "classifier_head.pt"))
    with open(os.path.join(save_dir, "adapter_info.json"), "w") as f:
        json.dump({"save_format": "peft_adapter_plus_classifier"}, f)
'''

TEST_EVAL_CELL = r'''
# ================================
# Held-out test evaluation (same as notebook 07)
# ================================
TEST_LOADERS = {}

def build_test_loader(language):
    if language in TEST_LOADERS:
        return TEST_LOADERS[language]
    test_df = pd.read_parquet(f"{DATA_ROOT}/{language}/test.parquet")

    def tokenize(batch):
        return tokenizer(
            batch["premise"], batch["hypothesis"],
            truncation=True, padding="max_length", max_length=MAX_LENGTH
        )

    ds = Dataset.from_pandas(test_df).rename_column("label", "labels").map(tokenize, batched=True)
    keep = ["input_ids", "attention_mask", "labels"]
    ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
    ds.set_format("torch")
    TEST_LOADERS[language] = DataLoader(ds, batch_size=64, shuffle=False)
    return TEST_LOADERS[language]

def load_evaluated_model(adapter_path):
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    ).cuda()
    model = PeftModel.from_pretrained(base_model, adapter_path)
    classifier_path = os.path.join(adapter_path, "classifier_head.pt")
    if os.path.exists(classifier_path):
        classifier_state = torch.load(classifier_path, map_location="cuda", weights_only=True)
        model.load_state_dict(classifier_state, strict=False)
    model.eval()
    return model

val_df = pd.read_csv(VALIDATION_CSV)
completed_test = set()
if os.path.exists(TEST_CSV) and not FRESH_START:
    existing = pd.read_csv(TEST_CSV)
    for _, row in existing.iterrows():
        completed_test.add((str(row["method"]), str(row["language"]), int(row["budget"]), int(row["seed"])))
    print(f"Found {len(completed_test)} completed test evaluations")

for idx, row in val_df.iterrows():
    method = str(row["method"])
    lang = str(row["language"])
    budget = int(row["budget"])
    seed = int(row["seed"])
    key = (method, lang, budget, seed)
    if key in completed_test:
        print(f"[{idx + 1}/{len(val_df)}] SKIP test {method} | {lang} | budget={budget} | seed={seed}")
        continue
    adapter_path = adapter_save_path(method, lang, budget, seed)
    if not os.path.isdir(adapter_path):
        print(f"[{idx + 1}/{len(val_df)}] MISSING adapter: {adapter_path}")
        continue
    print(f"[{idx + 1}/{len(val_df)}] Test {method} | {lang} | budget={budget} | seed={seed}")
    model = None
    try:
        model = load_evaluated_model(adapter_path)
        preds, labels = [], []
        with torch.no_grad():
            for batch in build_test_loader(lang):
                batch = {k: v.cuda() for k, v in batch.items()}
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"]
                )
                preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
                labels.extend(batch["labels"].cpu().numpy())
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="macro")
        res = {
            "method": method, "language": lang, "budget": budget, "seed": seed,
            "test_accuracy": round(acc, 6), "test_macro_f1": round(f1, 6),
        }
        file_exists = os.path.exists(TEST_CSV)
        pd.DataFrame([res]).to_csv(TEST_CSV, mode="a", header=not file_exists, index=False)
        print(f"   Test Acc: {acc:.4f} | Test Macro-F1: {f1:.4f}")
    except Exception as e:
        print(f"   ERROR: {e}")
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()
'''

FINAL_CHECK_CELL = r'''
val = pd.read_csv(VALIDATION_CSV)
test = pd.read_csv(TEST_CSV)

def _keys(df):
    return {
        (str(r["method"]), str(r["language"]), int(r["budget"]), int(r["seed"]))
        for _, r in df.iterrows()
    }

val_keys = _keys(val)
test_keys = _keys(test)
print(f"Validation rows: {len(val)}/{__RUNS__}   Test rows: {len(test)}/{__RUNS__}")
assert len(val) == __RUNS__, f"Expected __RUNS__ validation rows, got {len(val)}"
assert len(test) == __RUNS__, f"Expected __RUNS__ test rows, got {len(test)}"
assert val_keys == test_keys, "Validation and test keys differ"
print(f"__LABEL__ ready: {len(val)} validation and {len(test)} test runs complete.")
'''


# ---------------------------------------------------------------------------
# Notebook 01: seeds 5 at budgets 100 and 1,000
# ---------------------------------------------------------------------------

SEEDS5_MD = r'''
# Phase 2a — seeds 5 at budgets 100 and 1,000

Training + held-out test evaluation for two new seeds (789, 1011) at the
unstable budgets (100 and 1,000). The existing seeds (42, 123, 456) from
notebook 05 are reused. This notebook adds **24 validation runs and 24 test
runs** (2 methods x 2 languages x 2 budgets x 2 new seeds).

Protocol matches notebook 05: `xlm-roberta-base`, sequence classification,
LoRA r=8 alpha=16, DoRA, IA3; LRs from notebook 04; epochs 10 at budget 100
and 5 at budget 1,000; batch 32; max length 128; one T4 GPU.

Inputs attached to this Kaggle notebook:
- notebook output `venkatkolluu/02-data-preprocessingv2`
- notebook output `venkatkolluu/04-hyperparameter-search`

Outputs in `/kaggle/working`:
- `seeds5_validation_results.csv` (24 rows)
- `seeds5_test_results.csv` (24 rows)
- `seeds5_adapters/` (adapter + `classifier_head.pt` per run)
- `seeds5_environment.json`
'''

SEEDS5_CONFIG = r'''
# ================================
# Configuration
# ================================
import os, shutil, time, math, json, gc
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, IA3Config, TaskType, get_peft_model, PeftModel
from datasets import Dataset
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, f1_score

MODEL_NAME = "xlm-roberta-base"
NUM_LABELS = 3
MAX_LENGTH = 128
BATCH_SIZE = 32
DATA_ROOT = "/kaggle/input/notebooks/venkatkolluu/02-data-preprocessingv2/data/processed"
CHOSEN_LRS_JSON = "/kaggle/input/notebooks/venkatkolluu/04-hyperparameter-search/chosen_lrs.json"

METHODS = ["lora", "dora", "ia3"]
LANGUAGES = ["hi", "te"]
BUDGETS = [100, 1000]
NEW_SEEDS = [789, 1011]
EXISTING_SEEDS = [42, 123, 456]  # already in notebook 05

VALIDATION_CSV = "/kaggle/working/seeds5_validation_results.csv"
TEST_CSV = "/kaggle/working/seeds5_test_results.csv"
RESULTS_JSONL = "/kaggle/working/seeds5_validation_results.jsonl"
ADAPTERS_ROOT = "/kaggle/working/seeds5_adapters"

# Keep False to resume in the same Kaggle session. Set True only for a clean rerun.
FRESH_START = False

if FRESH_START:
    for path in [RESULTS_JSONL, VALIDATION_CSV, TEST_CSV]:
        if os.path.exists(path):
            os.remove(path)
    if os.path.isdir(ADAPTERS_ROOT):
        shutil.rmtree(ADAPTERS_ROOT)
os.makedirs(ADAPTERS_ROOT, exist_ok=True)

TOTAL_RUNS = len(METHODS) * len(LANGUAGES) * len(BUDGETS) * len(NEW_SEEDS)
assert TOTAL_RUNS == 24, TOTAL_RUNS
assert set(NEW_SEEDS).isdisjoint(EXISTING_SEEDS)

# Chosen LRs from notebook 04 (results/04-hyperparameter-search/chosen_lrs.json).
FALLBACK_LRS = {"lora": 1e-4, "dora": 1e-4, "ia3": 5e-3}
if os.path.exists(CHOSEN_LRS_JSON):
    with open(CHOSEN_LRS_JSON) as f:
        CHOSEN_LRS = {k: float(v) for k, v in json.load(f).items()}
    assert CHOSEN_LRS == FALLBACK_LRS, CHOSEN_LRS
else:
    print("WARNING: notebook 04 output not attached; using embedded chosen LRs")
    CHOSEN_LRS = dict(FALLBACK_LRS)
print("Chosen LRs:", CHOSEN_LRS)

def get_epochs_for_budget(budget):
    if budget >= 10000:
        return 3
    elif budget >= 1000:
        return 5
    else:
        return 10

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("Expected validation runs:", TOTAL_RUNS)
print("Expected test runs:", TOTAL_RUNS)
'''

SEEDS5_MODELS = r'''
# ================================
# Data loading + model builders (same as notebook 05)
# ================================
__BUILD_LOADERS__

def build_model(method):
    base = load_base_model()
    if method == "lora":
        config = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.1, bias="none",
            task_type=TaskType.SEQ_CLS, target_modules=["query", "value"],
            modules_to_save=["classifier"]
        )
        return get_peft_model(base, config)
    if method == "dora":
        config = LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.1, bias="none", use_dora=True,
            task_type=TaskType.SEQ_CLS, target_modules=["query", "value"],
            modules_to_save=["classifier"]
        )
        return get_peft_model(base, config)
    if method == "ia3":
        config = IA3Config(
            task_type=TaskType.SEQ_CLS,
            target_modules=["key", "value", "output.dense"],
            feedforward_modules=["output.dense"],
            modules_to_save=["classifier"]
        )
        return get_peft_model(base, config)
    raise ValueError(f"Unknown method: {method}")

def adapter_save_path(method, language, budget, seed):
    return os.path.join(ADAPTERS_ROOT, method, language, f"budget{budget}_seed{seed}")
__SAVE_ADAPTER__

# Structural checks before the sweep.
for method in METHODS:
    probe = build_model(method)
    names = [n for n, p in probe.named_parameters() if p.requires_grad]
    assert any("classifier" in n for n in names), f"classifier frozen for {method}"
    print(f"{method}: trainable params = {count_trainable_params(probe)}")
    del probe
torch.cuda.empty_cache()
for language in LANGUAGES:
    for budget in BUDGETS:
        train_loader, _ = build_loaders(language, budget)
        assert len(train_loader.dataset) == budget, (language, budget, len(train_loader.dataset))
print("Builders and budgets checked")
'''

SEEDS5_TRAIN_FN = r'''
# ================================
# Train + evaluate one configuration (same protocol as notebook 05)
# ================================
def train_and_evaluate(method, language, budget, seed):
    epochs = get_epochs_for_budget(budget)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    train_loader, valid_loader = build_loaders(language, budget)
    model = build_model(method)
    lr = CHOSEN_LRS[method]
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    scaler = GradScaler("cuda")
    trainable_params = count_trainable_params(model)

    model.train()
    start = time.perf_counter()
    for epoch in range(epochs):
        for batch in train_loader:
            batch = {k: v.cuda() for k, v in batch.items()}
            optimizer.zero_grad()
            with autocast("cuda"):
                outputs = model(**batch)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
    train_time = time.perf_counter() - start

    # Peak memory (same dry-run method as notebook 05)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    with torch.no_grad():
        batch = next(iter(train_loader))
        batch = {k: v.cuda() for k, v in batch.items()}
        with autocast("cuda"):
            _ = model(**batch)
    peak_memory_gb = torch.cuda.max_memory_allocated() / 1024**3

    # Validation evaluation
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in valid_loader:
            batch = {k: v.cuda() for k, v in batch.items()}
            with autocast("cuda"):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"]
                )
            preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            trues.extend(batch["labels"].cpu().numpy())

    accuracy = accuracy_score(trues, preds)
    macro_f1 = f1_score(trues, preds, average="macro")

    save_dir = adapter_save_path(method, language, budget, seed)
    save_adapter_and_classifier(model, save_dir)

    del model
    torch.cuda.empty_cache()

    return {
        "method": method, "language": language, "budget": budget, "seed": seed,
        "lr": lr, "epochs": epochs,
        "accuracy": round(accuracy, 6), "macro_f1": round(macro_f1, 6),
        "trainable_params": trainable_params,
        "peak_gpu_memory_gb": round(peak_memory_gb, 4),
        "training_time_sec": round(train_time, 2),
        "adapter_path": save_dir,
    }
'''

SEEDS5_TRAIN_LOOP = r'''
# ================================
# Resumable training loop (24 runs)
# ================================
completed = set()
if os.path.exists(RESULTS_JSONL) and not FRESH_START:
    with open(RESULTS_JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in rec and "method" in rec:
                key = (rec["method"], rec["language"], int(rec["budget"]), int(rec["seed"]))
                if os.path.isdir(adapter_save_path(*key)):
                    completed.add(key)
    print(f"Found {len(completed)} completed runs with saved adapters")

current = 0
for method in METHODS:
    for language in LANGUAGES:
        for budget in BUDGETS:
            for seed in NEW_SEEDS:
                current += 1
                key = (method, language, budget, seed)
                if key in completed:
                    print(f"[{current}/{TOTAL_RUNS}] SKIP {method} | {language} | budget={budget} | seed={seed}")
                    continue
                print(f"\n[{current}/{TOTAL_RUNS}] RUN {method} | {language} | budget={budget} | seed={seed}")
                try:
                    result = train_and_evaluate(method, language, budget, seed)
                    print(f"  Acc: {result['accuracy']:.4f}  F1: {result['macro_f1']:.4f}  Time: {result['training_time_sec']:.1f}s")
                    with open(RESULTS_JSONL, "a") as f:
                        f.write(json.dumps(result) + "\n")
                except Exception as e:
                    print(f"  ERROR: {e}")
                    with open(RESULTS_JSONL, "a") as f:
                        f.write(json.dumps({
                            "method": method, "language": language,
                            "budget": budget, "seed": seed, "error": str(e)
                        }) + "\n")

print(f"\nTraining loop attempted all {TOTAL_RUNS} configurations.")
'''

SEEDS5_AGGREGATE = r'''
# ================================
# Write validation CSV
# ================================
if not os.path.exists(RESULTS_JSONL):
    raise FileNotFoundError("Run the training loop first.")

all_runs = []
with open(RESULTS_JSONL) as f:
    for line in f:
        line = line.strip()
        if line:
            all_runs.append(json.loads(line))

results_df = pd.DataFrame(all_runs)
if "error" in results_df.columns:
    successful = results_df[results_df["error"].isna()].copy()
else:
    successful = results_df.copy()

COLUMNS = [
    "method", "language", "budget", "seed", "lr", "epochs",
    "accuracy", "macro_f1", "trainable_params",
    "peak_gpu_memory_gb", "training_time_sec", "adapter_path",
]
successful = successful[[c for c in COLUMNS if c in successful.columns]]
successful.to_csv(VALIDATION_CSV, index=False)

print(f"Total records: {len(results_df)}  Successful: {len(successful)}  Failed: {len(results_df) - len(successful)}")
collapsed = successful[successful["accuracy"].round(4) == 0.3333]
print(f"Runs stuck at chance (accuracy 0.3333): {len(collapsed)} / {len(successful)}")
if len(collapsed) > 0:
    print(collapsed[["method", "language", "budget", "seed"]].to_string(index=False))
if len(successful) > 0:
    display(successful.groupby(["method", "budget"])["macro_f1"].mean().unstack())
'''


# ---------------------------------------------------------------------------
# Notebook 02: AdaLoRA and VeRA baselines
# ---------------------------------------------------------------------------

BASELINES_MD = r'''
# Phase 2b — AdaLoRA and VeRA baselines

Step 1: pooled LR search at budget 2,000 (same protocol as notebook 04:
both languages, seeds 42 and 123, 8-point grid, 5 epochs = **64 validation-only
runs**). Pick one LR per method by the best mean validation macro-F1 across
languages and seeds (ties go to the lower LR).

Step 2: train AdaLoRA and VeRA with the chosen LRs at budgets
500 / 2,000 / 20,000, both languages, seeds 42, 123, 456 (**36 validation +
36 test runs**).

Configs:
- AdaLoRA: `AdaLoraConfig(init_r=12, target_r=8, lora_alpha=16,
  lora_dropout=0.1, bias="none", target_modules=["query", "value"],
  modules_to_save=["classifier"], orth_reg_weight=0.5, beta1=beta2=0.85)`,
  with `tinit`, `tfinal`, `deltaT` each 10% of total steps and `total_step`
  set from the real loader length. `update_and_allocate` is called every step.
- VeRA: `VeraConfig(r=256, d_initial=0.1, target_modules=["query", "value"],
  modules_to_save=["classifier"], save_projection=True)`.
- Epochs follow notebook 05: budget 500 -> 10, 2,000 -> 5, 20,000 -> 3;
  batch 32; max length 128.

Input attached to this Kaggle notebook:
- notebook output `venkatkolluu/02-data-preprocessingv2`

Outputs in `/kaggle/working`:
- `new_baselines_lr_search.csv` (64 rows)
- `chosen_lrs_phase2.json`
- `new_baselines_validation_results.csv` (36 rows)
- `new_baselines_test_results.csv` (36 rows)
- `baselines_adapters/` (adapter + `classifier_head.pt` per run)
- `baselines_environment.json`
'''

BASELINES_CONFIG = r'''
# ================================
# Configuration
# ================================
import os, shutil, time, math, json, gc
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import AdaLoraConfig, VeraConfig, TaskType, get_peft_model, PeftModel
from datasets import Dataset
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, f1_score

MODEL_NAME = "xlm-roberta-base"
NUM_LABELS = 3
MAX_LENGTH = 128
BATCH_SIZE = 32
DATA_ROOT = "/kaggle/input/notebooks/venkatkolluu/02-data-preprocessingv2/data/processed"

METHODS = ["adalora", "vera"]
LANGUAGES = ["hi", "te"]
LR_GRID = [5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
SEARCH_BUDGET = 2000
SEARCH_SEEDS = [42, 123]
BASELINE_BUDGETS = [500, 2000, 20000]
BASELINE_SEEDS = [42, 123, 456]

LR_SEARCH_JSONL = "/kaggle/working/new_baselines_lr_search.jsonl"
LR_SEARCH_CSV = "/kaggle/working/new_baselines_lr_search.csv"
CHOSEN_LRS_FILE = "/kaggle/working/chosen_lrs_phase2.json"
RESULTS_JSONL = "/kaggle/working/new_baselines_validation_results.jsonl"
VALIDATION_CSV = "/kaggle/working/new_baselines_validation_results.csv"
TEST_CSV = "/kaggle/working/new_baselines_test_results.csv"
ADAPTERS_ROOT = "/kaggle/working/baselines_adapters"

# Keep False to resume in the same Kaggle session. Set True only for a clean rerun.
FRESH_START = False

if FRESH_START:
    for path in [LR_SEARCH_JSONL, LR_SEARCH_CSV, CHOSEN_LRS_FILE, RESULTS_JSONL, VALIDATION_CSV, TEST_CSV]:
        if os.path.exists(path):
            os.remove(path)
    if os.path.isdir(ADAPTERS_ROOT):
        shutil.rmtree(ADAPTERS_ROOT)
os.makedirs(ADAPTERS_ROOT, exist_ok=True)

SEARCH_RUNS = len(METHODS) * len(LANGUAGES) * len(LR_GRID) * len(SEARCH_SEEDS)
BASELINE_RUNS = len(METHODS) * len(LANGUAGES) * len(BASELINE_BUDGETS) * len(BASELINE_SEEDS)
assert SEARCH_RUNS == 64, SEARCH_RUNS
assert BASELINE_RUNS == 36, BASELINE_RUNS
print("Expected LR search runs (validation only):", SEARCH_RUNS)
print("Expected baseline validation runs:", BASELINE_RUNS)
print("Expected baseline test runs:", BASELINE_RUNS)

def get_epochs_for_budget(budget):
    if budget >= 10000:
        return 3
    elif budget >= 1000:
        return 5
    else:
        return 10

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
'''

BASELINES_MODELS = r'''
# ================================
# Data loading + model builders
# ================================
__BUILD_LOADERS__

def build_model(method, total_step=None):
    base = load_base_model()
    if method == "adalora":
        if total_step is None or total_step <= 0:
            raise ValueError("AdaLoRA needs total_step > 0")
        # 10% warmup, 10% final fine-tuning, allocate rank every 10% of steps.
        tinit = max(1, int(0.1 * total_step))
        tfinal = max(1, int(0.1 * total_step))
        deltaT = max(1, total_step // 10)
        config = AdaLoraConfig(
            task_type=TaskType.SEQ_CLS,
            init_r=12, target_r=8,
            lora_alpha=16, lora_dropout=0.1, bias="none",
            target_modules=["query", "value"],
            modules_to_save=["classifier"],
            orth_reg_weight=0.5, beta1=0.85, beta2=0.85,
            tinit=tinit, tfinal=tfinal, deltaT=deltaT,
            total_step=total_step,
        )
        return get_peft_model(base, config)
    if method == "vera":
        config = VeraConfig(
            task_type=TaskType.SEQ_CLS,
            r=256, d_initial=0.1,
            target_modules=["query", "value"],
            modules_to_save=["classifier"],
            save_projection=True,
        )
        return get_peft_model(base, config)
    raise ValueError(f"Unknown method: {method}")

def adapter_save_path(method, language, budget, seed):
    return os.path.join(ADAPTERS_ROOT, method, language, f"budget{budget}_seed{seed}")
__SAVE_ADAPTER__

# Structural checks before the LR search.
search_steps = get_epochs_for_budget(SEARCH_BUDGET) * math.ceil(SEARCH_BUDGET / BATCH_SIZE)
for method in METHODS:
    probe = build_model(method, total_step=search_steps)
    names = [n for n, p in probe.named_parameters() if p.requires_grad]
    assert any("classifier" in n for n in names), f"classifier frozen for {method}"
    if method == "adalora":
        assert hasattr(probe.base_model, "update_and_allocate"), "AdaLoRA update_and_allocate missing"
    print(f"{method}: trainable params = {count_trainable_params(probe)}")
    del probe
    torch.cuda.empty_cache()
for language in LANGUAGES:
    for budget in sorted(set(BASELINE_BUDGETS + [SEARCH_BUDGET])):
        train_loader, _ = build_loaders(language, budget)
        assert len(train_loader.dataset) == budget, (language, budget, len(train_loader.dataset))
print("Builders and budgets checked")
'''

BASELINES_TRAIN_FN = r'''
# ================================
# Train + validation evaluation (shared by LR search and baseline runs)
# ================================
def evaluate_on_validation(model, valid_loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in valid_loader:
            batch = {k: v.cuda() for k, v in batch.items()}
            with autocast("cuda"):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"]
                )
            preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            trues.extend(batch["labels"].cpu().numpy())
    accuracy = accuracy_score(trues, preds)
    macro_f1 = f1_score(trues, preds, average="macro")
    return accuracy, macro_f1

def train_and_evaluate(method, language, budget, seed, lr, save_adapter):
    epochs = get_epochs_for_budget(budget)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    train_loader, valid_loader = build_loaders(language, budget)
    total_step = epochs * len(train_loader)
    model = build_model(method, total_step=total_step)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    scaler = GradScaler("cuda")
    trainable_params = count_trainable_params(model)

    model.train()
    start = time.perf_counter()
    global_step = 0
    for epoch in range(epochs):
        for batch in train_loader:
            batch = {k: v.cuda() for k, v in batch.items()}
            with autocast("cuda"):
                outputs = model(**batch)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if method == "adalora":
                # PEFT AdaLoRA needs this after the optimizer step and before
                # zero_grad, else the rank budget is never updated.
                model.base_model.update_and_allocate(global_step)
            optimizer.zero_grad()
            global_step += 1
    train_time = time.perf_counter() - start
    assert global_step == total_step, (global_step, total_step)

    # Peak memory (same dry-run method as notebook 05)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    with torch.no_grad():
        batch = next(iter(train_loader))
        batch = {k: v.cuda() for k, v in batch.items()}
        with autocast("cuda"):
            _ = model(**batch)
    peak_memory_gb = torch.cuda.max_memory_allocated() / 1024**3

    accuracy, macro_f1 = evaluate_on_validation(model, valid_loader)

    save_dir = None
    if save_adapter:
        save_dir = adapter_save_path(method, language, budget, seed)
        save_adapter_and_classifier(model, save_dir)

    del model
    torch.cuda.empty_cache()

    return {
        "method": method, "language": language, "budget": budget, "seed": seed,
        "lr": lr, "epochs": epochs,
        "accuracy": round(accuracy, 6), "macro_f1": round(macro_f1, 6),
        "trainable_params": trainable_params,
        "peak_gpu_memory_gb": round(peak_memory_gb, 4),
        "training_time_sec": round(train_time, 2),
        "adapter_path": save_dir if save_dir is not None else "",
    }
'''

BASELINES_SEARCH_LOOP = r'''
# ================================
# Step 1 — pooled LR search (validation only, 64 runs)
# ================================
completed_search = set()
if os.path.exists(LR_SEARCH_JSONL) and not FRESH_START:
    with open(LR_SEARCH_JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in rec and "method" in rec:
                completed_search.add((
                    rec["method"], rec["language"], int(rec["budget"]),
                    int(rec["seed"]), round(float(rec["lr"]), 12)
                ))
    print(f"Found {len(completed_search)} completed search runs")

current = 0
for method in METHODS:
    for language in LANGUAGES:
        for seed in SEARCH_SEEDS:
            for lr in LR_GRID:
                current += 1
                key = (method, language, SEARCH_BUDGET, seed, round(float(lr), 12))
                if key in completed_search:
                    print(f"[{current}/{SEARCH_RUNS}] SKIP search {method} | {language} | seed={seed} | lr={lr}")
                    continue
                print(f"\n[{current}/{SEARCH_RUNS}] SEARCH {method} | {language} | budget={SEARCH_BUDGET} | seed={seed} | lr={lr}")
                try:
                    result = train_and_evaluate(
                        method, language, SEARCH_BUDGET, seed, lr, save_adapter=False
                    )
                    print(f"  Acc: {result['accuracy']:.4f}  F1: {result['macro_f1']:.4f}  Time: {result['training_time_sec']:.1f}s")
                    with open(LR_SEARCH_JSONL, "a") as f:
                        f.write(json.dumps(result) + "\n")
                except Exception as e:
                    print(f"  ERROR: {e}")
                    with open(LR_SEARCH_JSONL, "a") as f:
                        f.write(json.dumps({
                            "method": method, "language": language,
                            "budget": SEARCH_BUDGET, "seed": seed,
                            "lr": lr, "error": str(e)
                        }) + "\n")

print(f"\nLR search loop attempted all {SEARCH_RUNS} configurations.")
'''

BASELINES_SEARCH_AGG = r'''
# ================================
# Pick one LR per method from the completed LR search
# ================================
if not os.path.exists(LR_SEARCH_JSONL):
    raise FileNotFoundError("Run the LR search loop first.")

rows = []
with open(LR_SEARCH_JSONL) as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))
search_df = pd.DataFrame(rows)
if "error" in search_df.columns:
    search_ok = search_df[search_df["error"].isna()].copy()
else:
    search_ok = search_df.copy()
search_ok.to_csv(LR_SEARCH_CSV, index=False)
print(f"LR search records: {len(search_df)}  Successful: {len(search_ok)}  Failed: {len(search_df) - len(search_ok)}")
if len(search_ok) != SEARCH_RUNS:
    raise RuntimeError(f"LR search incomplete: {len(search_ok)}/{SEARCH_RUNS} successful runs. Finish the loop first.")

summary = (
    search_ok.groupby(["method", "lr"], as_index=False)
    .agg(mean_macro_f1=("macro_f1", "mean"),
         sd_macro_f1=("macro_f1", "std"),
         n=("macro_f1", "count"))
    .sort_values(["method", "mean_macro_f1", "lr"], ascending=[True, False, True])
)
chosen = {}
for method in METHODS:
    sub = summary[summary["method"] == method].sort_values(
        ["mean_macro_f1", "lr"], ascending=[False, True]
    )
    chosen[method] = float(sub.iloc[0]["lr"])

with open(CHOSEN_LRS_FILE, "w") as f:
    json.dump(chosen, f, indent=2)
print("Chosen LRs:", chosen)
display(summary)
'''

BASELINES_TRAIN_LOOP = r'''
# ================================
# Step 2 — train baselines with the chosen LRs (36 runs)
# ================================
if not os.path.exists(CHOSEN_LRS_FILE):
    raise FileNotFoundError("Run the LR search and selection cell first.")
with open(CHOSEN_LRS_FILE) as f:
    CHOSEN_LRS = {k: float(v) for k, v in json.load(f).items()}
print("Chosen LRs:", CHOSEN_LRS)

completed = set()
if os.path.exists(RESULTS_JSONL) and not FRESH_START:
    with open(RESULTS_JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in rec and "method" in rec:
                key = (rec["method"], rec["language"], int(rec["budget"]), int(rec["seed"]))
                if os.path.isdir(adapter_save_path(*key)):
                    completed.add(key)
    print(f"Found {len(completed)} completed baseline runs with saved adapters")

current = 0
for method in METHODS:
    for language in LANGUAGES:
        for budget in BASELINE_BUDGETS:
            for seed in BASELINE_SEEDS:
                current += 1
                key = (method, language, budget, seed)
                if key in completed:
                    print(f"[{current}/{BASELINE_RUNS}] SKIP {method} | {language} | budget={budget} | seed={seed}")
                    continue
                print(f"\n[{current}/{BASELINE_RUNS}] RUN {method} | {language} | budget={budget} | seed={seed}")
                try:
                    result = train_and_evaluate(
                        method, language, budget, seed,
                        lr=CHOSEN_LRS[method], save_adapter=True
                    )
                    print(f"  Acc: {result['accuracy']:.4f}  F1: {result['macro_f1']:.4f}  Time: {result['training_time_sec']:.1f}s")
                    with open(RESULTS_JSONL, "a") as f:
                        f.write(json.dumps(result) + "\n")
                except Exception as e:
                    print(f"  ERROR: {e}")
                    with open(RESULTS_JSONL, "a") as f:
                        f.write(json.dumps({
                            "method": method, "language": language,
                            "budget": budget, "seed": seed, "error": str(e)
                        }) + "\n")

print(f"\nBaseline training loop attempted all {BASELINE_RUNS} configurations.")
'''

BASELINES_AGGREGATE = r'''
# ================================
# Write baseline validation CSV
# ================================
if not os.path.exists(RESULTS_JSONL):
    raise FileNotFoundError("Run the baseline training loop first.")

all_runs = []
with open(RESULTS_JSONL) as f:
    for line in f:
        line = line.strip()
        if line:
            all_runs.append(json.loads(line))

results_df = pd.DataFrame(all_runs)
if "error" in results_df.columns:
    successful = results_df[results_df["error"].isna()].copy()
else:
    successful = results_df.copy()

COLUMNS = [
    "method", "language", "budget", "seed", "lr", "epochs",
    "accuracy", "macro_f1", "trainable_params",
    "peak_gpu_memory_gb", "training_time_sec", "adapter_path",
]
successful = successful[[c for c in COLUMNS if c in successful.columns]]
successful.to_csv(VALIDATION_CSV, index=False)

print(f"Total records: {len(results_df)}  Successful: {len(successful)}  Failed: {len(results_df) - len(successful)}")
collapsed = successful[successful["accuracy"].round(4) == 0.3333]
print(f"Runs stuck at chance (accuracy 0.3333): {len(collapsed)} / {len(successful)}")
if len(collapsed) > 0:
    print(collapsed[["method", "language", "budget", "seed"]].to_string(index=False))
if len(successful) > 0:
    display(successful.groupby(["method", "budget"])["macro_f1"].mean().unstack())
'''


def main():
    OUT_DIR.mkdir(exist_ok=True)

    seeds5_cells = [
        ("md", SEEDS5_MD),
        ("code", INSTALL_CELL.replace("__PHASE__", "2a-seeds5").replace("__ENV_FILE__", "seeds5_environment.json")),
        ("code", SEEDS5_CONFIG),
        ("code", SEEDS5_MODELS.replace("__BUILD_LOADERS__", BUILD_LOADERS.strip()).replace("__SAVE_ADAPTER__", SAVE_ADAPTER.strip())),
        ("code", SEEDS5_TRAIN_FN),
        ("code", SEEDS5_TRAIN_LOOP),
        ("code", SEEDS5_AGGREGATE),
        ("code", TEST_EVAL_CELL),
        ("code", FINAL_CHECK_CELL.replace("__RUNS__", "24").replace("__LABEL__", "Phase 2a")),
    ]
    build(seeds5_cells, OUT_DIR / "01-seeds5.ipynb")

    baselines_cells = [
        ("md", BASELINES_MD),
        ("code", INSTALL_CELL.replace("__PHASE__", "2b-new-baselines").replace("__ENV_FILE__", "baselines_environment.json")),
        ("code", BASELINES_CONFIG),
        ("code", BASELINES_MODELS.replace("__BUILD_LOADERS__", BUILD_LOADERS.strip()).replace("__SAVE_ADAPTER__", SAVE_ADAPTER.strip())),
        ("code", BASELINES_TRAIN_FN),
        ("code", BASELINES_SEARCH_LOOP),
        ("code", BASELINES_SEARCH_AGG),
        ("code", BASELINES_TRAIN_LOOP),
        ("code", BASELINES_AGGREGATE),
        ("code", TEST_EVAL_CELL),
        ("code", FINAL_CHECK_CELL.replace("__RUNS__", "36").replace("__LABEL__", "Phase 2b")),
    ]
    build(baselines_cells, OUT_DIR / "02-new-baselines.ipynb")


if __name__ == "__main__":
    main()
