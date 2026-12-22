#!/usr/bin/env python3
"""Build the Phase 3 Kaggle notebooks from readable cell sources.

Outputs:
    phase3/00-data-prep.ipynb
    phase3/01-urdu-sweep.ipynb
    phase3/02-bengali-sweep.ipynb
    phase3/03-tamil-sweep.ipynb
    phase3/04-hungarian-hurte.ipynb

Run:
    python3 scripts/build_phase3_notebooks.py

Phase 3 scope:
- Urdu (`ur`): XNLI 3-way, budgets 50..20,000, 3 seeds, 3 methods
  = 54 validation + 54 held-out test runs.
- Bengali (`bn`) and Tamil (`ta`): IndicXNLI 3-way, same grid
  = 54 validation + 54 test runs each.
- Hungarian (`hu`): HuRTE 2-way, max_length 256, budgets 50..2,000,
  3 seeds, 3 methods = 45 validation runs (no labelled test split).
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "phase3"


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
# 00 — Data preparation (CPU, no GPU)
# ---------------------------------------------------------------------------

DATA_PREP_MD = r'''
# Phase 3 — data preparation for Urdu, Bengali, Tamil and Hungarian (HuRTE)

Builds nested stratified budget subsets with the **same protocol as notebook 02**
(`StratifiedShuffleSplit`, label-stratified, `random_state=42`, budgets chosen
from largest to smallest so every smaller budget is a subset of the next larger
one).

Sources:
- `ur`: `facebook/xnli` (`ur/train`, `ur/validation`, `ur/test` parquet), 3-way.
- `bn`, `ta`: `Divyanshu/indicxnli` `forward/{train,dev,test}/xnli_{bn,ta}.json`, 3-way.
- `hu`: `NYTK/HuRTE` `data/train.json` + `data/val.json`, 2-way, budgets 50..2,000.
  The official HuRTE test split has no labels and is not used.

Validation duplicates are removed (`drop_duplicates` on premise/hypothesis/label);
this fixes the duplicated rows in Tamil dev (3,238 -> 2,490) and leaves the other
validation splits unchanged. Training rows are kept as released, matching the
protocol used for Hindi/Telugu.

Outputs under `/kaggle/working/data/processed`:
- `ur/`, `bn/`, `ta/`: `train_{50,100,500,1000,2000,20000}.parquet`, `valid.parquet`, `test.parquet`
- `hu/`: `train_{50,100,500,1000,2000}.parquet`, `valid.parquet` (no test)
- `manifest.json`, `audit.csv`

Runtime: CPU only, a few minutes (downloads + stratified sampling).
'''

DATA_PREP_META = r'''
# ================================
# Environment + paths
# ================================
import os, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from huggingface_hub import hf_hub_download

print("pandas:", pd.__version__)
print("numpy:", np.__version__)

# /kaggle/working on Kaggle; override only for local CPU tests.
WORK_DIR = Path(os.environ.get("PHASE3_WORK_DIR", "/kaggle/working"))
PROCESSED_DIR = WORK_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SUBSAMPLE_SEED = 42
BUDGETS_3WAY = [50, 100, 500, 1000, 2000, 20000]
BUDGETS_HU = [50, 100, 500, 1000, 2000]
LABELS_3WAY = [0, 1, 2]
LABELS_HU = [0, 1]
print("Working dir:", WORK_DIR)
print("Processed dir:", PROCESSED_DIR)
'''

DATA_PREP_LOADERS = r'''
# ================================
# Source loaders (all return premise/hypothesis/label only)
# ================================
def _clean(df, dataset):
    df = df[["premise", "hypothesis", "label"]].copy()
    df["premise"] = df["premise"].astype(str)
    df["hypothesis"] = df["hypothesis"].astype(str)
    df["label"] = df["label"].astype(int)
    return df

def load_indicxnli(lang, split):
    path = hf_hub_download(
        repo_id="Divyanshu/indicxnli",
        filename=f"forward/{split}/xnli_{lang}.json",
        repo_type="dataset",
    )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = next(iter(data.values()))
    return _clean(pd.DataFrame(records), "IndicXNLI")

def load_xnli_ur(split):
    path = hf_hub_download(
        repo_id="facebook/xnli",
        filename=f"ur/{split}-00000-of-00001.parquet",
        repo_type="dataset",
    )
    return _clean(pd.read_parquet(path), "XNLI")

def load_hurte(split):
    path = hf_hub_download(
        repo_id="NYTK/HuRTE",
        filename=f"data/{split}.json",
        repo_type="dataset",
    )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = [
        {"premise": str(r["premise"]), "hypothesis": str(r["hypothesis"]), "label": int(r["label"])}
        for r in data
    ]
    return _clean(pd.DataFrame(rows), "HuRTE")
'''

DATA_PREP_PROCESS = r'''
# ================================
# Nested stratified subsets + checks + save
# ================================
def create_nested_subsets(df, budgets, seed=SUBSAMPLE_SEED):
    """Same function as notebook 02: largest budget first, then subsample down."""
    budgets = sorted(budgets, reverse=True)
    subsets = {}
    current = df.copy()
    for budget in budgets:
        assert budget <= len(current), (budget, len(current))
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=budget, random_state=seed)
        idx, _ = next(splitter.split(current, current["label"]))
        current = current.iloc[idx].reset_index(drop=True)
        subsets[budget] = current.copy()
    return dict(sorted(subsets.items()))

AUDIT_ROWS = []
MANIFEST_LANGS = {}

def _add_audit(lang, split_or_budget, path, df, num_labels):
    counts = df["label"].value_counts().reindex(range(num_labels), fill_value=0)
    shares = counts / max(len(df), 1)
    AUDIT_ROWS.append({
        "language": lang,
        "party": str(split_or_budget),
        "file": str(Path(path).relative_to(PROCESSED_DIR)),
        "rows": int(len(df)),
        "label_0": int(counts.get(0, 0)),
        "label_1": int(counts.get(1, 0)),
        "label_2": int(counts.get(2, 0)) if num_labels == 3 else None,
        "min_class_share": float(shares.min()),
        "max_class_share": float(shares.max()),
    })

def prepare_language(lang, dataset_name, train_raw, valid_raw, test_raw, budgets, num_labels):
    print("=" * 70)
    print(f"Preparing {lang} ({dataset_name}) budgets={budgets} labels={num_labels}")
    assert list(train_raw.columns) == ["premise", "hypothesis", "label"]
    assert not train_raw.isna().any().any()
    assert set(train_raw["label"].unique()).issubset(set(range(num_labels)))
    assert set(valid_raw["label"].unique()).issubset(set(range(num_labels)))
    if test_raw is not None:
        assert set(test_raw["label"].unique()).issubset(set(range(num_labels)))

    # Split overlap checks on the original text/label columns.
    cols = ["premise", "hypothesis", "label"]
    overlaps = {}
    pairs = [("train", train_raw, "valid", valid_raw)]
    if test_raw is not None:
        pairs += [("train", train_raw, "test", test_raw), ("valid", valid_raw, "test", test_raw)]
    for name_a, df_a, name_b, df_b in pairs:
        n_overlap = len(pd.merge(df_a[cols], df_b[cols], on=cols, how="inner"))
        overlaps[f"{name_a}_{name_b}"] = int(n_overlap)
        assert n_overlap == 0, f"{lang}: {name_a}/{name_b} overlap = {n_overlap}"

    # Validation: deduplicate identical (premise, hypothesis, label) rows.
    valid_before = len(valid_raw)
    valid_df = valid_raw.drop_duplicates(subset=cols).reset_index(drop=True)
    removed = int(valid_before - len(valid_df))
    print(f"  valid rows: {valid_before} -> {len(valid_df)} (removed {removed} duplicate rows)")

    frames = {"train": train_raw.copy().reset_index(drop=True),
              "valid": valid_df.copy(),
              "test": test_raw.copy().reset_index(drop=True) if test_raw is not None else None}
    for split_name, df in frames.items():
        if df is None:
            continue
        df["label"] = df["label"].astype(int)
        df["language"] = lang
        df["split"] = split_name
        df["sample_id"] = df.index.astype(int)
        df["dataset"] = dataset_name

    train_df = frames["train"]
    valid_df = frames["valid"]
    test_df = frames["test"]

    subsets = create_nested_subsets(train_df, budgets, seed=SUBSAMPLE_SEED)
    out_dir = PROCESSED_DIR / lang
    out_dir.mkdir(parents=True, exist_ok=True)

    # Class-balance and nesting checks before writing.
    prev_ids = None
    for budget in budgets:  # ascending
        sub = subsets[budget]
        assert len(sub) == budget, (lang, budget, len(sub))
        counts = sub["label"].value_counts().reindex(range(num_labels), fill_value=0)
        max_dev = float((counts / budget - 1.0 / num_labels).abs().max())
        assert max_dev <= 0.03, (lang, budget, counts.to_dict(), max_dev)
        if prev_ids is not None:
            assert set(prev_ids).issubset(set(sub["sample_id"])), (lang, budget, "not nested")
        prev_ids = set(sub["sample_id"])
    print("  nested subset sizes:", {b: len(subsets[b]) for b in budgets})
    for b in budgets:
        print(f"    budget {b}: labels {subsets[b]['label'].value_counts().sort_index().to_dict()}")

    # Save + reload verification.
    for budget in budgets:
        p = out_dir / f"train_{budget}.parquet"
        subsets[budget].to_parquet(p, index=False)
        reloaded = pd.read_parquet(p)
        assert len(reloaded) == budget, (p, len(reloaded))
        assert reloaded["sample_id"].is_unique
        _add_audit(lang, f"train_{budget}", p, reloaded, num_labels)

    p = out_dir / "valid.parquet"
    valid_df.to_parquet(p, index=False)
    _add_audit(lang, "valid", p, valid_df, num_labels)
    if test_df is not None:
        p = out_dir / "test.parquet"
        test_df.to_parquet(p, index=False)
        _add_audit(lang, "test", p, test_df, num_labels)

    manifest_entry = {
        "dataset": dataset_name,
        "task": "3-way NLI" if num_labels == 3 else "2-way RTE",
        "num_labels": num_labels,
        "budgets": budgets,
        "train_pool_rows": int(len(train_df)),
        "valid_rows": int(len(valid_df)),
        "test_rows": int(len(test_df)) if test_df is not None else None,
        "has_test": test_df is not None,
        "valid_duplicates_removed": removed,
        "split_overlap": overlaps,
        "train_duplicates_in_pool": int(train_raw.duplicated(subset=cols).sum()),
    }
    MANIFEST_LANGS[lang] = manifest_entry
    print("  saved to", out_dir)
    return manifest_entry
'''

DATA_PREP_RUN = r'''
# ================================
# Build all four languages
# ================================
t0 = time.time()

# Urdu: XNLI 3-way
ur_train = load_xnli_ur("train")
ur_valid = load_xnli_ur("validation")
ur_test = load_xnli_ur("test")
print("UR raw:", ur_train.shape, ur_valid.shape, ur_test.shape)
prepare_language("ur", "XNLI", ur_train, ur_valid, ur_test, BUDGETS_3WAY, 3)

# Bengali and Tamil: IndicXNLI 3-way
for lang in ["bn", "ta"]:
    tr = load_indicxnli(lang, "train")
    va = load_indicxnli(lang, "dev")
    te = load_indicxnli(lang, "test")
    print(f"{lang.upper()} raw:", tr.shape, va.shape, te.shape)
    prepare_language(lang, "IndicXNLI", tr, va, te, BUDGETS_3WAY, 3)

# Hungarian: HuRTE 2-way (train + official val only; test is unlabeled)
hu_train = load_hurte("train")
hu_valid = load_hurte("val")
print("HU raw:", hu_train.shape, hu_valid.shape)
prepare_language("hu", "HuRTE", hu_train, hu_valid, None, BUDGETS_HU, 2)

print(f"\nAll languages prepared in {time.time() - t0:.1f}s")
'''

DATA_PREP_MANIFEST = r'''
# ================================
# Write manifest + audit and final structural checks
# ================================
manifest = {
    "phase": "phase3",
    "seed": SUBSAMPLE_SEED,
    "sampling": "Nested StratifiedShuffleSplit on label (largest budget first)",
    "source": "Same sampling protocol as notebook 02 (Hindi/Telugu)",
    "max_length": {"ur": 128, "bn": 128, "ta": 128, "hu": 256},
    "languages": MANIFEST_LANGS,
}
with open(PROCESSED_DIR / "manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

audit_df = pd.DataFrame(AUDIT_ROWS)
audit_df.to_csv(PROCESSED_DIR / "audit.csv", index=False)

# Final check: reload every file and verify counts + label range.
expected = {
    "ur": (BUDGETS_3WAY, True, 3),
    "bn": (BUDGETS_3WAY, True, 3),
    "ta": (BUDGETS_3WAY, True, 3),
    "hu": (BUDGETS_HU, False, 2),
}
for lang, (budgets, has_test, n_labels) in expected.items():
    d = PROCESSED_DIR / lang
    for b in budgets:
        df = pd.read_parquet(d / f"train_{b}.parquet")
        assert len(df) == b and set(df["label"]).issubset(set(range(n_labels)))
    v = pd.read_parquet(d / "valid.parquet")
    assert len(v) > 0 and set(v["label"]).issubset(set(range(n_labels)))
    assert (d / "test.parquet").is_file() == has_test
    if has_test:
        t = pd.read_parquet(d / "test.parquet")
        assert len(t) > 0 and set(t["label"]).issubset(set(range(n_labels)))
    print(f"{lang}: OK ({len(budgets)} budgets, valid={len(v)}, test={'yes' if has_test else 'no'})")

print("\nManifest summary:")
print(json.dumps(manifest["languages"], indent=2))
print("\naudit.csv:")
display(audit_df)
print("\nPhase 3 data prep ready. Save Version -> Save & Run All (Commit).")
'''


# ---------------------------------------------------------------------------
# Shared training code blocks
# ---------------------------------------------------------------------------

INSTALL_CELL = r'''
# ================================
# Environment (same installs as notebook 05 / phase 2)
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
    assert {"premise", "hypothesis", "label"}.issubset(train_df.columns)
    assert set(train_df["label"].astype(int)).issubset(set(range(NUM_LABELS)))
    assert set(valid_df["label"].astype(int)).issubset(set(range(NUM_LABELS)))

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
    ).to(DEVICE)

def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
'''

SAVE_ADAPTER = r'''
def save_adapter_and_classifier(model, save_dir):
    # Explicit classifier head save (same as notebook 05 / phase 2).
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    classifier_state = {
        k: v.cpu() for k, v in model.named_parameters() if "classifier" in k
    }
    assert len(classifier_state) > 0, "no classifier parameters found to save"
    torch.save(classifier_state, os.path.join(save_dir, "classifier_head.pt"))
    with open(os.path.join(save_dir, "adapter_info.json"), "w") as f:
        json.dump({"save_format": "peft_adapter_plus_classifier"}, f)

def load_evaluated_model(adapter_path):
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    ).to(DEVICE)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    classifier_path = os.path.join(adapter_path, "classifier_head.pt")
    assert os.path.exists(classifier_path), f"missing classifier head: {classifier_path}"
    classifier_state = torch.load(classifier_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(classifier_state, strict=False)
    model.eval()
    return model
'''

TRAIN_TEMPLATE_MD = r'''
# Phase 3 — __TITLE__ sweep

__DESCRIPTION__

Protocol matches notebook 05 / phase 2:
- Backbone: `xlm-roberta-base`, sequence classification with `NUM_LABELS=__NUM_LABELS__`
  labels and classifier head trainable.
- Methods: LoRA (r=8, alpha=16), DoRA (`use_dora=True`), IA³; same configs as phase 2.
- Chosen LRs from notebook 04: LoRA 1e-4, DoRA 1e-4, IA³ 5e-3.
- Budgets: __BUDGETS_TEXT__; epochs 10 for budget < 1,000, 5 for 1,000–2,000,
  3 for 20,000; batch 32; max_length __MAX_LENGTH__; one T4.
- Seeds: 42, 123, 456.

Inputs attached to this Kaggle notebook:
- notebook output `venkatkolluu/phase3-00-data-prep`
- notebook output `venkatkolluu/04-hyperparameter-search` (optional; LRs are
  also embedded and asserted if the file is present)

Outputs in `/kaggle/working`:
- `__PREFIX___validation_results.csv` (__TOTAL_RUNS__ rows)
__TEST_OUTPUT_MD__
- `__PREFIX___adapters/` (adapter + `classifier_head.pt` per run)
- `__ENV_FILE__`
'''

TRAIN_CONFIG = r'''
# ================================
# Configuration
# ================================
import os, shutil, time, math, json, gc
from contextlib import nullcontext
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, IA3Config, TaskType, get_peft_model, PeftModel
from datasets import Dataset
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

MODEL_NAME = "xlm-roberta-base"
NUM_LABELS = __NUM_LABELS__
MAX_LENGTH = __MAX_LENGTH__
BATCH_SIZE = 32
LANGUAGE = "__LANG__"
LANGUAGES = [LANGUAGE]
BUDGETS = __BUDGETS__
SEEDS = [42, 123, 456]
METHODS = ["lora", "dora", "ia3"]
HAS_TEST = __HAS_TEST__
DATA_ROOT = "/kaggle/input/notebooks/venkatkolluu/phase3-00-data-prep/data/processed"
CHOSEN_LRS_JSON = "/kaggle/input/notebooks/venkatkolluu/04-hyperparameter-search/chosen_lrs.json"

VALIDATION_CSV = "/kaggle/working/__PREFIX___validation_results.csv"
TEST_CSV = "/kaggle/working/__PREFIX___test_results.csv"
RESULTS_JSONL = "/kaggle/working/__PREFIX___validation_results.jsonl"
ADAPTERS_ROOT = "/kaggle/working/__PREFIX___adapters"

# Keep False to resume in the same Kaggle session. Set True only for a clean rerun.
FRESH_START = False

if FRESH_START:
    for path in [RESULTS_JSONL, VALIDATION_CSV, TEST_CSV]:
        if os.path.exists(path):
            os.remove(path)
    if os.path.isdir(ADAPTERS_ROOT):
        shutil.rmtree(ADAPTERS_ROOT)
os.makedirs(ADAPTERS_ROOT, exist_ok=True)

TOTAL_RUNS = len(METHODS) * len(BUDGETS) * len(SEEDS)
assert TOTAL_RUNS == __TOTAL_RUNS__, TOTAL_RUNS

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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_CUDA = DEVICE.type == "cuda"
print("Device:", DEVICE, "| AMP/fp16 on CUDA:", USE_CUDA)

def amp_context():
    if USE_CUDA:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("Language:", LANGUAGE, "| num_labels:", NUM_LABELS, "| max_length:", MAX_LENGTH)
print("Budget -> epochs:", {b: get_epochs_for_budget(b) for b in BUDGETS})
print("Expected validation runs:", TOTAL_RUNS)
print("Expected test runs:", TOTAL_RUNS if HAS_TEST else 0)
'''

DATA_CHECK_CELL = r'''
# ================================
# Data integrity checks before any training
# ================================
for b in BUDGETS:
    tr = pd.read_parquet(f"{DATA_ROOT}/{LANGUAGE}/train_{b}.parquet")
    va = pd.read_parquet(f"{DATA_ROOT}/{LANGUAGE}/valid.parquet")
    assert len(tr) == b, (b, len(tr))
    assert len(va) > 0
    assert list(tr.columns[:3]) == ["premise", "hypothesis", "label"], tr.columns.tolist()
    assert tr["label"].nunique() <= NUM_LABELS and va["label"].nunique() <= NUM_LABELS
    assert tr[["premise", "hypothesis"]].notna().all().all()
    assert va[["premise", "hypothesis"]].notna().all().all()
    assert va.duplicated(subset=["premise", "hypothesis", "label"]).sum() == 0, "duplicate validation rows"
    print(f"budget {b}: train={len(tr)} labels={tr['label'].value_counts().sort_index().to_dict()} | valid={len(va)}")
if HAS_TEST:
    te = pd.read_parquet(f"{DATA_ROOT}/{LANGUAGE}/test.parquet")
    assert len(te) > 0 and set(te["label"]).issubset(set(range(NUM_LABELS)))
    print(f"test: {len(te)} labels={te['label'].value_counts().sort_index().to_dict()}")
else:
    te_path = f"{DATA_ROOT}/{LANGUAGE}/test.parquet"
    assert not os.path.exists(te_path), f"unexpected test file: {te_path}"
    print("No test split (official HuRTE test labels are withheld); validation-only case study.")
'''

TRAIN_MODELS_AND_SMOKE = r'''
# ================================
# Data loading + model builders (same as notebook 05 / phase 2)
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

def evaluate_on_loader(model, loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with amp_context():
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"]
                )
            preds.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())
            trues.extend(batch["labels"].cpu().numpy())
    return accuracy_score(trues, preds), f1_score(trues, preds, average="macro")

# Structural + one-batch forward/backward checks before the long loop.
print("== Preflight structural checks ==")
for method in METHODS:
    probe = build_model(method)
    names = [n for n, p in probe.named_parameters() if p.requires_grad]
    assert any("classifier" in n for n in names), f"classifier frozen for {method}"
    cls_mods = [m for n, m in probe.named_modules() if n.endswith("classifier")]
    assert cls_mods, f"no classifier module found for {method}"
    head = cls_mods[-1]
    if hasattr(head, "out_features"):
        head_out = head.out_features
    else:
        out_dims = [m.out_features for m in head.modules() if hasattr(m, "out_features")]
        assert out_dims, f"no classifier output layer found for {method}"
        head_out = out_dims[-1]
    assert head_out == NUM_LABELS, (method, head_out, NUM_LABELS)
    print(f"{method}: trainable params = {count_trainable_params(probe)}")
    del probe
    if USE_CUDA:
        torch.cuda.empty_cache()

print("== Preflight one-batch forward/backward ==")
smoke_loader, _ = build_loaders(LANGUAGE, min(BUDGETS))
smoke_batch = next(iter(smoke_loader))
print("smoke batch shapes:", {k: tuple(v.shape) for k, v in smoke_batch.items()})
for method in METHODS:
    probe = build_model(method)
    probe.train()
    batch_dev = {k: v.to(DEVICE) for k, v in smoke_batch.items()}
    with amp_context():
        outputs = probe(**batch_dev)
        loss = outputs.loss
    assert outputs.logits.shape == (len(batch_dev["labels"]), NUM_LABELS), outputs.logits.shape
    assert torch.isfinite(loss).item(), f"non-finite loss for {method}"
    if USE_CUDA and method == "lora":
        # Actual scaled backward on GPU to test the training path end to end.
        scaler = torch.amp.GradScaler("cuda")
        scaler.scale(loss).backward()
        assert all(torch.isfinite(p.grad).all() for p in probe.parameters() if p.grad is not None)
    else:
        loss.backward()
    print(f"{method}: smoke loss={float(loss.item()):.4f}, logits={tuple(outputs.logits.shape)} OK")
    del probe, outputs, loss
    if USE_CUDA:
        torch.cuda.empty_cache()
print("Preflight checks passed")
'''

TRAIN_FN = r'''
# ================================
# Train + evaluate one configuration (same protocol as notebook 05 / phase 2)
# ================================
RELOAD_CHECK = {"done": False}

def train_and_evaluate(method, language, budget, seed):
    epochs = get_epochs_for_budget(budget)
    torch.manual_seed(seed)
    if USE_CUDA:
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    train_loader, valid_loader = build_loaders(language, budget)
    model = build_model(method)
    lr = CHOSEN_LRS[method]
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    scaler = torch.amp.GradScaler("cuda") if USE_CUDA else None
    trainable_params = count_trainable_params(model)

    model.train()
    start = time.perf_counter()
    for epoch in range(epochs):
        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad()
            with amp_context():
                outputs = model(**batch)
                loss = outputs.loss
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
    train_time = time.perf_counter() - start

    # Peak memory (same dry-run method as notebook 05)
    peak_memory_gb = 0.0
    if USE_CUDA:
        torch.cuda.reset_peak_memory_stats()
        model.train()
        with torch.no_grad():
            batch = next(iter(train_loader))
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            with amp_context():
                _ = model(**batch)
        peak_memory_gb = torch.cuda.max_memory_allocated() / 1024**3

    accuracy, macro_f1 = evaluate_on_loader(model, valid_loader)

    save_dir = adapter_save_path(method, language, budget, seed)
    save_adapter_and_classifier(model, save_dir)
    del model
    if USE_CUDA:
        torch.cuda.empty_cache()

    # Verify the saved adapter + classifier reloads to the same predictions once.
    if not RELOAD_CHECK["done"]:
        reloaded = load_evaluated_model(save_dir)
        r_acc, r_f1 = evaluate_on_loader(reloaded, valid_loader)
        assert abs(r_acc - accuracy) < 1e-4 and abs(r_f1 - macro_f1) < 1e-4, (
            f"reload mismatch: {(r_acc, r_f1)} vs {(accuracy, macro_f1)}"
        )
        print(f"   Reload check passed: acc={r_acc:.4f}, f1={r_f1:.4f}")
        del reloaded
        if USE_CUDA:
            torch.cuda.empty_cache()
        RELOAD_CHECK["done"] = True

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

TRAIN_LOOP = r'''
# ================================
# Resumable training loop (__TOTAL_RUNS__ runs)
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
    for budget in BUDGETS:
        for seed in SEEDS:
            current += 1
            key = (method, LANGUAGE, budget, seed)
            if key in completed:
                print(f"[{current}/{TOTAL_RUNS}] SKIP {method} | {LANGUAGE} | budget={budget} | seed={seed}")
                continue
            print(f"\n[{current}/{TOTAL_RUNS}] RUN {method} | {LANGUAGE} | budget={budget} | seed={seed}")
            try:
                result = train_and_evaluate(method, LANGUAGE, budget, seed)
                print(f"  Acc: {result['accuracy']:.4f}  F1: {result['macro_f1']:.4f}  Time: {result['training_time_sec']:.1f}s")
                with open(RESULTS_JSONL, "a") as f:
                    f.write(json.dumps(result) + "\n")
            except Exception as e:
                print(f"  ERROR: {e}")
                with open(RESULTS_JSONL, "a") as f:
                    f.write(json.dumps({
                        "method": method, "language": LANGUAGE,
                        "budget": budget, "seed": seed, "error": str(e)
                    }) + "\n")

print(f"\nTraining loop attempted all {TOTAL_RUNS} configurations.")
'''

TRAIN_AGGREGATE = r'''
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
collapsed = successful[successful["accuracy"].round(4) == 0.3333] if NUM_LABELS == 3 else successful[successful["accuracy"].round(4) == 0.5]
print(f"Runs stuck at chance: {len(collapsed)} / {len(successful)}")
if len(collapsed) > 0:
    print(collapsed[["method", "language", "budget", "seed"]].to_string(index=False))
if len(successful) > 0:
    display(successful.groupby(["method", "budget"])["macro_f1"].mean().unstack())
'''

TEST_EVAL_CELL = r'''
# ================================
# Held-out test evaluation (same as notebook 07 / phase 2)
# ================================
TEST_LOADERS = {}

def build_test_loader(language):
    if language in TEST_LOADERS:
        return TEST_LOADERS[language]
    test_df = pd.read_parquet(f"{DATA_ROOT}/{language}/test.parquet")
    assert len(test_df) > 0
    assert set(test_df["label"].astype(int)).issubset(set(range(NUM_LABELS)))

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
        acc, f1 = evaluate_on_loader(model, build_test_loader(lang))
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
        if USE_CUDA:
            torch.cuda.empty_cache()
'''

FINAL_CHECK = r'''
# ================================
# Final checks
# ================================
val = pd.read_csv(VALIDATION_CSV)
expected_keys = {
    (m, LANGUAGE, int(b), int(s))
    for m in METHODS for b in BUDGETS for s in SEEDS
}

def _keys(df):
    return {
        (str(r["method"]), str(r["language"]), int(r["budget"]), int(r["seed"]))
        for _, r in df.iterrows()
    }

val_keys = _keys(val)
assert len(val) == TOTAL_RUNS, f"Expected {TOTAL_RUNS} validation rows, got {len(val)}"
assert val_keys == expected_keys, "validation keys mismatch"
for _, r in val.iterrows():
    assert math.isclose(float(r["lr"]), CHOSEN_LRS[str(r["method"])], rel_tol=1e-9, abs_tol=1e-12)
    assert int(r["epochs"]) == get_epochs_for_budget(int(r["budget"]))
    assert 0.0 <= float(r["accuracy"]) <= 1.0 and 0.0 <= float(r["macro_f1"]) <= 1.0
print(f"Validation rows: {len(val)}/{TOTAL_RUNS} OK")
if HAS_TEST:
    test = pd.read_csv(TEST_CSV)
    test_keys = _keys(test)
    assert len(test) == TOTAL_RUNS, f"Expected {TOTAL_RUNS} test rows, got {len(test)}"
    assert test_keys == expected_keys, "test keys mismatch"
    test_cols = ["test_accuracy", "test_macro_f1"]
    for c in test_cols:
        assert test[c].between(0.0, 1.0).all(), c
    print(f"Test rows: {len(test)}/{TOTAL_RUNS} OK")
print(f"__LABEL__ ready: {len(val)} validation and {len(test) if HAS_TEST else 0} test runs complete.")
'''


def make_training_cells(
    lang, title, prefix, num_labels, max_length, budgets, has_test,
    description, test_output_md
):
    total_runs = 3 * len(budgets) * 3
    env_file = f"{prefix}_environment.json"
    budgets_text = ", ".join(f"{b:,}" for b in budgets)
    md = (
        TRAIN_TEMPLATE_MD
        .replace("__TITLE__", title)
        .replace("__DESCRIPTION__", description)
        .replace("__NUM_LABELS__", str(num_labels))
        .replace("__BUDGETS_TEXT__", budgets_text)
        .replace("__MAX_LENGTH__", str(max_length))
        .replace("__PREFIX__", prefix)
        .replace("__TOTAL_RUNS__", str(total_runs))
        .replace("__TEST_OUTPUT_MD__", test_output_md)
        .replace("__ENV_FILE__", env_file)
    )
    install = (
        INSTALL_CELL
        .replace("__PHASE__", f"phase3_{lang}")
        .replace("__ENV_FILE__", env_file)
    )
    config = (
        TRAIN_CONFIG
        .replace("__NUM_LABELS__", str(num_labels))
        .replace("__MAX_LENGTH__", str(max_length))
        .replace("__LANG__", lang)
        .replace("__BUDGETS__", repr(budgets))
        .replace("__HAS_TEST__", str(has_test))
        .replace("__PREFIX__", prefix)
        .replace("__TOTAL_RUNS__", str(total_runs))
    )
    models = TRAIN_MODELS_AND_SMOKE.replace("__BUILD_LOADERS__", BUILD_LOADERS.strip("\n"))
    models = models.replace("__SAVE_ADAPTER__", SAVE_ADAPTER.strip("\n"))
    loop = TRAIN_LOOP.replace("__TOTAL_RUNS__", str(total_runs))
    final = FINAL_CHECK.replace("__LABEL__", f"Phase 3 {lang.upper()}")
    cells = [
        ("md", md),
        ("code", install),
        ("code", config),
        ("code", DATA_CHECK_CELL),
        ("code", models),
        ("code", TRAIN_FN),
        ("code", loop),
        ("code", TRAIN_AGGREGATE),
    ]
    if has_test:
        cells.append(("code", TEST_EVAL_CELL))
    cells.append(("code", final))
    return cells


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 00 — data prep
    build(
        [
            ("md", DATA_PREP_MD),
            ("code", DATA_PREP_META),
            ("code", DATA_PREP_LOADERS),
            ("code", DATA_PREP_PROCESS),
            ("code", DATA_PREP_RUN),
            ("code", DATA_PREP_MANIFEST),
        ],
        OUT_DIR / "00-data-prep.ipynb",
    )

    # 01 — Urdu
    build(
        make_training_cells(
            lang="ur",
            title="Urdu (XNLI, Perso-Arabic script)",
            prefix="ur",
            num_labels=3,
            max_length=128,
            budgets=[50, 100, 500, 1000, 2000, 20000],
            has_test=True,
            description=(
                "Script-controlled pair with Hindi (same language family, different "
                "script). Urdu is low-fertility in XLM-R (1.34 subwords/word), so this "
                "test asks whether method rankings change with script independent of "
                "fragmentation.\n\n"
                "**54 validation runs + 54 held-out test runs** (3 methods x 6 budgets x 3 seeds)."
            ),
            test_output_md="- `ur_test_results.csv` (54 rows)\n",
        ),
        OUT_DIR / "01-urdu-sweep.ipynb",
    )

    # 02 — Bengali
    build(
        make_training_cells(
            lang="bn",
            title="Bengali (IndicXNLI, Bengali script)",
            prefix="bn",
            num_labels=3,
            max_length=128,
            budgets=[50, 100, 500, 1000, 2000, 20000],
            has_test=True,
            description=(
                "Bengali is in IndicXNLI and has high XLM-R fragmentation "
                "(2.07 subwords/word, between Hindi and Telugu). The prediction under "
                "the fragmentation hypothesis is a later crossover than Hindi.\n\n"
                "**54 validation runs + 54 held-out test runs** (3 methods x 6 budgets x 3 seeds)."
            ),
            test_output_md="- `bn_test_results.csv` (54 rows)\n",
        ),
        OUT_DIR / "02-bengali-sweep.ipynb",
    )

    # 03 — Tamil
    build(
        make_training_cells(
            lang="ta",
            title="Tamil (IndicXNLI, Tamil script)",
            prefix="ta",
            num_labels=3,
            max_length=128,
            budgets=[50, 100, 500, 1000, 2000, 20000],
            has_test=True,
            description=(
                "Tamil is Dravidian with a highly fragmented Tamil script "
                "(2.36 subwords/word, essentially tied with Telugu 2.33). "
                "Validation is deduplicated in data prep (3,238 -> 2,490 rows).\n\n"
                "**54 validation runs + 54 held-out test runs** (3 methods x 6 budgets x 3 seeds)."
            ),
            test_output_md="- `ta_test_results.csv` (54 rows)\n",
        ),
        OUT_DIR / "03-tamil-sweep.ipynb",
    )

    # 04 — Hungarian (HuRTE)
    build(
        make_training_cells(
            lang="hu",
            title="Hungarian (HuRTE, 2-way case study)",
            prefix="hu",
            num_labels=2,
            max_length=256,
            budgets=[50, 100, 500, 1000, 2000],
            has_test=False,
            description=(
                "Out-of-family, agglutinative, Latin-script case study on HuRTE "
                "(2-way RTE). **45 validation runs** (3 methods x 5 budgets x 3 seeds); "
                "no held-out test because the official HuRTE test split has no labels. "
                "Uses max_length=256 because 21.8% of HuRTE pairs exceed 128 tokens "
                "(0.84% still exceed 256). The task is 2-way, so it is reported "
                "separately and not merged into the 3-way Indic grid."
            ),
            test_output_md="- (no test CSV: HuRTE test split is unlabeled)\n",
        ),
        OUT_DIR / "04-hungarian-hurte.ipynb",
    )


if __name__ == "__main__":
    main()
