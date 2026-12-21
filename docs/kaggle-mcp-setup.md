# Kaggle MCP setup (for this repository)

## What was checked

- Your opencode config already has the Kaggle MCP server registered as a remote
  server at `https://www.kaggle.com/mcp` (OAuth flow).
- This machine already has a Kaggle token in `~/.kaggle/access_token` (starts with
  `KGAT`) and the Kaggle CLI (`kaggle` 2.2.5) works with it.
- The Kaggle MCP endpoint answers `tools/list` with **76 tools**, including
  `search_notebooks`, `get_notebook_info`, `list_notebook_files`,
  `download_notebook_output`, `create_notebook_session`, `save_notebook`,
  `download_dataset`, and `download_notebook_output_zip`.

Answer to "is it possible to connect Kaggle here as MCP?": **yes.** It is now set
up for this project.

## Files added

| File | Purpose |
|---|---|
| `.agents/mcp.json` | Project-scope MCP config that Freebuff CLI reads. It starts a `stdio` server named `kaggle`. Gitignored (`/.agents/`), so it is local only. |
| `scripts/kaggle_mcp_bridge.py` | Small stdio <-> HTTP bridge. It reads JSON-RPC lines from stdin, forwards them to `https://www.kaggle.com/mcp` with `Authorization: Bearer <token>`, and writes the reply back to stdout. It reads the token from `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`, so no secret is stored in the repo. |
| `scripts/kaggle_mcp_call.py` | Command-line helper to call one Kaggle MCP tool without an agent session. |

I first tried the `npx mcp-remote` bridge, but its proxied calls came back as
`Unauthenticated` / `Permission 'kernels.get' was denied`. The direct Python
bridge works: it returned the metadata of `venkatkolluu/05-full-experiment-sweep`
(private notebook, T4, version 12).

## How to use

1. **Freebuff CLI**: restart the agent in this repo. It reads
   `.agents/mcp.json` (you may be asked to trust the `.agents` directory). Then
   the Kaggle tools are available as `kaggle__<tool>`.
2. **Freebuff Desktop**: Desktop does not read the project `.agents` file. Add the
   same entry under Settings -> MCP -> Add server, or copy `mcpServers` into
   `~/.agents/mcp.json`. Use the absolute path printed in `.agents/mcp.json`.
3. **Without an agent session (CLI helper)**:

```bash
python3 scripts/kaggle_mcp_call.py get_notebook_info \
  '{"request":{"userName":"venkatkolluu","kernelSlug":"05-full-experiment-sweep","hasVersionLabel":false}}'

python3 scripts/kaggle_mcp_call.py list_notebook_files \
  '{"request":{"userName":"venkatkolluu","kernelSlug":"05-full-experiment-sweep","pageSize":50}}'
```

## Notebooks of this project found on Kaggle (user `venkatkolluu`)

`00-environment-setup`, `01-dataset-validation`, `02-data-preprocessingv2`,
`03-experimental-infrastructure-validation`, `04-hyperparameter-search`,
`05-full-experiment-sweep`, `06-results-analysis`,
`07-held-out-test-set-evaluation`, `08-hybrid-formal`, `08-hybrid-ia3-lora`,
`09-hybrid-test-set-evaluation`.

Notes:

- `10-final-comparison` is not on Kaggle (it lives only in `notebooks/`).
- These notebooks are **private** right now (`is_private: true`). The Kaggle
  MCP tool list has no notebook-visibility update tool, so changing this needs
  the Kaggle web UI (or a deliberate new push/version). Until then, the exported
  copies in `notebooks/` are linked from README and the paper as the run archive.
- To download a notebook's processed data files (for example the exact budgeted
  parquet subsets from `02-data-preprocessingv2`), use the Kaggle CLI
  `kaggle kernels output venkatkolluu/02-data-preprocessingv2 -p <dir>` or the
  MCP `download_notebook_output` tool. The Phase 1 collapse audit used these
  files to verify the reconstructed subsets exactly.
- `kaggle kernels pull` downloads notebook source **without cell outputs**.
  The saved outputs (CSVs, plots, and the trained adapters under `adapters/` and
  `adapters-hybrid/`) are the notebook output files. List them with
  `list_notebook_files` / `kaggle kernels files`, and get a single file with the
  MCP tool `download_notebook_output` (or the whole zip with
  `download_notebook_output_zip`).
- The MCP `get_notebook_info` for `05-full-experiment-sweep` shows
  `current_version_number: 12` and last run `2026-12-18`.
