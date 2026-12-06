# SnapChef AI
### Multimodal Agentic Generative AI Recipe Assistant

SnapChef AI turns food photographs into context-informed recipe suggestions using multimodal LLMs, hybrid retrieval-augmented generation (RAG), and a bounded LangGraph workflow. It distinguishes observed and inferred ingredients, retrieves related recipes, and exposes uncertainty rather than claiming exact reconstruction.

![System architecture](assets/system_architecture.png)

## Architecture
- OpenAI GPT-4.1-mini: structured image observations and recipe generation.
- MiniLM embeddings and FAISS: dense semantic retrieval on CPU.
- BM25 and reciprocal rank fusion: complementary lexical retrieval.
- Cross-encoder and ingredient-aware reranking: relevance refinement.
- LangGraph: evidence assessment, conditional query reformulation, bounded retry and validation.
- Streamlit: photo upload, recipes, source IDs, assumptions and execution trace.

## Research and evaluation
The pilot used ten images and compared five retrieval configurations and three generation configurations. The ingredient-aware hybrid method achieved the strongest aggregate retrieval and lexical generation results in this pilot. Advanced RAG improved lexical F1 on seven of ten images relative to the baseline. Additional retrieval and generation incurred latency and token costs.

![Retrieval ablation](assets/snapchef_retrieval_evaluation.png)

![Generation evaluation](assets/snapchef_generation_evaluation.png)

These are in-corpus reconstruction experiments, not unseen-recipe generalization. Lexical overlap is a proxy, not verified ingredient accuracy; source membership does not prove factual grounding. The pilot is small and not statistically conclusive.

## Run locally
Use Python 3.11 or a compatible environment. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_app.txt jupyter matplotlib tqdm
cp .env.example .env
```
Edit `.env` locally with your own OpenAI API key. API calls may incur charges. Never commit the key.

Obtain the [recipe dataset from Kaggle](https://www.kaggle.com/pes12017000148/food-ingredients-and-recipe-dataset-with-images) independently and review its terms. Extract the CSV and Food Images folder into `data/raw/`. Run notebook 01 to create the processed JSONL and notebook 03 to build the FAISS index and mapping. For the full research workflow run notebooks 01–08 in order from the repository root, restarting kernels where instructed. Notebook 03 also uses saved Phase 2 observations for its retrieval example, so run 02 first for the complete notebook execution. Model weights download on first use.

```bash
python -m streamlit run app.py
```
Open http://localhost:8501. Local application generation was demonstrated; public deployment and raw-ingredient mode have not been independently validated. Uploaded images are sent to OpenAI; responses are cached locally. Use only images you have permission to process. Generated recipes are suggestions; verify ingredients, allergies and cooking safety independently.

## Notebook roadmap
| Phase | Focus |
|---|---|
| 01 | Data preprocessing and EDA |
| 02 | Multimodal understanding and baseline |
| 03 | Embeddings and FAISS |
| 04 | Dense RAG generation |
| 05 | Hybrid retrieval and reranking |
| 06 | Evaluation and ablation |
| 07 | Agentic RAG with LangGraph |
| 08 | Streamlit launch |

## Data and reproducibility
Dataset, generated indexes, model weights, cached API responses and credentials are excluded. Notebook outputs are cleared for publication; the evaluation charts preserve the original pilot outputs. Dependency versions are not locked and results may vary across model versions and runs. Dataset redistribution permissions have not been verified; no dataset license is granted by this repository.
