# Offer database and retrieval

## Storage and updates

The web process loads var/index/index.npz and refreshes it when the index
holder detects a replacement. Raw documents live in var/store/offers.jsonl.
FastEmbed caches its ONNX model under var/models_cache. Embeddings are computed
locally. Selected profile information and ad excerpts go to OpenRouter for rating.

~~~sh
uv run python -m offer_server.update --seed data/offers_sample_justjoin.json data/offers_sample_rocketjobs.json
~~~

For authorized hourly updates, install the service and timer in deploy and set
OFFER_UPDATE_WRITTEN_CONSENT=yes only after receiving written consent. Check
journalctl -u offer-update for progress. The updater cleans ads, splits long
descriptions into chunks and reuses vectors for unchanged chunks by content hash.
The index and running application must use the same embedding model.

| Setting | Default |
|---|---|
| OFFERS_INDEX_DIR | var/index |
| OFFERS_STORE_DIR | var/store |
| OFFERS_MODEL_CACHE | var/models_cache |
| OFFERS_MODEL | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 |
| OFFER_UPDATE_WRITTEN_CONSENT | no |

The default multilingual model reads about 128 tokens per chunk. Longer
contexts trade memory and indexing time for coverage. Rebuild the index and
restart the web app after changing models.

## Retrieval and evaluation

The ranking combines chunk similarity (60%), title overlap (20%), skill overlap
(10%) and location (10%). Preference conflicts halve the score per conflict.
Experience and seniority filters can exclude an offer before model review.
A missing salary or hybrid policy cannot establish that the job meets a request.

The search button retrieves up to 40 candidates. LangGraph can request one
revised retrieval. The reviewer sees batches of eight with up to 1,200 characters
of requirements per ad. Python maps local references to the current batch.
Final scores weight model fit at 80% and retrieval score at 20%.
The chat tools can separately search up to 100 offers, browse with filters,
inspect a single ad and compare it with a profile.

For the reproducible course evaluation, tests/evaluate_search.py builds eight
synthetic ads using a local hashing embedder. Results measure this fixture,
not production recall across changing job boards.
