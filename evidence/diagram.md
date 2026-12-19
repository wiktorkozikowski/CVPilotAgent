# Trust boundaries

~~~mermaid
flowchart TD
  U["User and untrusted CV or query"] --> A["Python web API / session and origin checks"]
  A --> P["Pillow or separate PDFium process / 4 MiB / up to 3 pages"]
  P --> V["External vision model"]
  V --> C["One propose_profile_update / Pydantic and field allowlist"]
  C --> D["Docker merge / no network / read-only / 64 MiB / 12 s timeout"]
  D --> R["Review conflicts and select skills"]
  R --> T["Session-bound draft"]
  T --> H["User confirms profile"]
  H --> S[("Saved profiles")]
  S --> G["LangGraph / up to two retrievals"]
  A --> G
  I[("Untrusted indexed ads")] --> G
  G --> B["Up to 40 offers / batches of 8"]
  B --> L["OpenRouter / rate_offers"]
  L --> K["Python validates route and batch IDs"]
  K -->|search_again| G
  K -->|answer| O["Up to 30 verified matches"]
  K -->|ask_user or missing_evidence| U
  A --> X["Chat model / Python tool dispatcher"]
  X --> F["search_offers, browse_offers, show_offer, compare_with_profile, choose_offers"]
  F --> I
  X --> E["get_profile, save_profile_fields, add_profile_items and typed entries"]
  E --> T
  X --> W["add_to_shortlist / check ID and duplicate"]
  X --> Y["remove_from_shortlist / explicit approval"]
  W --> Q[("Shortlists")]
  Y --> Q
  Z["12 model requests per run including retries / USD 0.10 usage check"] -.-> X
  Z -.-> L
~~~

The model proposes actions. Python owns writes and resolves citations.
Docker isolates the merge worker only. Uploaded documents are decoded before
the merge. The optional MCP server exposes search, shortlist addition and
profile draft operations. Keep its process and Docker access private.
