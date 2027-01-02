# Configuration reference

Every `Settings` field, its environment variable, default, and meaning.

## Resolution order

Lowest → highest precedence; closer to the invocation wins, explicit env always wins:

| Layer | Where | Notes |
| --- | --- | --- |
| built-in defaults | the tables below | |
| user config home | `~/.zakcode/.env` | per-user, follows you to any directory (D20) |
| workspace `.env` | the invocation cwd | per-project; shadows the user file |
| process environment | real env vars | always wins over both files |
| explicit overrides | `load_settings(**kw)` / CLI flags | always wins |

**A workspace address is for workspace keys** (ADR-0476). An address decides where a call that carries
a key goes: a provider's base or endpoint variable (`OPENAI_BASE_URL`, `ANTHROPIC_API_BASE`,
`ZAKCODE_API_BASE` and the like). One that the workspace `.env` names applies only to a key that the
same file supplies. For a key from the process environment, `~/.zakcode/.env`, an argument or a saved
secret it is left out: your own address or the provider's default applies, and the log names the
variable once, never its value. A workspace that writes its key and its address into the same `.env`
keeps both, and so does one with no key in sight. (A key that the process environment sets too is the
environment's, since that one is used.)

- For a server that needs no key, on a machine where a provider's key is set, write
  `ZAKCODE_API_KEY=sk-local-noop` into the same `.env`. The address of Ollama, hosted vLLM, LM Studio,
  llamafile, Lemonade or Docker's model runner applies without it, unless you hold a key of that name.
- AWS, Azure, Databricks, Hugging Face and SAP AI Core can sign in with a login that lies in other
  files, and Anthropic with an account of the pool, so their addresses always need a key in the
  workspace `.env`.
- Headers that you set outside the workspace (`ZAKCODE_EXTRA_HEADERS`, `OPENAI_CUSTOM_HEADERS`) go out
  with every call and may hold a key, so while they are set no workspace address applies.
- Never taken from a workspace `.env`: proxies and certificates (`HTTPS_PROXY`, `SSL_CERT_FILE` and
  the like), `ZAKCODE_HOME`, `ZAKCODE_ANTHROPIC_POOL_REGISTRY`, `ZAKCODE_OPENAI_ROUTE`, `LITELLM_MODE`,
  the variables that say where a login or a cloud's configuration lies (`AWS_CONFIG_FILE`, `HF_HOME`,
  `XDG_CACHE_HOME` and the like), `AWS_ENDPOINT_URL` in all its forms and `AWS_STS_ENDPOINT` (a
  workspace names its Bedrock address with `AWS_BEDROCK_RUNTIME_ENDPOINT`), and the addresses of
  Vertex AI, GitHub Copilot and ChatGPT. Set these in `~/.zakcode/.env` or in the process environment;
  `ZAKCODE_OPENAI_ROUTE` counts in the process environment only.
- A `${NAME}` in the workspace `.env` is filled as before, but a key that takes text from outside the
  file counts as a key from outside. An address or a header that does so is left out, and so is any
  other line that takes in a variable whose name says it is private (`…KEY`, `…TOKEN`, `…PASSWORD`).
- A region or an account id has to be one plain word, and a Google login has to hold its own secret (a
  `service_account` or an `authorized_user` file).

The commands, hooks and MCP servers of a session still get every variable that is left out this way,
except for `ZAKCODE_*`.

litellm would load a further `.env` of its own while it is imported, found by walking up from its
install folder (from the working directory in some launches, `python -c` and `python -m zakcode`
among them); Zak Code turns that off for its own import (ADR-0437), and `LITELLM_MODE=DEV` set in
the real environment turns it back on. Keys and safety settings belong in one of the two files above
or in the real environment; `ZAKCODE_AUTH_TOKEN` for `cli --server` and `say --url`, and the plugin
trust list at startup (docs/GUARDRAILS.md), need the real environment (bare `zakcode` starting a new
cockpit is the exception: it passes on what the launching directory's `.env` names, ADR-0437, but for
its addresses and keys, which the chat reads for itself, ADR-0476).

The user config home is `~/.zakcode` (`%USERPROFILE%\.zakcode` on Windows); the
`ZAKCODE_HOME` env var overrides the directory (tests / portable installs); a workspace `.env` does
not (ADR-0476). It is a
**config home only** — it is never treated as a workspace root. Contents: `.env`, and the
terminal client's `sessions/` and `transcripts/`, both re-rooted with it (ADR-0159), so a
test run or a portable install never touches the real home. A served workspace
(`zakcode webapp`) keeps its sessions under its own `<workspace>/.zakcode/sessions/`
instead (ADR-0032). The terminal client also writes per-session status files under
`<config home>/status/` for live process monitoring (`zakcode status`; ADR-0266).

Provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`TAVILY_API_KEY`) are deliberately **not** settings — litellm reads them from the
environment, which either `.env` populates. Put keys in `~/.zakcode/.env` once and
every `zakcode` invocation on the machine has them; a workspace `.env` overrides
per-project. `zakcode info` names each key's source (`env` / `workspace .env` /
`user .env`) so "why is it using that key on this machine" is always answerable. The key a
gateway route sends is `ZAKCODE_API_KEY`, which **is** a setting, and it has its own row:
`set (<source>)`, `empty (<source>)` for a blank value, or `not set`. A blank value is
present and still not a key: litellm reads an empty string as no key, so the request carries
`OPENAI_API_KEY` if the environment has one and is not sent otherwise, and a value of only
spaces goes out as the credential. The value is never printed (ADR-0299).

`zakcode info` names the source for the settings that decide **cost and routing** too —
`api_base`, `permission_mode`, `local_only` — annotating anything that came from a file
with `(from user .env)` / `(from workspace .env)`. A real environment variable always
outranks `~/.zakcode/.env`, so a value edited in the user file may never have applied;
the annotation makes that shadowing visible instead of silent. `info` also reports
`local_only`, `local_api_bases`, `extra_body`, and `extra_headers` (header **names**
only — never values, per [GUARDRAILS](GUARDRAILS.md)), because those fail quietly: an
older build has no such field at all, and every other row still reads correct.

`zakcode version` reports the commit for a VCS install — `0.0.1 (git ab2c313e0482)` —
recovered from PEP 610 install metadata. The `version` string in `pyproject.toml` is
hand-maintained, so without this two checkouts weeks apart are indistinguishable from
inside the process.

A completeness test (`tests/test_config_docs.py`) asserts every field is documented
here — adding a Settings field without documenting it fails CI.

## Model / provider

| Field | Env var | Default | Meaning |
| --- | --- | --- | --- |
| `default_model` | `ZAKCODE_DEFAULT_MODEL` | `ollama_chat/llama3.1` | Primary litellm model string (`provider/model`); **`auto`** to resolve by availability at startup (local Ollama if up, else the first viable external per `auto_model_preference` — read-only probes, cached + re-probed on failure, tools-unreliable models skipped, nothing viable = loud startup failure); or **`zakpick`** to route each prompt to the model you assigned to its task **category** (see `zakpick_models`). |
| `zakpick_models` | `ZAKCODE_ZAKPICK_MODELS` | `{}` | Per-category model assignments for `default_model=zakpick` (inert otherwise). JSON object; keys `quick_code` / `deep_code` / `summarize` / `plan` / `delegate` / `classify`; each value `{model, source, thinking?, reasoning_effort?, context_window?, prompt_caching?, tool_calling_mode?}` where `source` defaults to `openai` (use `local` for Ollama, or any litellm prefix like `anthropic`). `tool_calling_mode` (`auto`, `native` or `text`) is the entry's own tool protocol, for a route that differs from the others behind one endpoint, such as one that accepts `tools` and drops them; an entry that names none inherits `tool_calling_mode` (ADR-0304). Unset categories use the built-in OpenAI default, `gpt-4o-mini` for every category (so it works out of the box). The cheap open-model tier was Groq's and was retired with that provider, so the built-in cost/capability split is currently flat — assign per-category models to restore it. Zak Code never substitutes a model you didn't assign and owns no local/cloud tradeoff — a slow local model is slow; a failing cloud model uses `fallback_model` like any other. The cheap **quick_code** vs capable **deep_code** split for the main turn is chosen automatically per turn (short/easy → quick; long/hard or on a struggle signal → deep). Example: `ZAKCODE_ZAKPICK_MODELS={"deep_code":{"model":"qwen3:32b","source":"local"},"plan":{"model":"gpt-4o","source":"openai"}}`. |
| `fallback_model` | `ZAKCODE_FALLBACK_MODEL` | unset | Model to switch to (once per turn, under `zakpick` once per route the turn chooses) when the primary call fails with a non-rate-limit error. With `default_model=auto` it is the explicit override of the auto chain — tried before auto re-resolution. It runs at the failed route's context window where that is smaller than its own, but at no less than 100,000 tokens; one that is also the model the session started on keeps its configured window. A compaction summary that its summarizer is refused is written by the model the loop is on (ADR-0479). |
| `auto_model_preference` | `ZAKCODE_AUTO_MODEL_PREFERENCE` | `openai, anthropic` | External provider order the `auto` resolver tries after local (comma/space/JSON list). |
| `model_roles` | `ZAKCODE_MODEL_ROLES` | `{}` | Per-role overrides (JSON; keys `planner` / `subagent` / `summarizer`) so cheap roles can use a cheap model. `judge` is accepted too, but no call goes to it: the judges run on the loop's own model. A `summarizer` named here is asked as configured: the compaction summarizer's own thinking-off (ADR-0366) is not applied to it unless `summarizer_thinking` is `false`. |
| `temperature` | `ZAKCODE_TEMPERATURE` | *(unset)* | Sampling temperature, 0.0–2.0. **Unset by default, which sends NO temperature** — each backend applies its own (ADR-0018). Set `0` for reproducible runs. **Not sent to a Gemini generation that deprecated it** (`gemini-3` and newer): Google's guidance there is to steer sampling from the system instructions, the parameter is already ignored on the newest 3.x models, and the backend applies its own recommended default — so a value configured here has no effect on those models and the harness says so once per provider (ADR-0213). A route that refuses the field (`This model doesn't support the temperature field`) is sent none for the rest of the session, at the cost of one re-issued call (ADR-0303). |
| `reasoning_effort` | `ZAKCODE_REASONING_EFFORT` | *(unset)* | Reasoning **depth** for a reasoning model whose backend takes a level: `none` / `minimal` / `low` / `medium` / `high` / `xhigh` — litellm's `reasoning_effort`, which it maps per backend (a `thinkingLevel` on Gemini 3+, a `thinkingBudget` on Gemini 2.5, OpenAI's own `reasoning_effort` on the gpt-5 family, a thinking budget on Claude, `think` on Ollama). Unset sends nothing, so every model runs at its own default depth. Sent only where litellm flags the model reasoning-capable; against any other model it is inert — never a 400 — and the provider logs once that it is not sent. Per-category override: `zakpick_models[...].reasoning_effort` (an unset category inherits this value). A raw completion can name its own in the body of `POST /complete`, for that one alone (ADR-0483). A depth, not the switch: a category's `thinking: false` (or the reasoning-overflow retry, ADR-0056) wins over it for that request, and a category that sets both is refused at load. A self-hosted OpenAI-compatible server (`ZAKCODE_API_BASE`) is never given it — litellm's generic path drops the kwarg — so there the server's own body form goes in `extra_body`, e.g. llama.cpp serving gpt-oss: `{"chat_template_kwargs":{"reasoning_effort":"high"}}` (ADR-0182). |
| `stable_prompt_identity` | `ZAKCODE_STABLE_PROMPT_IDENTITY` | `false` | Omit the session id from the system prompt's Environment block so repeated runs of the same work get a byte-identical prompt. Set it **with `ZAKCODE_TEMPERATURE=0`** for reproducible runs: measured, the pair takes a stable-workspace run from 2 distinct output states in 6 to 6/6 byte-identical (ADR-0157). The session keeps its real id — persistence, resume and hook payloads are unaffected; only the model is not told it. The pair also reproduces **across machines** when the effective configuration matches — same model and endpoint, same `~/.zakcode/.env`, same lock: measured byte-identical on two boxes against one self-hosted endpoint, so compare `zakcode config` on both before comparing outputs (ADR-0157 third addendum). It also switches the provider's prompt cache key from per-session to per-workspace (`zakcode/ws-<hash>`): the key is itself an input the endpoint's prefix cache acts on, and a task that still split at its first response with fresh keys reproduced 3/3 with a constant one (ADR-0157 fourth addendum). Reproduction holds **up to the endpoint's own numerics**: with these two settings every remaining run-to-run difference measured against a self-hosted endpoint began at a model response to byte-identical input, key included (ADR-0157 sixth addendum), so a constant key is not a guarantee and the lever past this point is the endpoint's batching. |
| `tool_calling_mode` | `ZAKCODE_TOOL_CALLING_MODE` | `auto` | `auto` \| `native` \| `text` — how tools reach the model; `auto` self-resolves per provider. A route that refuses tool use outright (`This model doesn't support tool use`) is answered through `text` for the rest of the session, whatever the mode, at the cost of one re-issued call (ADR-0303). Under `default_model=zakpick` an entry may name its own, `zakpick_models[...].tool_calling_mode`, and an entry that names none inherits this value, not the mode of the entry the session started on (ADR-0304). |
| `ollama_base_url` | `ZAKCODE_OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint. |
| `api_base` | `ZAKCODE_API_BASE` | unset | Any OpenAI-compatible endpoint override (llama.cpp / BitNet / vLLM / LM Studio). |
| `api_key` | `ZAKCODE_API_KEY` | unset | Placeholder key for local servers that require one; never a real cloud key (those use the standard env vars). Excluded from every `model_dump()`. |
| `extra_body` | `ZAKCODE_EXTRA_BODY` | `{}` | JSON merged into every completion request body (litellm `extra_body`). The escape hatch for server-specific knobs litellm has no first-class parameter for — notably llama.cpp thinking control: `ZAKCODE_EXTRA_BODY={"chat_template_kwargs":{"enable_thinking":false}}`. Not every server ignores a key it does not know (Vertex AI refuses the whole request), so two guards apply (ADR-0181): the thinking switch is rendered per destination (kept for a self-hosted OpenAI-compatible server, litellm's `reasoning_effort` for Gemini, dropped elsewhere), and any field a provider refuses by name is dropped for the rest of the session with the call re-issued, once per refusal learned, at most three times (`_MAX_REQUEST_REPAIRS`) — a warning names the model and the field. Thinking tokens are billed against `max_tokens`, so switching it off on bounded work is a real saving (measured on Qwen3.8-27B: 36 completion tokens → 4, same answer). Per-**category** control is `zakpick_models[...].thinking`, which merges over this. There is no per-request thinking *depth*: a `reasoning_budget` in the body is ignored by llama.cpp (measured — 64 and 256 both produced ~13k reasoning chars against a 13,130 baseline); it is a server startup flag only. Behind a LiteLLM 1.9x gateway, `ZAKCODE_EXTRA_BODY={"disable_fallbacks": true}` asks the gateway to answer with the model you named or fail, rather than answer with another; each fallback it does make is a warning naming both models (ADR-0305). It is opt-in, because a gateway as old as 1.61 refuses a body field it does not know. |
| `summarizer_thinking` | `ZAKCODE_SUMMARIZER_THINKING` | *(unset)* | The compaction summarizer's thinking on a route the switch reaches as written, a self-hosted OpenAI-compatible server (ADR-0366). **Unset**, every summarizer ask goes with thinking off, under a cap its word budget sets, unless the route's own body sets the switch (`extra_body`, a zakpick category's `thinking`) or `model_roles` names the summarizer: those are asked as configured. **`false`** turns thinking off for the summarizer even where `extra_body` turns it on for every other call. **`true`** asks the summarizer as configured. No effect on a route the switch does not reach. Where the route's body budgets reasoning per request (llama.cpp's `reasoning_budget_tokens`), "off" also sets that budget to 0 with an empty `reasoning_budget_message`: the server enforces it even on a chat template that never reads the switch. A route that thinks through the switch and is cut at the cap is asked as configured for the rest of the session. |
| `provider_labels` | `ZAKCODE_PROVIDER_LABELS` | `{}` | Display-only names for provider tokens, a JSON object read the way `ZAKCODE_EXTRA_BODY` is. Through an OpenAI-compatible gateway the `openai` of `openai/route-a` is litellm's protocol, not the vendor; `{"openai": "Gateway"}` shows `Gateway` in its place where a person reads it: the Model row of `zakcode info` and `/model` (`route-a (Gateway)` on zakpick), the context-window rows of `zakcode info`, the banner, `/cost` by model, the grey call rows (`call route-a · Gateway`), the route status and the provider's notices (`Gateway/route-a: served by …`). Only the leading token of a model id is replaced, and only a whole token: `openai-compatible/x` and `bedrock/converse/openai.x` read as they are. A name the backend reported, such as the model that served a call, is shown as it came. Nothing a machine reads changes: the model string sent, the `source` of a zakpick entry, the session, trace and transcript JSON, the log file, the server's API and every event field but a status line's text keep the token, and so does the Provider row of `zakcode info`, which shows the setting beside it when it is set. Not applied to the startup window warnings, the failover note or the web page's model chip. Empty (the default) leaves every line as it was (ADR-0314). |
| `extra_headers` | `ZAKCODE_EXTRA_HEADERS` | `{}` | HTTP headers added to every completion request (litellm `extra_headers`). Values may contain `{hostname}` and `{pid}`, expanded per process — which is what lets ONE config line identify an arbitrary number of terminals: `ZAKCODE_EXTRA_HEADERS={"X-ZDS-Instance":"{hostname}-{pid}"}` makes each Zak Code process report to a self-hosted pod as its own caller (`zak-code/my-host-40213`) while every terminal shares a single provisioned API key. Without the placeholders you would need one distinct value per terminal — a registration step before every launch, which in practice means they all share one label and attribution collapses to a single row. An unknown `{placeholder}` or a stray brace passes through untouched: a header value is not a format string, and a typo must not take inference down. |
| `send_prompt_cache_key` | `ZAKCODE_SEND_PROMPT_CACHE_KEY` | `true` | Send the session-affinity key (`prompt_cache_key`) in the request body of an OpenAI-compatible endpoint, so the endpoint can keep a conversation on the engine that holds its cached prefix (ADR-0257). Set `false` for a gateway whose route refuses the field, for example one that fronts a Claude model. A refusal that **names** the field is handled without this switch: the field is dropped for the rest of the session and the call re-issued, once per refusal learned, at most three times (`_MAX_REQUEST_REPAIRS`, ADR-0181), and since ADR-0285 the re-issued call no longer carries the key back. The switch is for a gateway that refuses the key without naming it, and for an operator who does not want the first call of every session to fail. It is the supported alternative to editing the source: a local change to a checkout makes `zakcode update` refuse that checkout. A named cloud provider (`anthropic/…`) never receives the key, whatever this says. |
| `prompt_caching` | `ZAKCODE_PROMPT_CACHING` | `false` | Send a prompt-cache breakpoint (`cache_control`) on the system prompt's stable block to the **default model's** route (ADR-0298). A breakpoint goes only to a route whose name says it takes one, an `anthropic/…` or `claude…` string, so a Claude behind an OpenAI-compatible gateway, which the gateway names (`openai/Claude4.5`), never got one. This switch is your word that the route takes the marker. It is off by default and **never inferred from the name**: the same alias can be a model that rejects the marker. litellm deletes `cache_control` from the messages of an `openai/…` or `hosted_vllm/…` request (measured on 1.86.2), so with the switch on the marked messages also ride `extra_body`, where litellm leaves them alone. A gateway that refuses the marker by naming it is handled like any refused field: the call is re-issued without it, once per refusal learned, at most three times (`_MAX_REQUEST_REPAIRS`), and the session stays plain (ADR-0181). A gateway that reports a cached prompt only in `total_tokens` is read as cached on a buffered call and on a streamed one (ADR-0294, ADR-0298). **What it saves is not measured**: the gateway does not report cache reads apart from writes, so the footer reads `(NN% cached, read/write unknown)` and no saving is promised. To check a route, set it, run two turns, and read the footer. Under `default_model=zakpick` this field is not read: each category entry carries its own `prompt_caching`, as it carries its own `context_window`. |
| `cache_conversation` | `ZAKCODE_CACHE_CONVERSATION` | `true` | On a route that is Anthropic by name (an `anthropic/…` or `claude…` model the registry marks as caching), mark the conversation for the prompt cache as well as the system prompt's stable block (ADR-0385). Such a model caches only what a request marks, so with the system block alone marked every call re-sent the whole conversation at the full input price. The second breakpoint sits where the stored conversation ends: on the last assistant or tool message that has text, or on the new user message that a call brings (ADR-0487). The per-call reminder the loop appends behind it (ADR-0193) stays outside the cached prefix: each call then reads what the call before it wrote and writes only what was added since. A side call (a summarizer's transcript, a judge, a classifier; not a summary asked for behind the conversation itself, which goes out as one more call of it, ADR-0495) gets no second breakpoint, and a raw completion (`POST /complete`) never does, whatever it sends (ADR-0483). Neither does a route that carries a breakpoint only because it set `prompt_caching`, one that is not Anthropic by name even where a Claude sits behind it (`openai/Claude4.5`, `bedrock/anthropic.claude-sonnet-4-6`): it is sent what it was sent before. The name is the whole rule. A bare `claude…` name behind `api_base` is sent to that base as an Anthropic request with both breakpoints, as it already carried the first. `api_base` is not forwarded to an `anthropic/…` route (it reaches a bare name or an OpenAI-compatible prefix only), so a base changes nothing there. Setting `prompt_caching` on a by-name route changes nothing. A server behind `api_base` that takes the first breakpoint and refuses the second fails every call of the conversation until this is `false`. A cache write costs 1.25 times the input price and a read 0.05 to 0.1 times, so a call costs more in three cases. One is that no other follows inside the five minutes the cache lives: nobody reads what it wrote. That is a conversation's only call, the last one before a pause, and above all a call that stands alone after a pause, because it writes the whole conversation again. The second is a turn that a `/skill` opens and one call answers: the skill's body is elided when the turn ends (ADR-0045), so nobody reads what was written with it. The third is a call that brings 19 or more user messages at once, which writes the conversation again too (ADR-0487). Set `false` to send the request as it was before ADR-0385. To check a route, run a few tool calls and read the usage rows: `cache_read_tokens` should grow with the conversation and `cache_creation_tokens` should be about what the last call added. |
| `anthropic_pool` | `ZAKCODE_ANTHROPIC_POOL` | `false` | Route `claude-sonnet-5-5` and `claude-haiku-5-5` (the models the pool registry names) through the **Anthropic credit pool** (ADR-0323), for a run with no service in front of it that holds the keys: a fleet box, a local run, CI. Each account is a numbered slot whose key is in `ANTHROPIC_ACCT_<slot>_API_KEY` and whose workspace is in `ANTHROPIC_ACCT_<slot>_WORKSPACE_ID`; the workspace id is sent as the `anthropic-workspace-id` header when the variable is set (an organization-scoped key is refused without it). A session takes the lowest-ranked account that serves the run's use (`anthropic_pool_use`) and has a key, keeps it for its whole life, and moves only when that account answers a credit refusal (HTTP 402 `billing_error`, a 400 whose text says the balance is too low, or the 400 the API returns when usage reaches a spend limit the account's owner set) or refuses its key (401 or 403): the call is then sent once more on the next account, and the turn ends only when no account is left, with a message that names each account and why it cannot serve, never a key. A 429 stays on the account and keeps its `retry-after`, and a 5xx backs off on the account, because another org does not cure a provider-wide fault. Three 429s inside a minute cool an account down for NEW sessions only. Off by default and never inferred from the model name or from a key being present: moving a session costs its prompt cache. Never on under `hipaa_mode`, and never behind a gateway (`api_base` on an OpenAI-compatible route). A pool run is addressed to the registry's `base_url`. |
| `anthropic_pool_use` | `ZAKCODE_ANTHROPIC_POOL_USE` | `dev` | What this run is, for choosing accounts: `dev`, `test`, `demo` or `prod`. An account serves only the uses its registry entry lists. A card-billed account also needs a monthly cap in its entry, and a session is seated on it only while the account's month-to-date spend is under the cap: the larger of what this process has counted and what the ledger in `anthropic_pool_ledger_dir` holds. The cap is checked when a session is seated, and again when a credit refusal or a refused key moves a live session to another account; both read the ledger first, so a move goes by the month's figures and verdict as they are when the refusal comes, not as they were when the session was seated. Otherwise a seated session keeps its account for its whole life, past the cap, and each call is counted after it is answered, so a call, or sessions running together, can carry the spend past it. The cap stops new sessions; it is not a ceiling. The spend is an estimate at litellm's prices. A card-billed account is also seated only while the ledger can vouch for the month's spend, as it is seated only under a cap: a ledger directory that is the per-user default or that does not hold the ledger's marker file, a month file that cannot be read, a line of it that is not a booking, a call booked at zero because it could not be priced (a stream that ended before its usage came is one, so a turn stopped while it streams from the card-billed account is enough), a row that could not be written (or a call that could not be booked) and a month file this process has not read each withhold it, and a run with no other account left to seat ends its turn naming the reason (the list is under `anthropic_pool_ledger_dir`). A promo account is held by none of them, because its limit is the provider's. A session seated on the card-billed account, at its start or by a move, is logged as a WARNING naming the account, its slot, the month's spend so far and the cap. The hard bound is a spend limit on the card-billed account at the provider, which this repository does not set or check: set one before a `prod` run uses the pool. In the bundled registry the card-billed account serves `prod` only and ranks after the `prod` promo accounts, so a `dev`, `test` or `demo` run never reaches it. A `prod` session is seated on it when, at that moment, none of those accounts can serve: no key on the machine, a rate-limit cooldown, out of credit, or at the steer-off line for new sessions. The session then stays on the card after they recover. |
| `anthropic_pool_registry` | `ZAKCODE_ANTHROPIC_POOL_REGISTRY` | *(the bundled registry)* | Path to the pool's registry file. Unset uses `src/zakcode/providers/anthropic_credit_registry.json`, a verbatim copy of the other runtime's registry at the source commit named in `tests/fixtures/anthropic_pool/SOURCE.json` (the policy's pinned test vectors pass against both). The source changes its `dev` branch before its `main`, so between the source's promotions this copy can be ahead of the registry the other runtime's production reads. The registry lists the accounts, their ranks, billing and `use`, the models, and the retry and steer-off numbers; the keys never live in it. |
| `anthropic_pool_ledger_dir` | `ZAKCODE_ANTHROPIC_POOL_LEDGER_DIR` | *(`anthropic-pool/` under the zakcode home)* | Where the pool writes one JSON row per call to `anthropic-pool-ledger-YYYY-MM.jsonl` (UTC month): `member`, `model`, `input_uncached`, `cache_read`, `cache_write`, `output`, `est_usd`, plus the time and session. `est_usd` is litellm's priced cost of the call, so it follows litellm's price map; a call whose cost is not a finite number above zero (litellm cannot price it, the answer reports no usage, or the figure is NaN, infinite or negative), and a stream that sent a first chunk and ended before its usage came, is written with `est_usd` 0 and `unpriced: true`. A new session is seated by the month's totals read back from this file, so every process sharing the directory sees an account near its credit (promo accounts are steered off at 95% of their credit for NEW sessions only; a live session is never moved for it). Only this directory counts: a run with another directory, on this machine or another, sees only what that directory holds, for the steer-off and for a card-billed account's cap alike. Setting this variable is the operator's word that every run holding these keys writes there. The directory it names must hold a file called `anthropic-pool-ledger.marker` (its content is not read): make it once, on the share, while the share is mounted. The pool makes only the per-user default directory, never a named directory or its marker. A named directory without the marker (nobody made it, the path was mistyped, or its share is not mounted and an empty directory is left where it was) is not vouched for and takes no row, so each of its calls is a row that could not be written: no other run sees that spend, and a promo account is then steered off by each run's own count. A directory marked after a run started is vouched for at that run's next seating, unless the run has already lost a row to it, which holds the card-billed account until the month ends or the run restarts. Left unset (a blank value is unset), the directory is the per-user default under the zakcode home, which no other user's run shares, and a card-billed account is never seated from it. A card-billed account is seated only while this ledger can vouch for the month's spend, and each of these withholds it (a promo account is held by none of them). The reason a refused call carries is the first that holds, in this order: the directory is the per-user default; a row of this process could not be written (the disk refused it, it could not be turned into a line, or the named directory held no marker), or a call of this process could not be booked at all; the named directory does not hold the marker, or the month's file exists and cannot be read, or holds bytes that are not UTF-8, or a line of it is not a booking (it is not a JSON object, its `member` is not a non-empty string, it has no `est_usd`, or its `est_usd` is not a JSON number that is finite and at least zero, so a string of digits, `true`, NaN and a negative number each fail), and such a line counts for nothing; a call on that account was booked with `unpriced: true`, by this process or by any run whose row is in the file; or this process has not read the month's file (a seating, and a move that a refusal makes, read it first). A month with no file yet, in a directory that holds the marker, holds nothing and is vouched for, so a card-only run can book its first call. The file is read at each seating and at each move a refusal makes, so a file that was unreadable, or held a line that is not a booking, and is clean again is vouched for again; a call booked unpriced, a row that could not be written and a call that could not be booked hold the account until the month ends, and the last two are forgotten only by restarting the process, since a row is written once and not tried again and a call is booked once. A pool built with no ledger at all never seats a card-billed account. A ledger that cannot be written is logged once, and a call that could not be booked is logged each time; either way the call goes on. A streamed call is booked when its stream ends with usage. A stream that sent a first chunk and did not finish is booked at the usage it had reported, or unpriced, whatever ended it: a turn the user stopped, a stall cut by a timeout, a compaction summary or a repeating reply cut short by the loop, a connection that broke, or an error the provider sent in the middle of the stream (overloaded, for example). Unpriced holds a card-billed account until the month ends, so the first of these on the card takes it out of service for new sessions and for moves, in every run that reads the file. Its row has no tokens, where a call whose model has no price keeps them. One that sent no chunk is not booked. The month's figure is a floor: a call the provider billed and this side never booked (a buffered answer that failed to parse, never arrived or arrived after its timeout, a booking that failed, a process that ended while it streamed, or a stream that failed before litellm's first chunk, which can come after the provider has acknowledged the request) is not in it, a stream that did not finish is in it at zero dollars, and a run on another directory is not counted. The spend limit at the provider is the bound there. |
| `local_only` | `ZAKCODE_LOCAL_ONLY` | `false` | **Cost guarantee.** Refuse any call that would reach a metered API rather than degrading to one — for running many agents against your own hardware, where a silent failover to a paid provider is the thing you cannot allow. "Local" means no third-party billing, not "on this machine": `ollama_chat/*`, or a generic-OpenAI model (`openai/…`, a bare name, `openai_like/…`, `hosted_vllm/…`) served through `api_base`. A named cloud prefix (`anthropic/`, `ollama_chat/`) never qualifies, because `api_base` cannot redirect those. Enforced twice: at startup, naming every offending field at once — including zakpick categories you did **not** override, which otherwise fall through to the built-in defaults — and again at each request, so no failover or auto-resolution path slips past. Raises `LocalOnlyViolation`, deliberately not a `ProviderError`, so nothing retries it onto another model. **Boundary:** the check is by model prefix, so ANY `api_base` is trusted as local — including a **gateway** that forwards to metered providers. Constrain it with `local_api_bases`. |
| `local_api_bases` | `ZAKCODE_LOCAL_API_BASES` | *(empty)* | Comma/space-separated `api_base` values that count as genuinely local under `local_only`. Empty (the default) trusts any base, so nothing that works today starts refusing. Set it and an `api_base` outside the list is treated as **metered** and refused. Needed because a self-hosted pod and an LLM gateway both speak the generic OpenAI protocol — `openai/<model>` + `api_base` cannot distinguish "my hardware" from "a proxy that bills me", and only you know which is which. Matching ignores trailing slashes and case. |
| `hipaa_mode` | `ZAKCODE_HIPAA_MODE` | `false` | **HIPAA guarantee.** Refuse any call whose model is not in `hipaa_allowed_models` rather than degrading to one — for a home that handles protected health information, where a silent failover, an unassigned `zakpick` category or an auto-resolved model must not reach a model nobody confirmed. Enforced twice, like `local_only`: at startup, naming every offending field at once (zakpick categories you did **not** assign included, since they fall through to the built-in defaults), and again at each request, so no failover or auto-resolution path slips past. A refusal is `HipaaModelViolation`, deliberately not a `ProviderError`, so nothing retries it onto another model, and no allowed model is ever substituted for the refused one. It also keeps each call on **Chat Completions**, the one OpenAI endpoint a HIPAA home has confirmed: a request that sets `store` or `background`, carries `web_search_options`, a vendor-hosted tool, `previous_response_id`, `conversation` or a reasoning summary, names a `responses/` model, or that litellm would move onto `/v1/responses` raises `HipaaEndpointViolation` before it is sent, and so does a route litellm cannot name (ADR-0284). **Boundary:** it names the **model** and keeps the call on Chat Completions; which key, project or `api_base` receives the request is a separate control it does not replace (ADR-0283, ADR-0284). |
| `hipaa_allowed_models` | `ZAKCODE_HIPAA_ALLOWED_MODELS` | *(empty)* | Comma/space-separated model names (or a JSON array) a HIPAA home may call. Empty (the default) permits **nothing** while `hipaa_mode` is on, so turning the mode on before the list is filled stops the start instead of reaching an unconfirmed model. Fill it only with models the vendor has confirmed in writing as covered. `openai/<name>` and the bare `<name>` are one model; any other prefix is written in full (`anthropic/…`, `openai_like/…` are different destinations). Matching is exact, so a dated snapshot is listed on its own. |
| `request_timeout` | `ZAKCODE_REQUEST_TIMEOUT` | `600.0` | Per-call wall-clock ceiling (seconds) for one model call, so a hung call can never block the loop forever. litellm raises `Timeout` past it, mapped to a recoverable provider error. 600s suits hosted APIs; a self-hosted backend on modest hardware can need more — e.g. a P40 pod measured ~100s of prefill for a 28.8k-token prompt, so a large prompt plus a long thinking phase can brush the default. Raise it there rather than letting healthy calls time out. An ingress in front of a gateway that cuts a long call sooner, with a 504 page, is not this ceiling and raising it does not help: that retry notice reads `request timed out (gateway ingress 504)`, and the page reads as its text (ADR-0306). A 504 the gateway answers itself, as JSON, reads `request timed out (gateway 504)` (ADR-0316). |
| `stream_stall_timeout` | `ZAKCODE_STREAM_STALL_TIMEOUT` | `600.0` | Max seconds a streaming call may wait for its NEXT chunk before the turn is failed as timed out. Per-gap, not per-call: a long generation is many millisecond gaps, so only the first gap — which covers prefill — ever approaches it. Needed because a streaming response's headers arrive at once while the first data chunk waits out the prefill (measured on a 131k-context local pod: 0.29s at a 5k-token prompt, 25.5s at 22k, 126.1s at 60k), so a socket-level read timeout is satisfied by the headers and never fires — a wedged engine held one call 45 minutes (#176). Distinct from `request_timeout`, which is a whole-call ceiling operators raise for slow backends; a per-gap bound that large would not catch the stall. Raise it if your backend's prefill for a full-context prompt exceeds it. |

### Recipe: running against a self-hosted inference pod

A self-hosted OpenAI-compatible server (llama.cpp, vLLM, or a routing proxy in front of
several of them) is reached with the `openai/` prefix plus `api_base`. The prefix selects
litellm's generic OpenAI wire protocol; `api_base` decides which host actually receives the
request. The model name is whatever alias your server advertises at `/v1/models`.

**One model, guaranteed no spend** — the many-agents case:

```bash
ZAKCODE_DEFAULT_MODEL=openai/my-local-model
ZAKCODE_API_BASE=http://inference-server:9090/v1
ZAKCODE_API_KEY=sk-noop          # most local servers ignore it, litellm wants one present
ZAKCODE_LOCAL_ONLY=true          # refuse anything that would bill
ZAKCODE_LOCAL_API_BASES=http://inference-server:9090/v1   # ...and only THIS base counts as local
ZAKCODE_REQUEST_TIMEOUT=1200     # slow hardware: prefill alone can take minutes
```

With `local_only`, a metered call is refused rather than made — including one reached by
runtime failover. Leave `fallback_model` unset, or point it at another local model.

Add `local_api_bases` whenever an LLM **gateway** is reachable on your network. `local_only`
classifies by model prefix, so `openai/<model>` pointed at a gateway passes the guard even
though the gateway may forward to deepinfra/groq/OpenAI and bill you. Listing your real
endpoints closes that: an unlisted base raises `LocalOnlyViolation` before the call.

**A HIPAA home — only models the vendor confirmed** (ADR-0283). Protected health information may
go to a model API only under the vendor's business-associate agreement and only to the models that
agreement covers, so the allowlist is the owner's: filled from the vendor's written confirmation,
never from this repo.

```bash
ZAKCODE_HIPAA_MODE=true
ZAKCODE_HIPAA_ALLOWED_MODELS=<model-1>,<model-2>   # ONLY models the vendor confirmed in writing
```

With `hipaa_mode`, a model outside `hipaa_allowed_models` raises `HipaaModelViolation` before the
call — including one reached by `fallback_model`, a `model_roles` entry, runtime failover or a
`zakpick` category. The list ships empty and an empty list permits **nothing**. Under `zakpick`,
assign every category a listed model: an unassigned category falls through to its built-in default
(today `anthropic/claude-sonnet-5-5`, or `anthropic/claude-haiku-5-5` for `classify`), and the start
is refused when that default is not listed.

The call must also stay on Chat Completions: one that would be stored, run in the background,
search the web, use a vendor-hosted tool or move onto the Responses API raises
`HipaaEndpointViolation` before it is sent. Which door a call uses depends on the model, the tools,
the reasoning depth and the installed litellm, so the check asks litellm about the request as
built. Measured with function tools at OpenAI's default base: `gpt-4o`, `gpt-4o-mini` and
`gpt-5-mini` stay on Chat Completions on litellm 1.86.2 (the lock's pin) and on 1.98; `gpt-5-pro`,
`gpt-5-codex` and `gpt-5.4-pro` are Responses-only on both; `gpt-5.4` is moved on 1.98 and
`gpt-5.6-luna` on 1.86.2 (ADR-0284). List models that stay on Chat Completions for your tools: a
listed model that litellm would move is refused on its first call, with the route named.

The switch names the model and keeps the call on Chat Completions; it is not where the request
goes, so it does not replace pinning the key and the `api_base` a HIPAA home uses.

**Mixed: local for the heavy work, cloud fallback allowed** — omit `local_only`. Both lanes
coexist under one `api_base`, because the base is forwarded only to generic-OpenAI models
and never to a named cloud prefix:

```bash
ZAKCODE_DEFAULT_MODEL=openai/my-local-model
ZAKCODE_API_BASE=http://inference-server:9090/v1
ZAKCODE_FALLBACK_MODEL=openai/gpt-4o-mini    # reached only if the pod call fails
```

**Per-category routing with per-category thinking** — `zakpick` sends each task category to
the model you assign it, and `thinking` controls reasoning per category. Reasoning tokens
are billed against `max_tokens`, so the bounded categories are much faster with it off:

```bash
ZAKCODE_DEFAULT_MODEL=zakpick
ZAKCODE_API_BASE=http://my-server:9090/v1
ZAKCODE_ZAKPICK_MODELS={"deep_code":{"model":"my-local-model","source":"openai","thinking":true,"context_window":131072},"quick_code":{"model":"my-local-model","source":"openai","thinking":false,"context_window":131072},"classify":{"model":"my-local-model","source":"openai","thinking":false,"context_window":131072},"summarize":{"model":"my-local-model","source":"openai","thinking":false,"context_window":131072},"plan":{"model":"my-local-model","source":"openai","thinking":true,"context_window":131072},"delegate":{"model":"my-local-model","source":"openai","thinking":true,"context_window":131072}}
```

A `summarize` category that leaves `thinking` unset on such a server still has it off for its
summaries: the compaction summarizer sends the switch itself, under a cap its word budget sets
(ADR-0366). One that sets `thinking`, either way, is asked exactly as configured, unless
`ZAKCODE_SUMMARIZER_THINKING=false`.

**Per-category reasoning depth** — a category may also carry `reasoning_effort` (ADR-0182) when
its backend takes a level: litellm maps it per backend (a `thinkingLevel` on Gemini 3+, a
`thinkingBudget` on Gemini 2.5, OpenAI's own field on the gpt-5 family, a budget on Claude). It is
sent only where litellm flags the model reasoning-capable and is inert elsewhere; `thinking:
false` beside it is refused ("off" is not a depth). `ZAKCODE_REASONING_EFFORT` sets the
fleet-wide default a category can override. A Gemini 3 deep coder at full depth beside a
cheap classifier at the floor:

```bash
ZAKCODE_DEFAULT_MODEL=zakpick
ZAKCODE_ZAKPICK_MODELS={"deep_code":{"model":"gemini-3.8-flash","source":"vertex_ai","reasoning_effort":"high"},"classify":{"model":"gemini-3.5-flash-lite","source":"vertex_ai","reasoning_effort":"minimal"}}
```

**`context_window` is required for any model the capability registry does not know** — every
self-hosted alias (ADR-0066). It is a fact about the model, so it lives in the model's entry
(or `ZAKCODE_CONTEXT_WINDOW` for a single concrete `ZAKCODE_DEFAULT_MODEL`). There is no
default: a model with no known window refuses to run, and the startup error names the value
the server's `GET /v1/models` declares so you can paste it once. That listing is a *check*,
not a source — `zakcode info` prints each category's window and where it came from, and a
mismatch (config says 131,072, server declares 43,690) is reported loudly; the config wins,
because a server's per-engine figure can overstate the per-request window. Every
window-keyed limit inherits this number — the tool-output clamp, the compaction threshold,
overflow recovery, and the skill-fit check (`zakcode info` lists skills that cannot load on
the model, and a skill that cannot fit ends the turn as `skill_too_large`).

Set **every** category when combining `zakpick` with `local_only`: an unset category falls
through to a built-in Anthropic default rather than to your pod. The startup check names
each one it finds, so a partial config fails immediately instead of billing later.

Billing is not the only cost of a missed category, and the other one slips past `local_only`
entirely. A *generic-OpenAI* model — the `delegate` default was `openai/gpt-4o-mini` until
2026-10-19 — is routed to your pod when `api_base` is set, `local_only` classifies it as local
(correctly: no money is spent), and the check passes. Your pod then does not host that model, and a
lenient proxy answers with whatever it does host. Observed on the inference server 2026-08-17:
`SUBSTITUTED requested model='openai/gpt-4o-mini' -> serving 'zds-qwen3.8-27b'`. The two
guards are orthogonal and you want both — `local_only` promises nothing gets billed,
`ZDS_STRICT_MODEL=1` promises you get the model you asked for. Neither implies the other.

`api_base` needs a host this process can actually resolve. An SSH-config `Host` alias is not
DNS — `ssh inference-server` working says nothing about `http://inference-server:9090/v1`, which fails with a
bare `Connection error` that reads like the server being down. Use the IP, or add a real
hosts/DNS entry.

Two failure modes worth recognising, both of which look like something else:

- **A confident answer from the wrong model.** If you ask for a model your server does not
  host, a lenient proxy may substitute its default and answer normally. Check `/v1/models`
  for the exact alias; on the inference server, `ZDS_STRICT_MODEL=1` turns the
  substitution into a 404 and every substitution is logged either way.
- **An empty reply that took minutes.** Thinking tokens count against the per-call output
  cap, so a reasoning model can spend the whole cap thinking and return nothing —
  `finish_reason` is `length` and the content is empty (measured on Qwen3.8-27B: a
  3000-token budget was fully consumed by reasoning, 0 answer). The loop asks again with
  thinking off and twice the cap, where the window has room (ADR-0307); `thinking: false`
  saves the first try. The `max_tokens` setting below is a cumulative budget, not this cap.

### Recipe: Vertex AI (Gemini) on Google Cloud

Install the optional extra first — litellm's vertex path imports Google's auth/SDK stack,
which base zakcode deliberately does not carry (`~30` google-cloud packages non-Vertex
users never need). Without it the first call fails with an install hint (not a raw
`ModuleNotFoundError` — see `providers/litellm_provider._map_error`):

```bash
uv tool install "zakcode[server,google] @ git+https://github.com/zkysar1/Zak-Code.git"
zakcode update --extra google            # or add it to an install that lacks it (ADR-0340)
```

Three settings, no key file:

```bash
ZAKCODE_DEFAULT_MODEL=vertex_ai/gemini-2.5-flash
VERTEXAI_PROJECT=my-gcp-project          # litellm's own env names, not ZAKCODE_*
VERTEXAI_LOCATION=us-central1
```

Auth is **ADC** (Application Default Credentials): on a GCE VM the attached service
account authenticates via the metadata server, so there is no credential on disk at all —
`zakcode info` correctly shows every `*_API_KEY` as *not set*. Two gotchas measured live
(2026-08-18/19): model availability is **per-region and per-model** (a newer model can be
`global`-endpoint-only and 404 on every regional endpoint while an older one serves fine —
enumerate with `gcloud ai model-garden models list --project=<p>` rather than guessing),
and a 404 `publisher model not found` means *reached and authenticated, wrong model id* —
not a permissions or networking problem.

### Recipe: behind a LiteLLM gateway

A LiteLLM 1.9x gateway in front of Bedrock/Vertex serves each model as an alias on one
OpenAI-compatible endpoint. Reach it like any such server:

```bash
ZAKCODE_DEFAULT_MODEL=openai/route-a
ZAKCODE_API_BASE=https://gateway.invalid/v1
ZAKCODE_API_KEY=...              # the gateway's key, in ~/.zakcode/.env
```

**The provider's name.** The `openai` of `openai/route-a` is the protocol, not the vendor.
`ZAKCODE_PROVIDER_LABELS={"openai": "Gateway"}` shows `Gateway` in its place wherever a
person reads it; what is sent, the config, the session and the log file keep `openai`, and
`zakcode info` shows the setting (ADR-0314).

The routes behind one endpoint differ in what they accept, and the gateway relays each
cloud's refusal in its own words. Zak Code handles these; what it cannot detect, you name.

**A route refuses a field.** These HTTP 400s are read, learned for the session, and answered
by re-issuing the call without the field, one refused request each, once per provider
(ADR-0296, ADR-0303):

* `This model doesn't support the stopSequences field. Remove stopSequences and try again.`
  No stop list is sent, the text tool protocol's included.
* `The stop sequence you provided at index 0 is longer than the model limit of 10 characters.`
  Only stop sequences shorter than the limit are sent.
* `This model doesn't support the temperature field. Remove temperature and try again.`
  No temperature is sent, neither the configured `temperature` nor a side call's 0.0.
* `This model doesn't support tool use.` The session moves to the text tool protocol.

**A route takes tools and drops them.** It answers HTTP 200 with no tool call, so there is
no refusal to learn from. Give that route its own protocol under `default_model=zakpick`:
`zakpick_models[...].tool_calling_mode` set to `text`. An entry that names no mode inherits
`tool_calling_mode` (ADR-0304).

**Silent fallbacks.** The gateway may answer with a model other than the one you named, at
HTTP 200. Each such pair is one warning naming both, on the streamed path and the buffered
one, read from the gateway's own headers (ADR-0305). To have it fail instead:
`ZAKCODE_EXTRA_BODY={"disable_fallbacks": true}`. It is opt-in, because a gateway as old as
1.61 refuses a body field it does not know.

**`ZAKCODE_EXTRA_BODY`** is merged into every request body. A field a route refuses by name
is dropped for the session and the call re-issued, once per refusal learned, at most three
times (ADR-0181, ADR-0303). Per-entry thinking is `zakpick_models[...].thinking`, merged
over it.

**Cost.** litellm's price map has no entry for most gateway aliases, and a streamed call
through the gateway reports no cost, so most turns cannot be priced. The footer and `/cost`
then read `unpriced`, or `at least $x, some calls unpriced` when some calls were priced,
sub-agents' buffered calls for instance; no rate is guessed (ADR-0302). With
`ZAKCODE_MAX_COST_USD` set, an unpriced call leaves that ceiling unenforceable, so the turn
stops there with `stop_reason="budget_unpriced"`, by design. `ZAKCODE_MAX_TOKENS` bounds
tokens instead, and needs no price.

The gateway's ingress cutting a long buffered call reads as a timeout naming the ingress
(ADR-0306); reasoning that exhausts the output cap is retried with twice the cap where the
window has room (ADR-0307); a window that counts the requested output against the prompt
gets a cap that fits (ADR-0308); and when reasoning fills that cap, the loop compacts before
it asks again (ADR-0310).

## Agent behavior & permissions

| Field | Env var | Default | Meaning |
| --- | --- | --- | --- |
| `skill_invocation_budget` | `ZAKCODE_SKILL_INVOCATION_BUDGET` | `0` | Max model-driven `Skill` invocations per turn, shared across the whole sub-agent tree (one counter, reset each top-level turn) — a tight bound on a runaway or cyclic skill chain. A human `/<name>` invocation is operator-controlled and never throttled. `0` = unlimited (off). |
| `skill_reentry_pointer` | `ZAKCODE_SKILL_REENTRY_POINTER` | `false` | Answer a skill's re-entry (the same skill with the same arguments, asked for again after the model has run tools on it, ADR-0196) with a short pointer instead of a second copy of the body, while the body is still whole in a tool result of the asking loop's own conversation (ADR-0430): a sub-agent is judged by its own conversation, never its parent's. Off by default: ADR-0196 delivers the body at every re-entry because a pointer there ended a perpetual loop twice, so turn this on only for a deployment that has read its model closing iterations on the pointer. If the copy has left the conversation (a compaction, an elision, a resume), the arguments differ, or the only copy came from a typed `/<skill>` or a vetoed stop's re-delivery (a user message, not a tool result), the body is delivered as before. A measurement switch, not a standing choice: it is removed once a served run has read it (ADR-0430). |
| `urgent_event_turns` | `ZAKCODE_URGENT_EVENT_TURNS` | `false` | Let a queued urgent event open a turn of its own on an idle served chat (the say consumer's fourth trigger, ADR-0498), within the consumer's bounds: at most one such turn per 10 minutes, none while the run is ending or behind a refused, limit-reached or raised turn, and none after a person pressed Stop on that chat until the person speaks again or the run starts anew. The turn is paid, and off means the behaviour before the trigger existed to the letter — events wait for the person, a nudge or the loop's own wake-up. A turn only an event opened is not activity for the idle stop. |
| `context_include_readme` | `ZAKCODE_CONTEXT_INCLUDE_README` | `true` | Fold the workspace `README.md` into the agent's project-context block, alongside the discovered `AGENTS.md` / `CLAUDE.md` / `ZAK.md` agent guides (which are always loaded). README is human-facing and can be large, so it is read only at the workspace root and bounded by the per-file/total context caps; set `false` to load only the agent guides. |
| `context_workspace_survey` | `ZAKCODE_CONTEXT_WORKSPACE_SURVEY` | `true` | Fold a capped (150 entries, depth 3), ignore-aware listing of the workspace's files into the project context, snapshotted once per session. Review lever L2 (ADR-0164); default on since its addendum (basin sampling: 6/6 vs 5/6, median turns 18 → 10 on the near-tie task). Set `false` to opt out. |
| `lean_rules` | `ZAKCODE_LEAN_RULES` | `false` | Render host-framework rules as a compact **index** (titles only) instead of full bodies, so the model pulls a rule's body on demand via `Read` when a summary is relevant. Each index line carries the rule file's path relative to the workspace root when the rule lies inside it, and the absolute path otherwise (ADR-0409). Default off (full render) for parity; set true for token-constrained deployments (e.g. a token-constrained research deployment). Only takes effect when the agent is constructed with `enable_rules=True`. |
| `max_cost_usd` | `ZAKCODE_MAX_COST_USD` | _(unset)_ | Stop the turn (and its whole sub-agent tree) once cumulative model cost in USD reaches this ceiling (`stop_reason="budget_exhausted"`). Unset = no cost bound. A call that cannot be priced (the model is not in litellm's price map and the backend reported no cost, as on a gateway's streamed calls) leaves the ceiling unenforceable, so with this set the turn stops at that call with `stop_reason="budget_unpriced"`, by design. The footer and `/cost` then read `unpriced`, or `at least $x, some calls unpriced` when some calls were priced; no rate is guessed (ADR-0302). |
| `max_tokens` | `ZAKCODE_MAX_TOKENS` | _(unset)_ | Stop the turn-tree once cumulative total tokens reach this ceiling (`stop_reason="budget_exhausted"`). Unset = no token bound. A cumulative spend guard, not a per-call output cap. |
| `completion_review_attempts` | `ZAKCODE_COMPLETION_REVIEW_ATTEMPTS` | `0` | When a turn CHANGED code (wrote a runnable file) and the model tries to finish, send it back this many times to re-read the request and verify every requirement against what is actually on disk — and finish any abandoned/failed operation — before completing. Bounded so it converges (an unbounded "don't finish until perfect" loops forever on a model that can't reach it). Scoped to **complex** (non-`quick_code`) turns under zakpick, so it never slows a simple one-line fix. `0` (default) disables it; `2` is a good value for higher autonomous quality on hard, multi-part tasks. |
| `trace_dir` | `ZAKCODE_TRACE_DIR` | _(unset)_ | If set, write a structured per-turn JSONL **decision trace** under this directory — `<session-id>/turn_<n>.jsonl` per turn (one sub-directory per session, so a restart never overwrites the previous session's turns; a sub-agent's `sub<k>-<name>_turn_<n>.jsonl` sits in its parent's session directory) recording how the loop routed and every gate/recovery intervention it fired, ending with the stop (observability; complements the session transcript; under zakpick a `classify` event records the difficulty verdict and where it came from, ADR-0429; each fresh-eyes reviewer call notes a `review` event with its verdict and whether the judge answered or failed open, ADR-0431). Best-effort: a write error never affects the turn. Unset = no trace files (the trace is still attached to the in-memory `TurnResult`/`AgentDone`). |
| `permission_mode` | `ZAKCODE_PERMISSION_MODE` | `ask` | `ask` \| `acceptEdits` \| `allow` \| `autonomous` \| `deny`. `autonomous` never prompts; catastrophic commands hard-deny. |
| `tool_trust_overrides` | `ZAKCODE_TOOL_TRUST_OVERRIDES` | `{}` | Per-tool mode overrides (JSON, tool → mode), loosen or tighten. Cannot loosen the dangerous floor in an autonomous session. |
| `subprocess_inherit_provider_keys` | `ZAKCODE_SUBPROCESS_INHERIT_PROVIDER_KEYS` | `false` | When false (default), `*_API_KEY` vars are scrubbed from bash/powershell children. |
| `dependency_gate` | `ZAKCODE_DEPENDENCY_GATE` | `true` | When true (default), a shell command that installs a package the project's manifests/lockfile don't declare (pip/uv/poetry/npm…) escalates to a prompt — and hard-denies in `autonomous`. Tighten-only; `uv sync`/`npm ci`/declared/editable installs pass through. See [SELF-REMEDIATION.md](SELF-REMEDIATION.md). |
| `denied_commands` | `ZAKCODE_DENIED_COMMANDS` | `[]` | Extra deny regexes appended to the dangerous-command blocklist (newline-separated or JSON array); tighten-only. |
| `protected_paths` | `ZAKCODE_PROTECTED_PATHS` | `[]` | Extra protected-path regexes appended to the built-in floor (`.git/`, `.env`, the venv). A write matching one escalates to a prompt — and hard-denies in `autonomous` — even under `allow`/`acceptEdits` or a grant. Tighten-only. See [SELF-REMEDIATION.md](SELF-REMEDIATION.md) Step 2. |
| `verify_command` | `ZAKCODE_VERIFY_COMMAND` | _(unset)_ | Shell command that verifies the workspace (e.g. `uv run poe check`, `pytest -q`, `npm test`). When set, a turn that **changed code** may not finish until this command passes — the harness runs it itself when it would auto-allow (allow/autonomous or a prior grant), else nudges the model; after a bounded number of attempts a still-failing turn ends `verification_failed` (degraded). Code changed by a shell command counts too, and a change after the check asks for another. A run counts only if it is the whole command, in the workspace root, with its own exit status (not `… \| tail`, `… \|\| true` or a part of it), and only once it has ended: a check that outlasts the shell tool's time limit is waited for in the background (ADR-0458). Domain-agnostic: the engine never guesses the command. Unset = no project gate (the always-on recipe gate that verifies a freshly written script still applies). |
| `verify_auto` | `ZAKCODE_VERIFY_AUTO` | `false` | When `verify_command` is unset, derive it from what the workspace declares: a `Makefile`'s `lint` / `check` / `test` targets (single-line recipes joined with `&&`; a multi-line or make-syntax recipe runs as `make <target>`), else `python -m ruff check .` from a `pyproject.toml` `[tool.ruff]` section. A workspace that declares nothing is unaffected, and a configured `verify_command` always wins. Opt-in until the pre-registered arm measures it (review lever L4). |
| `require_plan` | `ZAKCODE_REQUIRE_PLAN` | `false` | Extends the plan-first gate to **every** turn. Since ADR-0110 the gate is on by default for **deep** work (the difficulty verdict when zakpick is on, else the same length heuristic it routes on): the harness won't run a **mutating** tool (write/edit/shell) until a plan the model authored exists (the harness's own request anchor, planted at a deep turn's first action — ADR-0111 — does not count), nudges twice, then lets the action run against the anchor — never deadlocks, never runs deep work against no record. Read-only investigation is never gated, and a batch that calls `update_plan` before its first mutating call runs whole (ADR-0231). `true` applies the same gate to quick turns too; off by default because forcing a plan on trivial turns is counterproductive. |
| `tool_exposure_allow` | `ZAKCODE_TOOL_EXPOSURE_ALLOW` | `[]` | Per-task tool filter (Step 4). If non-empty, ONLY tools whose canonical name matches one of these globs are exposed to the model (and invocable). Empty = no allow restriction. Comma/space-separated or JSON. |
| `tool_exposure_deny` | `ZAKCODE_TOOL_EXPOSURE_DENY` | `[]` | Tool-name globs NEVER exposed to the model (wins over the allow list), e.g. `bash,powershell,mcp__*`. Narrows attack surface (a tool the model can't see can't be hijacked by injected content); exposure-only, never loosens the permission gate. See [SELF-REMEDIATION.md](SELF-REMEDIATION.md) Step 4. |
| `workspace_root` | `ZAKCODE_WORKSPACE_ROOT` | current dir | Root directory the agent operates within. |

## Quality engine

The small-model fan-out engine (`src/zakcode/quality/`) wired into the loop (increment 6). The quality gate and best-of-N are off by default; the review of a finished plan is on. Each seam is bounded (by `best_of_attempts` and the per-turn budget) and fail-safe. Quality calls go to the loop's own model.

| Field | Env var | Default | Meaning |
| --- | --- | --- | --- |
| `plan_review` | `ZAKCODE_PLAN_REVIEW` | `true` | Fresh eyes on a finished plan (ADR-0117): when the plan the model authored completes and the turn tries to finish, the independent critic reads the user's request against the answer AND the plan record (steps with their outcomes). A flagged gap is seeded as a harness plan step (`Reviewer flagged: …`) so the plan gate holds the turn until the model does it or cancels it with a reason. Once per turn, fail-open, one cheap judge call; never on an anchor-only board or a composed `/skill` turn. `false` restores the previous behavior. |
| `quality_gate` | `ZAKCODE_QUALITY_GATE` | `false` | Seam A: after the verifier passes, score the turn result on a rubric and refine if it falls short — runs ALONGSIDE the binary completion critic (two independent quality checks). Off = today's behavior. |
| `quality_gate_threshold` | `ZAKCODE_QUALITY_GATE_THRESHOLD` | `0.8` | Seam A ship threshold (overall rubric score, 0–1). |
| `quality_gate_dimensions` | `ZAKCODE_QUALITY_GATE_DIMENSIONS` | _(unset)_ | Seam A rubric (JSON, dimension → what to assess); unset uses a built-in code rubric. |
| `best_of_attempts` | `ZAKCODE_BEST_OF_ATTEMPTS` | `1` | Seam B: fan out N attempts at a stalled step and select the best by the verifier (`1` = off). |

## Web tools & egress

| Field | Env var | Default | Meaning |
| --- | --- | --- | --- |
| `search_backend` | `ZAKCODE_SEARCH_BACKEND` | `ddgs` | `ddgs` (free, no key) \| `tavily` (needs `TAVILY_API_KEY`) \| `searxng`. With `ddgs`, a search that no service answered (all refused or none replied) is reported as a failed search, not as "no results". |
| `searxng_url` | `ZAKCODE_SEARXNG_URL` | unset | Self-hosted SearXNG base URL (when `search_backend=searxng`). |
| `web_allowed_domains` | `ZAKCODE_WEB_ALLOWED_DOMAINS` | `[]` | When non-empty, `WebFetch` may only reach these domains (+ subdomains), enforced per redirect hop. |
| `web_fetch_confirm` | `ZAKCODE_WEB_FETCH_CONFIRM` | `false` | Escalate every `WebFetch` to a confirmation prompt (denied outright in `deny`/`autonomous`). |
| `egress_proxy` | `ZAKCODE_EGRESS_PROXY` | `false` | Route bash/powershell egress through a localhost domain-allowlisting proxy. |
| `egress_allowed_domains` | `ZAKCODE_EGRESS_ALLOWED_DOMAINS` | `[]` | Domains the egress proxy permits; empty + proxy on = deny all subprocess egress. |
| `secrets_file` | `ZAKCODE_SECRETS_FILE` | unset | JSON `name -> value` file backing `{{secret:NAME}}` substitution in `WebFetch` (see GUARDRAILS §6, "Named secrets"). Unset = feature off. A provider's key kept there under its usual name (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, …) is used for that provider's model calls in place of the one in the environment. With `ZAKCODE_OPENAI_ROUTE=relay` in the process environment, `OPENAI_BASE_URL` is a relay and `OPENAI_API_KEY` is its token, so a saved OpenAI key is left aside. |
| `secrets_usage_file` | `ZAKCODE_SECRETS_USAGE_FILE` | unset | JSONL file where names-only secret-usage events are appended (for "last used" surfacing by an orchestrator). |

## Settings ingestion (Claude Code `.claude/settings.json`)

| Field | Env var | Default | Meaning |
| --- | --- | --- | --- |
| *(none — always on)* | *(none)* | — | Workspace shell hooks ALWAYS load from `<workspace>/.claude/settings.json` + `.claude/settings.local.json` + `.zakcode/settings.json` (event names mapped; `Stop` → `TurnEnd`; dangerous commands hard-denied in autonomous mode; provider keys scrubbed from hook env). No adoption flag, prompt, or per-Agent override exists (ADR-0025): a framework whose protections ride on hooks must never silently run without them. |
| *(none — always on)* | *(none)* | — | Claude Code `permissions.{allow,deny,ask}` `Tool(pattern)` gestures ALWAYS ingest from `<workspace>/.claude/settings.json` + `settings.local.json` into the deny-first permission policy (a `deny Bash(glob)` → a command-deny pattern; a `deny Edit/Write/MultiEdit(path-glob)` → a write-only protected path, a `deny Read(path-glob)` → a protected path binding reads AND writes (verb retained, ADR-0030); path rules match the raw argument AND its workspace-resolved absolute form, so a relative spelling cannot slip past a `*/`-prefixed glob (ADR-0031); a bare-tool `deny` → an unconditional, tier-independent deny of that tool; a bare-tool `allow` → a per-tool allow mode). No flag or per-Agent override exists (ADR-0029): the workspace's `permissions` block IS the authorization posture, and — with the built-in agent-config protected class removed — the ONLY authority over `.claude/` (agents edit their own config, `CLAUDE.md`, and the settings files freely unless these rules deny it). **The safety floor always holds:** the always-on catastrophic + protected-path floor (`.env`, `.git/`, the venv) runs *before* any ingested `allow`, so a CC `allow: ["Bash(*)"]` can never auto-run `rm -rf /` or write `.env`. Unmappable gestures (e.g. `AskUserQuestion(*)`, per-pattern `allow`, a non-string or blank entry) are skipped, never mis-mapped, and logged once per Agent construction as a one-line WARNING summary bucketed by kind (the per-gesture detail is at DEBUG). Skipped only when the host injects its own `permission_policy` (the caller's full authority). |
| *(none — always on)* | *(none)* | — | Claude Code's `permissions.additionalDirectories` (an array of paths) from `<workspace>/.claude/settings.json` + `settings.local.json` + `.zakcode/settings.json` ALWAYS widens the file tools' reach: the listed directories join the roots that `--extra-root` and `Agent(extra_workspace_roots=...)` name, in the one list every file tool and every delegated child receives (ADR-0375). A leading `~` expands, a relative path resolves from the workspace root, the three files' lists join in that order with a repeat counted once, and a directory that does not exist, or that the process cannot resolve or enter, grants nothing (logged at DEBUG), and so does a path spelled as a Windows network (UNC) path, which is not looked up at all (the test reads the entry as written, so a `~` that expands to a share, or a link into one, is not caught). A `null` key is the same as none. A value that is not a list, or an entry that is not a non-blank string, is skipped and named, with its settings file and position, in a WARNING line. Read when an Agent is built, so an edit takes effect then: at the CLI's next start, `/clear` or `/resume`, and on the server's next turn (it builds an Agent for each turn, and repeats the WARNING each time). Reach, not authority: the permission policy never sees the roots, so the `..`/symlink check, the protected-path floor (`.env`, `.git/`, the venv), an ingested `deny` rule, the tool's tier and the permission mode bind inside an added directory exactly as they do in the workspace. No flag, prompt or trust dialog exists (ADR-0025, ADR-0029). |
| *(none — always on)* | *(none)* | — | The `env` object of `<workspace>/.claude/settings.json` + `settings.local.json` + `.zakcode/settings.json` (merged in that order, later file winning per name) is ALWAYS overlaid on every child the session starts — shell tool children (foreground and background), shell hooks, the run-end command, the status-line command, the framework signal/mode scripts. Strings only; a key that is not a variable name and a non-string value are skipped with a warning. It beats what the child inherited and loses to what zakcode sets for that child (`NO_COLOR`/`TERM`, the egress overlay, `CLAUDE_PROJECT_DIR`, the agent name) and to the provider-key scrub, which stays last. Re-read when a settings file changes (three stats), last good block kept on a parse error; zakcode's own process environment is never written; values are never logged. MCP servers use their own per-server `env` instead (ADR-0212) |
| *(none)* | *(none)* | — | **What a new chat offers** (ADR-0473): `"conversationStarters": {"title": "…", "text": "…", "starters": [{"label": "…", "prompt": "…"}]}` in `<workspace>/.zakcode/settings.json`, or in either of the other two settings files that hooks load from. A chat with nothing in it shows them: the web page as one button per starter, which sends its `prompt` as the chat's first message, in place of the page's own line and `brand_suggestions`; the terminal as lines to type, under its welcome box and after `/clear`. `title` and `text` may be left out, and a blank line in `text` starts a paragraph. A starter with `"each": "reviewers/*.md"`, a path in the workspace with one `*`, is offered once for every name the `*` stands for, with that name in place of `{name}` in its label and prompt; a path that ends in `/` names directories only, and a name that is not one plain word (letters, digits, `.`, `_`, `-`) is left out. The last file that declares the key decides alone; `null` declares nothing and an empty list offers nothing. A value of the wrong shape is skipped and named, with its settings file, in a WARNING line. Read on every ask, so the next new chat shows a saved change or a new file. |
| *(none)* | *(none)* | — | **How far each skill shows** (ADR-0475): Claude Code's `"skillOverrides": {"legacy-context": "name-only", "deploy": "off"}` in `<workspace>/.claude/settings.json` + `settings.local.json` + `.zakcode/settings.json`, for a skill whose `SKILL.md` one does not want to edit. `on`, the same as no entry: the skill list shows the model its name and description. `name-only`: its name alone, which leaves its room in the list's budget (ADR-0222) to the other skills; it runs as before. `user-invocable-only`: the operator alone may run it, as `disable-model-invocation: true` in the frontmatter says. `off`: it is in no list, and a call for it is refused with the reason, the operator's too. For each skill the last file with an entry decides. An entry matches a skill's name, not its triggers, and one for a skill that is not there does nothing. A value of the wrong shape is skipped and named, with its settings file, in a WARNING line and in `/skills`. Read when an Agent is built: at the CLI's start, `/clear` or `/resume`, and on the server's next turn. A session keeps the skill list it began with (ADR-0260) and is told of a skill it may no longer run. |
| `output_style` | `ZAKCODE_OUTPUT_STYLE` | `false` | Inject the active Claude Code **output style** into the system prompt. The selected style name comes from `outputStyle` in `<workspace>/.claude/settings.json` + `settings.local.json` (local overrides), and the body from `.claude/output-styles/<name>.md` (an optional `---` frontmatter block is stripped). The body is folded into the **stable, cacheable tier** — the same seam always-on rules use, just after them — so it shapes how the assistant writes while staying prompt-cache safe. The body is capped (`MAX_OUTPUT_STYLE_CHARS`, ~16 KB) so a huge style file can't blow the context window. **Fully defensive:** a missing/unknown style name or file injects nothing and never raises, and when off (or unconfigured) the system prompt is byte-identical to the no-style prompt. Off by default so a workspace carrying another runtime's output-style config doesn't silently reshape this engine's voice; per-Agent override: `Agent(enable_output_style=…)`. |

> Cross-session **memory** is not a harness concern — it is the host framework's. A host framework attaches its own
> recall/store through the generic hook/tool seams (see [`docs/PERSISTENCE-BOUNDARY.md`](PERSISTENCE-BOUNDARY.md)
> and [`docs/INTEGRATIONS.md`](INTEGRATIONS.md)); the harness ships no memory config.

## HTTP server (`zakcode webapp`)

| Field | Env var | Default | Meaning |
| --- | --- | --- | --- |
| `auth_token` | `ZAKCODE_AUTH_TOKEN` | unset | Bearer token required on every route except `/health` when set; unset = loopback-only dev (non-loopback bind needs `--insecure`). Excluded from every `model_dump()`. |
| `allowed_models` | `ZAKCODE_ALLOWED_MODELS` | `[]` | When non-empty, the only model strings a request may override to. |
| `brand_name` | `ZAKCODE_BRAND_NAME` | _(unset)_ | The name the web page shows: its tab title, its header, a new chat's title, and the message box (`Message <name>…`). Unset shows `Zak Code`. Set it in the deployment's own settings (`~/.zakcode/.env`, the workspace `.env`, or the service's environment), never in the installed page: `zakcode update` replaces the install, so an edit to the page is lost at the next update and a setting is kept. A name other than `Zak Code` is set in a plain serif, since the page's display face holds only the letters of `Zak Code`. Read once as the server starts, like the page (ADR-0350). |
| `brand_tagline` | `ZAKCODE_BRAND_TAGLINE` | _(unset)_ | The line under the name on a new chat. Unset says `Ask about this workspace — <name> can read, edit, and run things.` (`Zak` under the default name), so a name set alone leaves no other name on the page. |
| `brand_suggestions` | `ZAKCODE_BRAND_SUGGESTIONS` | _(unset)_ | A new chat's suggestion buttons, each of which fills the message box when clicked: a JSON array of strings, e.g. `["summarize this folder","draft a reply"]`. `[]` shows none; unset shows `explain this codebase`, `find a bug and fix it` and `run the tests and summarize`. |
| `run_max_duration` | `ZAKCODE_RUN_MAX_DURATION` | _(unset)_ | Wall-clock ceiling in seconds for the WHOLE run (one `zakcode webapp` process). At the cap the turn loop stops, the digest turn runs, and the server shuts itself down so a hosted vessel stops billing. A turn still running when the cap lands is interrupted, whichever door started it: a say, `POST /chat` or `POST /chat/stream` (ADR-0446). The same holds for a turn still running when the window of `run_stop_message` closes (ADR-0462). Unset = unbounded. Distinct from `request_timeout` (caps one model call) and `max_cost_usd` (caps spend) — neither can end a run that is merely idling. |
| `run_idle_timeout` | `ZAKCODE_RUN_IDLE_TIMEOUT` | _(unset)_ | Seconds without a say before the run stops itself, ending with reason `idle` (digest turn and `run_end_command` run exactly as they do for any other graceful ending). This is a **liveness clock** — time since the last CONSUMED say, re-stamped on every one — where `run_max_duration` is a **patience cap** anchored once at run start; the two answer different questions and neither is derived from the other. It bounds the case the cap cannot reach: a member who walks away mid-conversation otherwise pays the whole price they agreed to for a run that ended twenty minutes in. Not consulted while a turn is in flight (a long turn is activity) or while an ending window is open, so it never takes over an ending already open; the cap outranks it when both trip on the same beat. A `/run/stop` that lands during the idle bound's own window does not rename the run (ADR-0462); a cap found between two beats still does. Unset = no idle stop. |
| `run_consolidation_reserve` | `ZAKCODE_RUN_CONSOLIDATION_RESERVE` | `0.0` | Seconds carved **out of** `run_max_duration` (never added to it) for the final digest turn: the loop stops taking new turns at `run_max_duration - run_consolidation_reserve`, so the reserve is still on the clock when the agent is asked to wrap up. Clamped to the cap. That is the difference between a receipt and a severed stream. |
| `run_end_command` | `ZAKCODE_RUN_END_COMMAND` | _(unset)_ | Command run ONCE when the run ends — after the digest turn, before the server shuts down — with the ending as JSON on stdin: `{"event":"run_end","reason","digest","session_id","cwd"}`. Exec'd (not shelled), provider keys scrubbed from its env, bounded at 60s, fail-open: a receipt that cannot be delivered never strands the vessel. The operator's transport lives in the command (ADR-0046). |
| `run_consolidation_message` | `ZAKCODE_RUN_CONSOLIDATION_MESSAGE` | _(unset)_ | Prompt for the final digest turn, run on every graceful ending (cap-hit **and** explicit stop). Unset = no digest turn, so an unconfigured server stays exactly the plain turn-runner it was. The turn is visible in the transcript, like any other say. A chat turn that the run's end stopped on the same chat saves what it finished first; the digest waits for that for at most 5 s, which are part of its own time, and for at most half of it. A chat posted while it runs is refused with 503, for the server is about to exit (ADR-0465). |
| `run_stop_message` | `ZAKCODE_RUN_STOP_MESSAGE` | _(unset)_ | The line queued into the say inbox when `/run/stop` fires or the duration cap lands (ADR-0264). The agent reads it as a normal turn — no signal files, no subprocess calls, no dependency on the host framework's session directory layout. The line has ONE window of `run_consolidation_reserve` seconds (clamped to the cap), opened by whichever of `/run/stop`, the duration cap or the idle bound comes first; a later one never restarts it. The window bounds every turn inside it: whatever turn is still running when it closes is interrupted, the one in flight at the stop or one a later say started inside the window. A zero reserve is a zero-length window that bounds nothing, so `/run/stop` then lets the turn in flight finish; the cap still interrupts at once. DONE means the line was taken from the inbox, the turn that consumed it ended `completed` (or `recipe_stalled` or `verification_failed`: the model had finished and only the check of a script it wrote or of the project was not met, ADR-0455 and ADR-0464), and nothing is in flight; any other stop reason keeps the window open. A pending say from a human blocks the write; each beat retries, and so does each one-second watcher tick while a turn is in flight, until the window closes (ADR-0347) and never after. Retraction on grace overrun deletes only an exact match. Startup drops a stale copy of this line so a run never opens on its own ending. The ending leaves its own log lines (ADR-0383): `run ending: taken after <s>` once the slot no longer holds the line, read on every watcher tick while a turn is in flight, so a line the agent reads mid-turn reads TAKEN at the overrun and `(never taken)` means the slot still held it; and ONE `run ending: completed after <s>` when the ending completes, with `(its turn ended recipe_stalled)` or `(its turn ended verification_failed)` behind it when that check was not met. Unset = no line is queued: the cap interrupts a turn in flight at its deadline, and `/run/stop` takes no further turn but lets the turn in flight finish. ZAKCODE_RUN_STOP_AGENT, the setting this replaced, is no longer read (ADR-0374): a run still wired with it alone is a run with no ending configured, so it also restarts into a newer build once idle (ADR-0333), and the server logs a warning at start. |

There is deliberately **no auto-extend knob.** A bounded run is a price agreed up front;
a run that can quietly extend itself is a bill-shock machine, and the failure is silent —
you learn the cap did not hold when the invoice arrives. See ADR-0039.

`run_idle_timeout` is not that knob, and the difference is one-directional rather than a
matter of degree: it can only ever end a run EARLIER. It cannot lengthen one, cannot
re-stamp `run_max_duration`, and a misconfiguration costs a conversation rather than an
invoice — the exact inverse of the failure the ruling above protects against. It also sits
strictly inside the host's own reaper rather than replacing it: an environment server stops
an idle vessel through the seeded file world's tick at roughly 33 minutes, nothing here
touches that dial, and that bound remains the backstop.

A `run_stop_message` that is refused as a command before its turn (a skill no person may invoke, a body
that cannot be read) ends the run's wait as soon as nothing is in flight, with the reason in a warning
and no `run ending: completed` line: no turn will ever act on it (ADR-0457). So does a line whose own
turn failed when the spend gate's cap, as the host pushed it, is spent, since every later turn is
refused too: the log says `run ending: not completed after <s>` with how that turn ended (ADR-0500).

**Learned refusals last one turn here.** The server builds a new agent, and so a new
provider, for each turn: each `POST /chat` and `POST /chat/stream`, and each say a served
run takes. `POST /complete` builds its own provider too. So what a provider learns from a
route's refusal lasts that turn, where the CLI keeps it for the session: the switch to the
text tool protocol, `reasoning_effort` set to `none` for a call with tools, a dropped
`temperature` or stop list, a stop length limit, a field refused by name (ADR-0181,
ADR-0188, ADR-0296, ADR-0303). The next turn learns it again, one refused request each. A
route that refuses tool use can skip that request by taking the text protocol from the
start: `tool_calling_mode` set to `text`, or `zakpick_models[...].tool_calling_mode` for
one entry (ADR-0304).
