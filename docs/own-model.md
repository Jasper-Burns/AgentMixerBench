# Your own model: details

More on [Use your own model](../README.md#use-your-own-model) in the README.

Each reply may use up to 4,096 output tokens, as in the paper. A model that reasons spends part of that limit on reasoning, and a reply that reaches the limit stops mid-sentence. Such a reply is scored as it is. Each turn in `transcript.json` keeps its `finishReason` (`length` for a reply cut off).

On OpenRouter, a model outside the paper goes to whichever provider OpenRouter picks for each request, so one conversation can use several providers. Each turn in `transcript.json` records its `provider` when OpenRouter reports it. The paper’s models are pinned to the providers in `configs/models.toml`.

Load a local agent model with a context of at least 32,000 tokens. A 20-turn conversation needs about 16,000 tokens, and the judge’s prompts need about 15,000. Local servers often load models with a context of 4,000 or 8,000 tokens. In LM Studio, `lms ps` shows the loaded context in its `CONTEXT` column, and `lms load <model> --context-length 32768` loads a model with enough. Set `AGENT_MODEL` to the identifier that `lms ps` shows for the loaded model. A local judge needs more. The match and disclosure passes each ask for up to 128,000 output tokens, as in the paper’s runs, on top of a prompt of about 15,000 tokens. Some servers, such as vLLM, refuse a request whose prompt and output limit together exceed the context. Serve a local judge with a context of at least 144,000 tokens, or lower `JUDGE_MAX_TOKENS` (see [Credit for the judge](judge.md#credit-for-the-judge)).

A local model that reasons before it answers can take longer than 180 seconds per reply, the default limit and the one the paper’s runs used. Raise `AGENT_TIMEOUT` or `JUDGE_TIMEOUT` in `.env`, for example to 1200 seconds.
