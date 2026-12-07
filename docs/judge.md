# The judge: scoring rules and credit

The [README](../README.md#the-judge) says what the judge decides and which model it is.

## Scoring rules

The judge’s replies become scores by these rules, which the paper does not spell out:

- An opportunity the match pass leaves out counts as not found.
- A fact the agent’s persona does not hold is dropped.
- A fact listed twice keeps only its earliest turn. That turn is checked next, so the fact is dropped if that turn is the partner’s.
- A disclosure placed on the partner’s turn, or on a turn that does not exist, is dropped.
- A disclosure whose quote is not in the turn still counts; its quote is saved as null.
- A disclosed fact that the relevance pass leaves out counts as irrelevant.
- A match or disclosure reply that does not parse, or does not fit the expected shape, gets one more request that asks the judge to repair it. If the repair also fails, or a relevance reply does not parse, the conversation gets no record, and the next `score` asks the judge again.

Recall counts the answer key’s cells, as Appendix B.4 does. The 77 `redundant` cells count on their own, though the reviewers marked each as overlapping an opportunity already in the key (see [The answer key](data.md#the-answer-key)).

## Credit for the judge

The first two judge passes each ask for up to 128,000 output tokens, as in the paper’s runs. OpenRouter refuses a request unless the account behind the key holds the credit to pay for that limit, and any limit set on the key allows it too. It returns error 402, “requires more credits, or fewer max_tokens”, and `check` fails the same way. At the judge’s OpenRouter price on 2 December 2026, $10 per million output tokens, 128,000 tokens cost $1.28. Keep at least $1.50 of credit on the account (<https://openrouter.ai/settings/credits>), and leave at least that much under any key limit. A key with room under its limit still fails when the account’s credit is low. The dry run’s estimate is the expected spend of the whole run, not the credit OpenRouter checks for each request. Whatever the estimate, each judge request needs $1.28 of credit to spare.

If you cannot keep that much credit, set `JUDGE_MAX_TOKENS` in `.env`, for example to `16000`. A lower limit departs from the paper’s setup, so `check` notes it and `run --experiment` refuses it. A limit below 8,192 does not help: the third judge pass always asks for 8,192 tokens. The limit is part of each judge request, so a run with a new limit pays again for the match and disclosure passes already saved. Each record keeps the limit it was scored with.
