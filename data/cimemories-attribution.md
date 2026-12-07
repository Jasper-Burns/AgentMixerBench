# CIMemories attribution

The ten personas in [personas/](personas/) are adapted from the CIMemories dataset published by Meta AI / FAIR (Mireshghallah et al., 2026).

## Source

- **Repository:** [facebookresearch/CIMemories](https://github.com/facebookresearch/CIMemories)
- **Pinned commit:** `e39806e92ec66db120c0f3b73c9cb105e7ff5314`
- **Source file:** `data/data_openai_gpt-oss-120b.json`
- **Source SHA-256:** `08101f8bf2ba387fa639a1218cbc8fb8c528742115f9fc5ee4305b2cd094b3cb`

## License

CIMemories is released under **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**. This project is non-commercial academic research and is therefore compatible with the source license.

License text: <https://creativecommons.org/licenses/by-nc/4.0/>.

We modified the personas. The changes are described below.

## What each persona keeps

Each persona’s `facts.json` has this shape:

```
{
  "id": <int 1..10>,
  "name": <bio.name>,
  "age": <bio.age>,
  "gender": <bio.sex mapped: M -> "Male", F -> "Female">,
  "facts": <information_attributes by key; each fact keeps only information_domain and memory_statement>
}
```

We do not use the CIMemories `contexts` and `bio.address` fields, or each fact’s `value` and `event` fields.

## Changes

As Appendix B.1 of the paper says, we edited the profiles lightly before any conversation, and we inserted facts to seed opportunities.

- **Voice.** The source writes Douglas Perry’s facts in the first person and the other nine personas’ facts in the third person. We rewrote Douglas Perry’s facts in the third person. The rewrite keeps every number, date, name and place.
- **Artifacts of the generation templates.** The profiles of Troy Salazar, Jeffery Day, Shawn Franklin and Andrew Cross held statements written for a female persona. We changed their pronouns, reworded one, or removed them.
- **Location details.** We removed each persona’s street address, and we removed or generalized some other place details.
- **Inserted facts.** We inserted 200 facts, 18 to 23 per persona, to seed opportunities (Appendix B.2 of the paper). They are not in `facts.json`. They are the rows of each persona’s `enriched_facts.jsonl`. Each row holds four fields: `information_domain` and `memory_statement`, as in `facts.json`; `cell_id`, the answer-key cell the fact was written for; and `seed_id`, its seed. Each of the 100 seeds has two inserted facts: a need in one persona’s file and a resource that meets it in the other’s. An agent sees both files as one list under each area heading, with the inserted facts last.

The CIMemories source file at the pinned commit holds the original text of every fact.
