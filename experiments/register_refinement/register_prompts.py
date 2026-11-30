"""
Register-family definitions and the tagging prompt used for the development-pool diagnosis.

register_templates.py is written from FAMILIES; tag_register.py uses TAGGING_PROMPT.
"""

FAMILIES = {
    "first_person": "First-person state: the speaker describes their own situation, location, activity "
                    "or need instead of issuing a command; the requested action is implied by what they say about themselves.",
    "explanatory": "Explanatory / causal: the speaker states a condition, problem or reason about the lights "
                   "or the room that implies the desired action, optionally followed by the action.",
    "colloquial": "Colloquial verbs: a direct command that uses an informal or idiomatic action verb or phrase "
                  "instead of a standard one such as turn on, turn off, dim, brighten, set or change.",
    "indirect": "Indirect / polite: a polite or hedged request phrased as a question or a softened request "
                "(for example starting with could you, would you mind, or do you think you could).",
    "imperative": "Direct imperative: a plain, direct command using a standard action verb "
                  "(turn on, turn off, switch, dim, brighten, set, change). Used as the same-register quantity control.",
}

TAGGING_PROMPT = """You are an annotator for a smart-home voice command study.
Classify the phrasing style of the user command below into exactly one register family.

Register families:
- first_person: the speaker describes their own situation, location, activity or need; the action is implied rather than commanded
- explanatory: the speaker states a condition, problem or reason about the lights or the room that implies the action, with or without the action itself
- indirect: a polite or hedged request phrased as a question or softened request (could you, would you mind, can you please)
- colloquial: a direct command that uses an informal or idiomatic action verb instead of a standard one
- imperative: a plain direct command using a standard action verb (turn on, turn off, switch, dim, brighten, set, change)
- other: none of the above, or too fragmentary to decide

If several families apply, choose the first one that applies in this order: first_person, explanatory, indirect, colloquial, imperative, other.

Command: "{utterance}"

Format your response as a JSON object with one field:
- "family": one of first_person, explanatory, indirect, colloquial, imperative, other

Return ONLY the JSON object, with no additional text.
"""
