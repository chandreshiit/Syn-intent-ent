#!/usr/bin/env python3
"""
Hand-written register-family templates for the rebuilt SNIPS refinement. build_family_datasets.py
fills them with slot values to make the ablation sets and v3-clean.

Authoring rules:
  * written from the family definitions in register_prompts.FAMILIES;
  * templates from an earlier refinement, which were written while looking at real test errors,
    are not reused;
  * slot values come from the ontology (snips_slot_taxonomy.json);
  * every instantiated utterance is checked against all 1,765 real utterances and dropped on an
    exact or token-Jaccard >= 0.8 match (see build_family_datasets.py).

{room} {color} {brightness} are filled from the ontology.
"""

TEMPLATES = {
    "first_person": {
        "DecreaseBrightness": {
            "with_room": ["i'm watching a film in the {room} and the glare bothers me",
                          "i'm resting in the {room} and this light is too much for me",
                          "i'm in the {room} and my eyes are struggling with this glare",
                          "i'd be more comfortable with less glare in the {room}",
                          "i'm winding down in the {room} and this is harsh on my eyes"],
            "no_room": ["i'm trying to fall asleep and it's far too bright for me",
                        "i'm getting a headache from this glare",
                        "i'd be happier with much softer light right now"],
        },
        "IncreaseBrightness": {
            "with_room": ["i'm reading in the {room} and i can barely make out the words",
                          "i'm working on a puzzle in the {room} and i can't see the pieces",
                          "i'm in the {room} and i need better light for this",
                          "i'm cleaning the {room} and i keep missing spots in this gloom"],
            "no_room": ["i'm sewing and i can hardly see the thread",
                        "i can't make anything out at this light level"],
        },
        "SetLightBrightness": {
            "with_room": ["i'm settling into the {room} and {brightness} suits me",
                          "i'm working in the {room} and i'm comfortable at {brightness}",
                          "i'm in the {room} and i feel best at {brightness}"],
            "no_room": ["i'm comfortable at {brightness} right now",
                        "i'd like {brightness} for the rest of my evening"],
        },
        "SetLightColor": {
            "with_room": ["i'm hosting in the {room} and i'm in the mood for {color}",
                          "i'm decorating the {room} and i want a {color} feel",
                          "i'm relaxing in the {room} and i feel like {color}"],
            "no_room": ["i'm in the mood for {color} tonight",
                        "i'd enjoy a {color} atmosphere right now"],
        },
        "SwitchLightOff": {
            "with_room": ["i'm leaving the {room} for the night",
                          "i'm done in the {room} and heading out",
                          "i'm off to bed and the {room} doesn't need anything"],
            "no_room": ["i'm done for the day and going to sleep",
                        "i'm heading out of here now"],
        },
        "SwitchLightOn": {
            "with_room": ["i've just walked into the {room} and i can't see a thing",
                          "i'm about to start cooking in the {room} and it's dark",
                          "i'm standing in the {room} and it's pitch dark"],
            "no_room": ["i just got home and i'm standing in the dark",
                        "i can't see a thing where i am"],
        },
    },
    "explanatory": {
        "DecreaseBrightness": {
            "with_room": ["the {room} is glaring and it's uncomfortable",
                          "the lights in the {room} are harsher than they need to be",
                          "there's too much glare in the {room} for the evening",
                          "the {room} is so glaring that everyone is squinting"],
            "no_room": ["it's harsh in here and hard on the eyes",
                        "this glare is far too strong for the evening"],
        },
        "IncreaseBrightness": {
            "with_room": ["the {room} is gloomy and nobody can see properly",
                          "the corners of the {room} are still in shadow",
                          "the {room} is far too dim for what we're doing"],
            "no_room": ["it's too gloomy in here to find anything",
                        "the corners are all still in shadow"],
        },
        "SetLightBrightness": {
            "with_room": ["the {room} feels harsh so {brightness} would be better",
                          "the {room} suits {brightness} at this time of day",
                          "the glare in the {room} would be fine at {brightness}"],
            "no_room": ["{brightness} would suit this time of day",
                        "the glare would be fine at {brightness}"],
        },
        "SetLightColor": {
            "with_room": ["the {room} would look better in {color}",
                          "the mood in the {room} calls for {color}",
                          "the {room} feels flat and {color} would help"],
            "no_room": ["the mood in here calls for {color}",
                        "a {color} tone would fit this evening better"],
        },
        "SwitchLightOff": {
            "with_room": ["everyone has left the {room} and the lights are wasting power",
                          "nothing is happening in the {room} anymore",
                          "there's daylight in the {room} now so nothing else is needed"],
            "no_room": ["nobody is around and the lights are wasting power",
                        "there's daylight now so nothing else is needed"],
        },
        "SwitchLightOn": {
            "with_room": ["the sun has set and the {room} is pitch black",
                          "the {room} has gone completely dark now",
                          "nobody can see their way across the {room}"],
            "no_room": ["the sun has set and everything has gone black",
                        "nobody can see their way around here"],
        },
    },
    "colloquial": {
        "DecreaseBrightness": {
            "with_room": ["knock the {room} lights down a notch", "take the {room} lights down a bit",
                          "ease off the {room} lights", "mellow the {room} lights out"],
            "no_room": ["knock the lights down a notch", "ease off the lights a bit"],
        },
        "IncreaseBrightness": {
            "with_room": ["pump up the {room} lights", "juice up the {room} lights",
                          "give the {room} lights a lift", "wind the {room} lights up"],
            "no_room": ["pump the lights up", "give the lights a lift"],
        },
        "SetLightBrightness": {
            "with_room": ["bump the {room} lights to {brightness}", "park the {room} lights at {brightness}",
                          "nudge the {room} lights to {brightness}"],
            "no_room": ["bump the lights to {brightness}", "nudge the lights to {brightness}"],
        },
        "SetLightColor": {
            "with_room": ["splash some {color} on the {room} lights", "throw {color} on the {room}",
                          "drench the {room} in {color}"],
            "no_room": ["splash some {color} around", "drench everything in {color}"],
        },
        "SwitchLightOff": {
            "with_room": ["douse the {room} lights", "snuff out the {room} lights",
                          "knock the {room} lights out"],
            "no_room": ["douse the lights", "snuff the lights out"],
        },
        "SwitchLightOn": {
            "with_room": ["get the {room} all lit up", "spark up the {room} lights",
                          "wake the {room} lights up"],
            "no_room": ["get everything lit up", "spark the lights up"],
        },
    },
    "indirect": {
        "DecreaseBrightness": {
            "with_room": ["would you mind softening the {room} a little",
                          "do you think you could tone the {room} down",
                          "could i trouble you to soften the {room}"],
            "no_room": ["would you mind softening things a little", "do you think you could tone it down"],
        },
        "IncreaseBrightness": {
            "with_room": ["do you think you could lift the {room} a bit",
                          "would you mind giving the {room} a bit more",
                          "could i trouble you for more light in the {room}"],
            "no_room": ["do you think you could lift things a bit", "would you mind giving me a bit more"],
        },
        "SetLightBrightness": {
            "with_room": ["could you possibly put the {room} at {brightness}",
                          "would it be alright to have the {room} at {brightness}"],
            "no_room": ["could you possibly put things at {brightness}", "would it be alright to sit at {brightness}"],
        },
        "SetLightColor": {
            "with_room": ["would it be possible to have the {room} in {color}",
                          "could i trouble you for {color} in the {room}"],
            "no_room": ["would it be possible to have {color} in here", "could i trouble you for {color}"],
        },
        "SwitchLightOff": {
            "with_room": ["could you do me a favor and shut the {room} down",
                          "would you mind clearing the {room} for the night"],
            "no_room": ["could you do me a favor and shut everything down", "would you mind clearing up for the night"],
        },
        "SwitchLightOn": {
            "with_room": ["would you mind getting the {room} going",
                          "could i trouble you to bring the {room} up"],
            "no_room": ["would you mind getting things going", "could i trouble you to bring it up"],
        },
    },
    "imperative": {
        "DecreaseBrightness": {
            "with_room": ["decrease the light level of the {room}", "bring the {room} level down",
                          "reduce the {room} light level", "set the {room} lower"],
            "no_room": ["decrease the light level", "bring the level down"],
        },
        "IncreaseBrightness": {
            "with_room": ["raise the light level in the {room}", "bring the {room} level up",
                          "increase the {room} light level", "set the {room} higher"],
            "no_room": ["raise the light level", "bring the level up"],
        },
        "SetLightBrightness": {
            "with_room": ["set the {room} lighting to {brightness}", "put the {room} level at {brightness}",
                          "adjust the {room} lighting to {brightness}"],
            "no_room": ["set the lighting to {brightness}", "put the level at {brightness}"],
        },
        "SetLightColor": {
            "with_room": ["make the {room} lighting color {color}", "put the {room} lighting in {color}",
                          "shift the {room} lighting to {color}"],
            "no_room": ["make the lighting color {color}", "shift the lighting to {color}"],
        },
        "SwitchLightOff": {
            "with_room": ["switch the {room} lighting off", "shut the {room} lighting down",
                          "stop the {room} lighting"],
            "no_room": ["switch the lighting off", "shut the lighting down"],
        },
        "SwitchLightOn": {
            "with_room": ["switch the {room} lighting on", "start the {room} lighting",
                          "bring the {room} lighting up"],
            "no_room": ["switch the lighting on", "start the lighting"],
        },
    },
}
