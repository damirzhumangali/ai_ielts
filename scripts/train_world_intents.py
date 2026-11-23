"""Train from authored intent annotations. No question has an answer or a real place as its target."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from world_intents import MODEL, fit

SEEDS = {
    "currency": [
        "which currency is used", "what money do people spend", "what cash should I carry",
        "what are the local coins and banknotes", "which currency should I bring to pay",
        "what kind of money would a visitor need", "what do locals pay with", "what is the local currency called",
        "is the currency the same in @ and @", "do they have a common currency", "in which currency are prices shown",
        "where is this currency used", "who uses this currency", "what is the name of their money",
    ],
    "capital": [
        "what is the capital city", "which city serves as the capital", "what do they call the capital",
        "what city is the seat of government", "can you name its capital", "what city is their national capital",
        "which country has @ as its capital", "whose capital is @", "the capital belongs to which country",
        "what is its capital called", "what city is the country's capital", "where is the national capital",
    ],
    "continent": [
        "on which continent is it", "which continent would I be on", "what continent would I visit",
        "which continent does it belong to", "what continent are they part of", "what part of the world",
        "which continent is home to it", "are they on the same continent", "which continent contains both",
        "which continent is this country on", "what continent will I land in",
    ],
    "location": [
        "which country is that in", "which nation am I visiting", "what country would I be in",
        "what country will I arrive in", "which country is home to this city", "where is this city located",
        "which nation does this capital belong to", "where in the world is this place",
        "which country contains this city", "where would I be", "in which country would I land",
    ],
    "size": [
        "which country covers more area", "which covers less ground", "which takes up the most space",
        "which one is geographically bigger", "which country is larger in size", "which is smaller on a map",
        "which has the greater surface area", "which has less area", "compare their sizes",
        "which occupies more territory", "which covers the smaller area", "which has the most land",
    ],
    "border": [
        "which countries share a border", "are they next to each other", "do their borders touch",
        "are they neighboring countries", "is there a land border between them", "which countries are its neighbors",
        "which countries does it border", "do they have a common border", "are their territories adjacent",
    ],
    "other": [
        "how much money do I need for a week", "what is the exchange rate", "where can I buy a train ticket",
        "which neighborhood should I stay in", "which country has more people", "what is the weather like",
        "when will our plane arrive", "is it safe today", "how many people live in the capital",
        "why is it the capital", "what language do people speak", "which coins are rare",
        "how do I learn to speak there", "what should I buy", "what does money mean",
        "how much is a cup of coffee", "why is the continent so dry", "how are borders decided",
    ],
}
if __name__ == "__main__":
    from itertools import product
    examples = {label: [prefix + q + suffix for q, (prefix, suffix) in product(items, [
        ("", ""), ("please tell me ", " in @"), ("if I visit @ ", ""), ("I am reading about @ ", ""),
        ("when comparing @ and @ ", ""), ("", " while visiting @"), ("", " between @ and @"),
    ])] for label, items in SEEDS.items()}
    fit(examples, MODEL)
