"""Authored learner utterances for word n-gram training in the English tutor."""


def _frames(values, *patterns):
    for value in values:
        for pattern in patterns:
            yield pattern.format(value)


def _introductions():
    names = ("Alex", "Anna", "Ben", "Daniel", "Emma", "Grace", "James", "Julia",
             "Kate", "Lucy", "Michael", "Oliver", "Rose", "Sam")
    cities = ("Astana", "Berlin", "Boston", "Chicago", "Dublin", "London", "Madrid",
              "Manchester", "New York", "Ottawa", "Paris", "Rome", "Sydney", "Tokyo")
    yield from _frames(names,
        "Hi, I'm {}.", "My first name is {}.", "You can call me {}.", "I go by {}.",
        "My friends call me {}.", "Did I tell you my name is {}?", "Is your name {}?",
        "Nice to meet you, {}.", "Do you remember {}?", "I met {} at school.")
    yield from _frames(cities,
        "I grew up in {}.", "I was born in {}.", "I come from {}.", "I live in {} now.",
        "I'm studying in {}.", "I used to live in {}.", "I want to visit {}.",
        "I'd like to travel to {}.", "Have you been to {}?", "Do you know anyone in {}?",
        "What's it like in {}?", "How far is {} from here?")
    family = ("brother", "sister", "mother", "father", "cousin", "aunt", "uncle", "friend")
    for i, name in enumerate(names):
        city = cities[(3*i + 2) % len(cities)]
        yield f"I'm {name} and I'm from {city}."
        yield f"My name is {name} and I study in {city}."
        for offset in (0, 3):
            relative = family[(i + offset) % len(family)]
            yield f"My {relative}'s name is {name}."
            yield f"My {relative} lives in {city}."
            yield f"I visited my {relative} in {city}."
    yield from _frames(family,
        "What's my {}'s name?", "Do you remember where my {} lives?",
        "I spent the weekend with my {}.", "I'm going to visit my {}.",
        "I practice English with my {}.", "Would you like to meet my {}?")
    for animal, pet_names in (("dog", ("Max", "Buddy", "Lucky", "Bella")),
                              ("cat", ("Oscar", "Molly", "Lily", "Charlie")),
                              ("rabbit", ("Clover", "Daisy", "Pepper", "Coco"))):
        for name in pet_names:
            yield f"My {animal} is called {name}."
            yield f"I have a {animal} named {name}."
            yield f"Did I tell you about {name}, my {animal}?"
        yield f"Can you remember the name of my {animal}?"
        yield f"How old did I say my {animal} was?"


def _interests():
    activities = ("reading", "swimming", "cooking", "hiking", "drawing", "dancing",
                  "singing", "running", "traveling", "taking photos", "writing stories",
                  "playing chess", "playing tennis", "watching films", "listening to music")
    yield from _frames(activities,
        "I enjoy {}.", "I really like {}.", "My hobby is {}.", "I just started {}.",
        "I'm interested in {}.", "Do you enjoy {}?", "How did you get into {}?",
        "I've always loved {}.", "I don't like {} very much.", "What do you like about {}?",
        "I'd like to try {}.", "I spend my weekends {}.")
    foods = ("rice", "pasta", "fish", "bread", "soup", "fruit", "chocolate", "cheese",
             "eggs", "chicken", "salad", "ice cream")
    yield from _frames(foods,
        "Do you like {}?", "I really like {}.", "I don't eat {}.", "My favorite food is {}.",
        "Could I have some {}?", "Would you like some {}?", "Do you have any {}?",
        "I usually buy {} at the market.")
    colors = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white")
    yield from _frames(colors,
        "My favorite color is {}.", "Can I get this in {}?", "Do you have one in {}?",
        "I like the {} one.", "Is the {} one yours?", "I'd prefer a {} shirt.")
    moods = ("happy", "tired", "excited", "worried", "nervous", "relaxed", "sleepy",
             "hungry", "bored", "sad", "confident", "busy")
    yield from _frames(moods,
        "I'm feeling {} today.", "I felt {} yesterday.", "I'm a little {}.",
        "What makes you feel {}?", "Do you ever feel {}?", "I sometimes feel {} at school.")
    for a, b in (("tea", "coffee"), ("summer", "winter"), ("rice", "pasta"), ("reading", "writing"),
                 ("cats", "dogs"), ("tennis", "football"), ("red", "blue"), ("hiking", "swimming")):
        for left, right in ((a, b), (b, a)):
            yield f"I prefer {left} to {right}."
            yield f"Do you like {left} or {right} better?"
            yield f"I like {left} more than {right}."


def _routines_and_study():
    plans = ("cook dinner", "read a book", "take a walk", "play basketball", "visit my parents",
             "meet a friend", "study English", "go shopping", "watch a film", "ride my bike",
             "go to the park", "paint a picture", "practice the piano", "write a letter")
    yield from _frames(plans,
        "I'm going to {}.", "I plan to {} this weekend.", "Can we {} tomorrow?",
        "Do you want to {}?", "I'd like to {} after school.", "I often {} on Sundays.",
        "I usually {} in the afternoon.", "I don't have time to {} today.")
    events = ("went for a walk", "made dinner", "worked late", "met a friend", "read a story",
              "bought a ticket", "saw a film", "called my parents", "played chess",
              "studied at home", "visited a museum", "took the bus")
    yield from _frames(events,
        "Yesterday I {}.", "I {} this morning.", "We {} last weekend.",
        "After lunch I {}.", "My friend and I {}.", "Do you remember what happened when I {}?")
    subjects = ("English", "French", "math", "history", "science", "music", "art", "geography")
    yield from _frames(subjects,
        "I'm studying {}.", "I want to get better at {}.", "My favorite subject is {}.",
        "Do you study {}?", "I have a class in {} today.", "How can I improve at {}?",
        "I like learning about {}.", "Could you help me with {}?")
    skills = ("speaking", "listening", "reading", "writing", "grammar", "pronunciation",
              "spelling", "vocabulary")
    yield from _frames(skills,
        "I want to improve my {}.", "How can I practice {}?", "Can you help me with {}?",
        "What's a good way to practice {}?", "I find {} difficult.", "I'm working on my {}.",
        "Could we work on {} today?", "I'd like some advice about {}.")
    purposes = ("travel abroad", "talk to new people", "study abroad", "get a better job",
                "read books in English", "understand films", "speak to customers",
                "visit my cousins", "make new friends", "work in a hotel")
    yield from _frames(purposes,
        "I'm learning English because I want to {}.", "I'd like to {}.",
        "I need better English to {}.", "It would be nice to {}.")
    times = ("before school", "after breakfast", "after work", "in the evening",
             "on weekends", "during my lunch break", "on the bus", "every morning")
    yield from _frames(times,
        "I study English {}.", "I listen to music {}.", "I usually read {}.",
        "I have time to practice {}.", "We could practice {}.")


def _places_and_time():
    places = ("station", "airport", "bank", "library", "market", "museum", "school",
              "cafe", "hotel", "bookshop", "park", "hospital")
    yield from _frames(places,
        "How can I get to the {}?", "Where's the nearest {}?", "Is the {} near here?",
        "Could you tell me where the {} is?", "Which bus goes to the {}?",
        "Can we meet outside the {}?", "How far away is the {}?", "Is the {} on this street?")
    shops = ("museum", "market", "library", "bookshop", "bakery", "bank", "cafe", "shop")
    yield from _frames(shops,
        "What time does the {} open?", "When does the {} close?", "Is the {} open today?",
        "Is the {} closed on Sundays?", "Do you know when the {} opens?",
        "What are the opening hours of the {}?", "Was the {} open yesterday?")
    days = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    yield from _frames(days,
        "Is it {} today?", "Can we meet on {}?", "I'm free on {}.", "What time on {}?",
        "I have an English lesson on {}.", "The class starts next {}.", "How about {} afternoon?")
    hours = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
    yield from _frames(hours,
        "It's half past {}.", "Is it {} o'clock?", "It's a quarter past {}.",
        "Can we meet at {}?", "The lesson starts at {}.", "The train leaves at {}.",
        "I have an appointment at {}.", "I think it closes at {}.")
    for country, capital in (("Canada", "Ottawa"), ("France", "Paris"), ("Germany", "Berlin"),
                             ("Italy", "Rome"), ("Japan", "Tokyo"), ("Spain", "Madrid"),
                             ("Kazakhstan", "Astana"), ("Australia", "Canberra"),
                             ("the United Kingdom", "London"), ("Ireland", "Dublin")):
        yield f"What's the capital of {country}?"
        yield f"Which city is the capital of {country}?"
        yield f"What is the capital city of {country}?"
        yield f"Is {capital} the capital of {country}?"
        yield f"Have you ever visited {country}?"
        yield f"I want to visit {capital}."


def _words_and_numbers():
    words = ("library", "ticket", "reservation", "receipt", "hometown", "appointment",
             "affordable", "curious", "fluent", "awkward", "borrow", "lend", "commute",
             "travel", "neighbor", "menu", "station", "entrance", "change", "journey",
             "luggage", "platform", "suitcase", "quiet", "delicious", "polite", "improve")
    yield from _frames(words,
        "What does {} mean?", "How do you say {}?", "What is the meaning of {}?",
        "How do you pronounce {}?", "Could you explain the word {}?", "How do you spell {}?",
        "Can you use {} in a sentence?", "Is there another word for {}?")
    numbers = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
               "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
               "eighteen", "nineteen", "twenty")
    # Rotate the other operand. Each number occurs on either side of each
    # operation without filling the corpus with the full multiplication table.
    for i, left in enumerate(numbers):
        for k, op in enumerate(("plus", "minus", "times", "divided by")):
            right = numbers[(7*i + 3*k + 1) % len(numbers)]
            yield f"What is {left} {op} {right}?"
            yield f"What's {right} {op} {left}?"


def _conversation():
    topics = ("your family", "your hometown", "your favorite food", "your hobbies", "your day",
              "your weekend", "your plans", "your work", "your school", "your interests")
    yield from _frames(topics,
        "Tell me about {}.", "What can you tell me about {}?", "Can I ask about {}?",
        "I'd like to hear about {}.", "Could you tell me more about {}?", "What about {}?")
    # Direct and embedded questions need different English word order.
    questions = (
        ("what your name is", "what's your name"), ("where you live", "where do you live"),
        ("how you're feeling", "how are you feeling"), ("what you do", "what do you do"),
        ("what you like to read", "what do you like to read"), ("what time it is", "what time is it"),
        ("what day it is", "what day is it"), ("where we're going", "where are we going"),
        ("how you learn English", "how do you learn English"), ("what this means", "what does this mean"),
        ("how much it costs", "how much does it cost"), ("where I can sit", "where can I sit"),
        ("when the train leaves", "when does the train leave"), ("how to say that", "how do I say that"),
    )
    for indirect, direct in questions:
        yield direct[0].upper() + direct[1:] + "?"
        yield "Excuse me, " + direct + "?"
        yield "Could you tell me " + indirect + "?"
        yield "Do you know " + indirect + "?"
    requests = ("say that again", "repeat the question", "speak more slowly", "give me an example",
                "ask another question", "explain that word", "help me practice", "spell that for me",
                "remind me what I said", "show me how to say it", "start again", "stop listening")
    yield from _frames(requests, "Please {}.", "Could you {}?", "Can you {}?")
    yield from ("Yes.", "No.", "That's right.", "Try again.", "Stop listening.", "Go ahead.",
                "I didn't quite catch that.", "I meant something else.", "What was the question?",
                "Could I try again?", "Let me think.", "Give me a moment.", "Did I say that correctly?",
                "I don't understand.", "I'm not sure.", "Thanks for explaining.", "And you?",
                "What about me?", "How about you?", "Do you remember my answer?")


def training_examples() -> tuple[str, ...]:
    """Return unique authored training lines in reproducible order."""
    groups = (_introductions(), _interests(), _routines_and_study(), _places_and_time(),
              _words_and_numbers(), _conversation())
    return tuple(dict.fromkeys(line for group in groups for line in group))
