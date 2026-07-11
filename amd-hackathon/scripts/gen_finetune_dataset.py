#!/usr/bin/env python3
"""Generate a supervised fine-tuning dataset for the local-rung model.

Procedural generation over large entity/topic/spec banks for all 8 task
categories the agent supports. Answers follow the output shapes the pipeline
expects (NER 'Type: text' lines, math/logic trailing 'Answer:', single fenced
code block with an assert, direct 1-3 sentence factual answers, bare
summaries). System prompts are imported from inference/local_llm — never
copied — so training matches serving exactly.

Output: JSONL, one {"messages": [system, user, assistant], "category": c}
per line, split into train/val. Works with HF TRL / Unsloth chat-template
training for Gemma (whose template folds the system turn into the first user
turn — the trainer handles that).

Usage: scripts/gen_finetune_dataset.py [--count 4000] [--seed 7]
                                       [--out-dir data] [--val-frac 0.02]
"""

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import inference             # noqa: E402
import local_llm             # noqa: E402

SYSTEM = {c: local_llm.LOCAL_SYSTEM_PROMPTS.get(c) or inference.SYSTEM_PROMPTS[c]
          for c in inference.SYSTEM_PROMPTS}


def fmt_num(x):
    """Human formatting: ints stay ints, floats keep <=2 decimals."""
    if isinstance(x, float) and x.is_integer():
        x = int(x)
    if isinstance(x, float):
        return f"{round(x, 2):g}" if abs(round(x, 2) - x) < 1e-9 else f"{x:.2f}"
    return str(x)


# --------------------------------------------------------------------------
# banks shared across categories
# --------------------------------------------------------------------------
FIRST = ["Aisha", "Carlos", "Mei", "Ivan", "Priya", "Tom", "Lena", "Omar",
         "Grace", "Hiro", "Fatima", "Diego", "Nina", "Paul", "Sara", "Ravi",
         "Emma", "Lars", "Zoe", "Ahmed"]
LAST = ["Khan", "Alvarez", "Chen", "Petrov", "Sharma", "Baker", "Fischer",
        "Hassan", "Miller", "Tanaka", "Rossi", "Novak", "Silva", "Dubois",
        "Kim", "Okafor", "Larsen", "Moreau", "Costa", "Weber"]
ORGS = ["Siemens", "Nestle", "Toyota", "Airbus", "Vodafone", "Samsung",
        "Unilever", "BASF", "Ericsson", "Philips", "Shell", "Bosch", "SAP",
        "Novartis", "Maersk", "Renault", "Spotify", "Zalando", "Nokia",
        "AstraZeneca", "Deutsche Bank", "Air France", "Volvo", "Heineken"]
CITIES = ["Berlin", "Madrid", "Osaka", "Toronto", "Nairobi", "Lisbon",
          "Warsaw", "Seoul", "Dublin", "Vienna", "Cairo", "Helsinki",
          "Prague", "Lima", "Jakarta", "Oslo", "Athens", "Brussels",
          "Copenhagen", "Zurich", "Amsterdam", "Stockholm"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def date_str(rng):
    style = rng.randrange(3)
    m, d, y = rng.choice(MONTHS), rng.randint(1, 28), rng.randint(2018, 2027)
    if style == 0:
        return f"{d} {m} {y}"
    if style == 1:
        return f"{m} {y}"
    return f"{m} {d}, {y}"


# --------------------------------------------------------------------------
# category generators: each returns (prompt, answer)
# --------------------------------------------------------------------------
def gen_ner(rng):
    p1, p2 = person(rng), person(rng)
    o, c, d = rng.choice(ORGS), rng.choice(CITIES), date_str(rng)
    templates = [
        (f"{p1} announced that {o} will open a new office in {c} on {d}.",
         [("Person", p1), ("Organization", o), ("Location", c), ("Date", d)]),
        (f"{p1} met with executives of {o} in {c} on {d} to discuss the merger.",
         [("Person", p1), ("Organization", o), ("Location", c), ("Date", d)]),
        (f"On {d}, {o} appointed {p1} as head of its {c} division.",
         [("Date", d), ("Organization", o), ("Person", p1), ("Location", c)]),
        (f"{p1} and {p2} founded a startup in {c}, later acquired by {o} on {d}.",
         [("Person", p1), ("Person", p2), ("Location", c), ("Organization", o), ("Date", d)]),
        (f"{o} shares rose after {p1} presented quarterly results in {c} on {d}.",
         [("Organization", o), ("Person", p1), ("Location", c), ("Date", d)]),
        (f"The conference in {c} on {d} featured a keynote by {p1} of {o}.",
         [("Location", c), ("Date", d), ("Person", p1), ("Organization", o)]),
    ]
    text, ents = rng.choice(templates)
    ask = rng.choice([
        "Extract the named entities from this text: ",
        "Extract all people, organizations, locations and dates from the following: ",
        "Extract every named entity (Person, Organization, Location, Date) from this sentence: ",
        "List all the people, organizations, locations and dates mentioned: ",
    ])
    answer = "\n".join(f"{t}: {v}" for t, v in ents)
    return ask + text, answer


_POS = [("battery", "the battery easily lasts two full days"),
        ("screen", "the screen is bright and razor sharp"),
        ("camera", "the camera takes stunning photos even at night"),
        ("delivery", "delivery arrived two days earlier than promised"),
        ("support", "support resolved my issue in a single call"),
        ("build", "the build feels solid and premium"),
        ("price", "the price is unbeatable for what you get"),
        ("speakers", "the speakers are surprisingly loud and clear"),
        ("keyboard", "the keyboard is comfortable for long sessions"),
        ("setup", "setup took less than five minutes")]
_NEG = [("battery", "the battery barely survives half a day"),
        ("screen", "the screen scratched within a week"),
        ("camera", "photos come out blurry in anything but daylight"),
        ("delivery", "delivery was delayed twice without any notice"),
        ("support", "support kept me on hold for forty minutes"),
        ("build", "the casing creaks and feels cheap"),
        ("price", "it is wildly overpriced for these specs"),
        ("speakers", "the speakers rattle at medium volume"),
        ("keyboard", "keys started sticking after a month"),
        ("setup", "setup required three attempts and a factory reset")]


def gen_sentiment(rng):
    label = rng.choices(["positive", "negative", "neutral"], [0.4, 0.4, 0.2])[0]
    pos = rng.sample(_POS, 4)
    neg = rng.sample(_NEG, 4)
    if label == "positive":
        clauses = [p[1] for p in pos[:3]] + ([neg[0][1]] if rng.random() < 0.5 else [])
        reason = f"the review praises the {pos[0][0]} and {pos[1][0]}"
    elif label == "negative":
        clauses = [n[1] for n in neg[:3]] + ([pos[0][1]] if rng.random() < 0.5 else [])
        reason = f"the review criticizes the {neg[0][0]} and {neg[1][0]}"
    else:
        clauses = [pos[0][1], neg[0][1], pos[1][1], neg[1][1]]
        reason = ("strong praise and strong complaints are evenly balanced, "
                  "with no overall leaning")
    rng.shuffle(clauses)
    review = ". ".join(c[0].upper() + c[1:] for c in clauses) + "."
    ask = rng.choice([
        "Classify the sentiment of this review: ",
        "What is the sentiment of this customer feedback? ",
        "Determine the sentiment of the following review and briefly justify it: ",
        "Analyze the sentiment of this product review: ",
    ])
    answer = f"{label.capitalize()} — {reason}."
    return ask + review, answer


_SUM_TOPICS = [
    ("The {body} voted on {day} to approve {project}. The plan includes {d1} "
     "and {d2}. Construction is expected to begin {when} and will be funded "
     "through {funding}. Officials said the first phase should be complete "
     "within {years} years, though some residents raised concerns about "
     "{concern} during the build-out.",
     "The {body} approved {project} including {d1}, funded through {funding} "
     "and slated for completion within {years} years despite concerns about "
     "{concern}.",
     {"body": ["city council", "regional assembly", "transport authority", "county board"],
      "day": ["Monday", "Tuesday", "Wednesday", "Thursday"],
      "project": ["a new transit plan", "a harbor expansion", "a downtown renewal scheme",
                  "a flood defense program"],
      "d1": ["three new rapid bus lines", "two additional ferry routes",
             "a pedestrianized main street", "reinforced river embankments"],
      "d2": ["an extended light rail line", "a new cycling network",
             "upgraded drainage systems", "a park-and-ride hub"],
      "when": ["next spring", "early next year", "this autumn"],
      "funding": ["federal grants and a small sales-tax increase",
                  "a municipal bond issue", "public-private partnerships"],
      "years": ["four", "five", "three"],
      "concern": ["construction noise", "traffic disruption", "rising costs"]}),
    ("{org} reported {metric} of {amount} for the {q} quarter, {verb} analyst "
     "expectations. The company attributed the result to {driver}. Its "
     "{unit} division {unit_perf}, while {other} remained flat. Management "
     "{guidance} its full-year outlook, citing {risk}.",
     "{org} reported {q}-quarter {metric} of {amount}, driven by {driver}, "
     "and {guidance_short} its outlook due to {risk}.",
     {"org": ORGS, "metric": ["revenue", "operating profit", "net income"],
      "amount": ["$2.1 billion", "$840 million", "$3.4 billion", "$460 million"],
      "q": ["first", "second", "third", "fourth"],
      "verb": ["beating", "missing", "matching"],
      "driver": ["strong demand in Asia", "cost cuts across logistics",
                 "record subscription growth", "higher wholesale prices"],
      "unit": ["consumer", "industrial", "cloud", "mobility"],
      "unit_perf": ["grew by double digits", "shrank slightly", "hit a record high"],
      "other": ["the services arm", "the legacy hardware unit", "European sales"],
      "guidance": ["raised", "lowered", "confirmed"],
      "guidance_short": ["raised", "lowered", "confirmed"],
      "risk": ["currency headwinds", "softening consumer spending", "supply constraints"]}),
    ("Researchers at {inst} published a study on {day} showing that {finding}. "
     "The team analyzed {sample} over {span}. The effect was strongest in "
     "{group}. The authors caution that {caveat}, and call for {next_step}.",
     "A study from {inst} found that {finding}, based on {sample}, though the "
     "authors caution that {caveat}.",
     {"inst": ["the University of Helsinki", "ETH Zurich", "Kyoto University",
               "the National Institute of Health"],
      "day": ["Monday", "Wednesday", "Friday"],
      "finding": ["moderate daily exercise improves sleep quality",
                  "urban tree cover measurably lowers summer temperatures",
                  "school lunch reform improved test scores",
                  "remote work reduced commuting emissions by a fifth"],
      "sample": ["data from 12,000 participants", "records from 300 schools",
                 "satellite imagery of 40 cities", "surveys from 8,000 households"],
      "span": ["five years", "a decade", "three years"],
      "group": ["adults over fifty", "primary school pupils", "dense city centers",
                "suburban commuters"],
      "caveat": ["the data is observational", "effects varied widely by region",
                 "self-reporting may bias results"],
      "next_step": ["randomized follow-up trials", "broader replication studies",
                    "policy pilots in more regions"]}),
]


def gen_summarization(rng):
    art_t, sum_t, slots = rng.choice(_SUM_TOPICS)
    vals = {k: rng.choice(v) for k, v in slots.items()}
    if "guidance" in vals:
        vals["guidance_short"] = vals["guidance"]
    article = art_t.format(**vals)
    gold = sum_t.format(**vals)
    if rng.random() < 0.5:
        prompt = "Summarize the following in one sentence: " + article
    else:
        limit = rng.choice([40, 45, 50, 60])
        prompt = f"Summarize the following in at most {limit} words: " + article
        assert len(gold.split()) <= limit
    return prompt, gold


def gen_math(rng):
    kind = rng.randrange(6)
    if kind == 0:  # discount + tax
        price = rng.choice([40, 60, 80, 120, 150, 200, 250])
        disc, tax = rng.choice([10, 15, 20, 25, 30]), rng.choice([5, 8, 10])
        after = price * (1 - disc / 100)
        final = after * (1 + tax / 100)
        q = (f"A jacket costs ${price} and is discounted by {disc}%. A sales tax "
             f"of {tax}% is then applied to the discounted price. Calculate the final price.")
        a = (f"Discounted price: ${price} × {1 - disc / 100:g} = ${fmt_num(after)}. "
             f"With {tax}% tax: ${fmt_num(after)} × {1 + tax / 100:g} = ${fmt_num(final)}.\n"
             f"Answer: {fmt_num(final)}")
    elif kind == 1:  # growth then decline
        base = rng.choice([50, 80, 100, 120, 200]) * 1000
        up, down = rng.choice([10, 15, 20, 25]), rng.choice([5, 10, 12, 20])
        q2 = base * (1 + up / 100)
        q3 = q2 * (1 - down / 100)
        q = (f"A company earned ${base:,} in Q1. Revenue grew {up}% in Q2 and "
             f"then fell {down}% in Q3. How much revenue did the company earn in Q3?")
        a = (f"Q2: ${base:,} × {1 + up / 100:g} = ${fmt_num(q2)}. "
             f"Q3: ${fmt_num(q2)} × {1 - down / 100:g} = ${fmt_num(q3)}.\n"
             f"Answer: {fmt_num(q3)}")
    elif kind == 2:  # unit rate
        items = rng.choice([3, 4, 5, 6, 8])
        cost = items * rng.choice([2.5, 3, 4.5, 5, 7])
        n = rng.choice([7, 9, 11, 12])
        each = cost / items
        total = each * n
        q = (f"If {items} notebooks cost ${fmt_num(cost)}, how much do {n} "
             f"notebooks cost at the same price per notebook?")
        a = (f"Each notebook costs ${fmt_num(cost)} / {items} = ${fmt_num(each)}. "
             f"So {n} cost {n} × ${fmt_num(each)} = ${fmt_num(total)}.\n"
             f"Answer: {fmt_num(total)}")
    elif kind == 3:  # average
        k = rng.choice([4, 5])
        vals = [rng.randint(10, 95) for _ in range(k)]
        avg = sum(vals) / k
        q = (f"A student scored {', '.join(map(str, vals[:-1]))} and {vals[-1]} "
             f"on {k} tests. Calculate the average score.")
        a = (f"Total: {' + '.join(map(str, vals))} = {sum(vals)}. "
             f"Average: {sum(vals)} / {k} = {fmt_num(avg)}.\n"
             f"Answer: {fmt_num(avg)}")
    elif kind == 4:  # arithmetic progression total
        start, step, days = rng.choice([8, 10, 12, 15]), rng.choice([2, 3, 4, 5]), rng.choice([5, 6, 7])
        total = sum(start + step * i for i in range(days))
        q = (f"Maya reads {start} pages on day one and increases her pace by "
             f"{step} pages every day. How many pages does she read in total over {days} days?")
        a = (f"Daily pages: {', '.join(str(start + step * i) for i in range(days))}. "
             f"Sum = {total}.\nAnswer: {total}")
    else:  # speed-distance-time
        speed, hours = rng.choice([40, 55, 60, 72, 80]), rng.choice([1.5, 2, 2.5, 3, 4])
        dist = speed * hours
        q = (f"A train travels at a constant speed of {speed} km/h for "
             f"{fmt_num(hours)} hours. Calculate the distance covered.")
        a = (f"Distance = speed × time = {speed} × {fmt_num(hours)} = {fmt_num(dist)} km.\n"
             f"Answer: {fmt_num(dist)}")
    return q, a


_LOGIC_ITEMS = [("pet", ["dog", "cat", "parrot"], "owns"),
                ("pet", ["rabbit", "hamster", "canary"], "owns"),
                ("drink", ["tea", "coffee", "juice"], "drinks"),
                ("car", ["sedan", "hatchback", "van"], "drives"),
                ("instrument", ["piano", "violin", "drums"], "plays"),
                ("sport", ["tennis", "chess", "golf"], "plays")]


def gen_logic(rng):
    if rng.random() < 0.55:  # assignment puzzle
        people = rng.sample(FIRST, 3)
        _, items, verb = rng.choice(_LOGIC_ITEMS)
        items = items[:]
        rng.shuffle(items)
        truth = dict(zip(people, items))          # ground truth assignment
        target_item = rng.choice(items)
        target_person = next(p for p, i in truth.items() if i == target_item)
        others = [p for p in people if p != target_person]
        other_items = [i for i in items if i != target_item]
        # two negative constraints pin the target item to target_person
        c1 = f"{others[0]} does not {verb.rstrip('s')} the {target_item}"
        c2 = (f"{others[1]} {verb} neither the {target_item} nor the "
              f"{truth[others[0]]}")
        q = (f"{people[0]}, {people[1]} and {people[2]} each {verb.rstrip('s')} "
             f"exactly one {rng.choice(['of the following', 'item'])}: a {items[0]}, "
             f"a {items[1]}, and a {items[2]}. {c1}. {c2}. "
             f"Deduce who {verb} the {target_item}.")
        a = (f"{others[0]} and {others[1]} are both ruled out for the {target_item}, "
             f"so it must belong to {target_person}.\n"
             f"Answer: {target_person} {verb} the {target_item}")
    else:  # transitive ordering
        people = rng.sample(FIRST, 3)
        rel, sup, inf = rng.choice([("taller than", "tallest", "shortest"),
                                    ("older than", "oldest", "youngest"),
                                    ("faster than", "fastest", "slowest")])
        order = people[:]  # order[0] is greatest
        ask_sup = rng.random() < 0.5
        q = (f"{order[0]} is {rel} {order[1]}. {order[2]} is not {rel} {order[1]}. "
             f"Deduce who is the {sup if ask_sup else inf}.")
        winner = order[0] if ask_sup else order[2]
        a = (f"The order from greatest to least is {order[0]}, {order[1]}, {order[2]}.\n"
             f"Answer: {winner}")
    return q, a


_FACTS = [
    ("the difference between HTTP and HTTPS",
     "HTTP transfers data in plain text, while HTTPS wraps the same protocol in "
     "TLS encryption, protecting the data from eavesdropping and tampering and "
     "authenticating the server with a certificate."),
    ("the difference between RAM and storage",
     "RAM is fast, volatile working memory that loses its contents when power is "
     "cut, while storage (SSD or HDD) holds data persistently but with slower access."),
    ("the difference between a compiler and an interpreter",
     "A compiler translates an entire program into machine code before it runs, "
     "while an interpreter executes the source code statement by statement at runtime."),
    ("the difference between TCP and UDP",
     "TCP provides reliable, ordered, connection-based delivery with retransmission, "
     "while UDP sends independent packets with no delivery guarantees but lower latency."),
    ("the difference between weather and climate",
     "Weather is the short-term state of the atmosphere at a specific time and place, "
     "while climate is the long-term average of weather patterns over decades."),
    ("the difference between mass and weight",
     "Mass is the amount of matter in an object and is constant, while weight is the "
     "gravitational force on that mass and varies with location."),
    ("the difference between a virus and bacteria",
     "Bacteria are living single-celled organisms that can reproduce on their own, "
     "while viruses are non-living particles that must hijack a host cell to replicate."),
    ("the difference between encryption and hashing",
     "Encryption is reversible: data can be decrypted with the right key. Hashing is "
     "a one-way transformation used to verify integrity or store passwords."),
    ("the difference between a LAN and a WAN",
     "A LAN connects devices within a small area such as a home or office, while a "
     "WAN spans large geographic distances, linking many networks together."),
    ("the difference between renewable and non-renewable energy",
     "Renewable energy comes from sources that replenish naturally, such as solar and "
     "wind, while non-renewable energy relies on finite resources like coal and oil."),
    ("what an API is",
     "An API is a defined interface that lets one program request services or data "
     "from another without knowing its internal implementation."),
    ("what DNS does",
     "DNS translates human-readable domain names like example.com into the numeric IP "
     "addresses computers use to route traffic."),
    ("what a firewall does",
     "A firewall monitors and filters network traffic according to security rules, "
     "blocking unauthorized connections while allowing legitimate ones."),
    ("what caching means in computing",
     "Caching stores copies of frequently used data in a faster layer so subsequent "
     "requests are served quickly without repeating expensive work."),
    ("what photosynthesis produces",
     "Photosynthesis converts carbon dioxide and water into glucose and oxygen, using "
     "light energy captured by chlorophyll."),
    ("what inflation means",
     "Inflation is a sustained rise in the general price level, which reduces the "
     "purchasing power of money over time."),
    ("what a supply chain is",
     "A supply chain is the network of suppliers, manufacturers, warehouses and "
     "carriers that turns raw materials into delivered products."),
    ("what version control is",
     "Version control records changes to files over time, letting teams review "
     "history, collaborate in parallel and roll back mistakes; Git is the most "
     "widely used system."),
    ("what open-source software means",
     "Open-source software is published with a license that lets anyone inspect, "
     "modify and redistribute the source code."),
    ("what a database index does",
     "An index is an auxiliary data structure that lets a database locate rows "
     "matching a query without scanning the whole table, trading extra storage and "
     "slower writes for much faster reads."),
]
_CAPITALS = [("France", "Paris"), ("Japan", "Tokyo"), ("Canada", "Ottawa"),
             ("Australia", "Canberra"), ("Brazil", "Brasília"), ("Egypt", "Cairo"),
             ("Kenya", "Nairobi"), ("Norway", "Oslo"), ("Poland", "Warsaw"),
             ("Thailand", "Bangkok"), ("Turkey", "Ankara"), ("Argentina", "Buenos Aires"),
             ("South Korea", "Seoul"), ("Netherlands", "Amsterdam"),
             ("Portugal", "Lisbon"), ("Greece", "Athens"), ("Finland", "Helsinki"),
             ("Austria", "Vienna"), ("Ireland", "Dublin"), ("Peru", "Lima")]


def gen_factual(rng):
    if rng.random() < 0.65:
        topic, ans = rng.choice(_FACTS)
        q = rng.choice([f"What is {topic}?",
                        f"Explain {topic}.",
                        f"Briefly describe {topic}.",
                        f"In simple terms, explain {topic}.",
                        f"Can you describe {topic}?",
                        f"Tell me {topic}.",
                        f"I'd like to understand {topic}. Please explain.",
                        f"Describe {topic} in a couple of sentences."])
        q = q.replace("What is what", "What is").replace("Tell me what", "What is")
        return q, ans
    country, cap = rng.choice(_CAPITALS)
    q = rng.choice([f"What is the capital of {country}?",
                    f"Name the capital city of {country}.",
                    f"Which city is the capital of {country}?",
                    f"Which city serves as {country}'s capital?",
                    f"State the capital of {country}."])
    a = f"The capital of {country} is {cap}."
    return q, a


# --- code specs: (name, prompt spec, reference implementation, assert) ------
_CODE_SPECS = [
    ("is_palindrome",
     "returns True if the string s reads the same forwards and backwards, ignoring case and spaces",
     "def is_palindrome(s):\n"
     "    t = ''.join(c.lower() for c in s if not c.isspace())\n"
     "    return t == t[::-1]",
     "assert is_palindrome('Never odd or even') is True"),
    ("sum_even",
     "returns the sum of the even numbers in the list nums",
     "def sum_even(nums):\n    return sum(n for n in nums if n % 2 == 0)",
     "assert sum_even([1, 2, 3, 4, 10]) == 16"),
    ("count_vowels",
     "returns how many vowels (a, e, i, o, u, case-insensitive) appear in the string s",
     "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')",
     "assert count_vowels('Independence') == 5"),
    ("factorial",
     "returns n! for a non-negative integer n",
     "def factorial(n):\n"
     "    result = 1\n"
     "    for i in range(2, n + 1):\n"
     "        result *= i\n"
     "    return result",
     "assert factorial(5) == 120"),
    ("fibonacci",
     "returns the n-th Fibonacci number, with fibonacci(0) == 0 and fibonacci(1) == 1",
     "def fibonacci(n):\n"
     "    a, b = 0, 1\n"
     "    for _ in range(n):\n"
     "        a, b = b, a + b\n"
     "    return a",
     "assert fibonacci(10) == 55"),
    ("gcd",
     "returns the greatest common divisor of two positive integers a and b",
     "def gcd(a, b):\n"
     "    while b:\n"
     "        a, b = b, a % b\n"
     "    return a",
     "assert gcd(48, 36) == 12"),
    ("is_prime",
     "returns True if the integer n is a prime number",
     "def is_prime(n):\n"
     "    if n < 2:\n"
     "        return False\n"
     "    for i in range(2, int(n ** 0.5) + 1):\n"
     "        if n % i == 0:\n"
     "            return False\n"
     "    return True",
     "assert is_prime(29) is True and is_prime(28) is False"),
    ("reverse_words",
     "returns the string s with the order of its words reversed",
     "def reverse_words(s):\n    return ' '.join(s.split()[::-1])",
     "assert reverse_words('one two three') == 'three two one'"),
    ("max_of_list",
     "returns the largest number in the non-empty list nums without using max()",
     "def max_of_list(nums):\n"
     "    best = nums[0]\n"
     "    for n in nums[1:]:\n"
     "        if n > best:\n"
     "            best = n\n"
     "    return best",
     "assert max_of_list([3, 9, 4, 1]) == 9"),
    ("is_anagram",
     "returns True if strings a and b are anagrams of each other, ignoring case",
     "def is_anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())",
     "assert is_anagram('Listen', 'Silent') is True"),
    ("unique_preserve",
     "returns the list items with duplicates removed, keeping the first occurrence order",
     "def unique_preserve(items):\n"
     "    seen = set()\n"
     "    out = []\n"
     "    for x in items:\n"
     "        if x not in seen:\n"
     "            seen.add(x)\n"
     "            out.append(x)\n"
     "    return out",
     "assert unique_preserve([1, 2, 1, 3, 2]) == [1, 2, 3]"),
    ("celsius_to_fahrenheit",
     "converts a temperature from Celsius to Fahrenheit",
     "def celsius_to_fahrenheit(c):\n    return c * 9 / 5 + 32",
     "assert celsius_to_fahrenheit(25) == 77.0"),
    ("median",
     "returns the median of a non-empty list of numbers",
     "def median(nums):\n"
     "    s = sorted(nums)\n"
     "    n = len(s)\n"
     "    mid = n // 2\n"
     "    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2",
     "assert median([5, 1, 3]) == 3 and median([4, 1, 3, 2]) == 2.5"),
    ("clamp",
     "returns value limited to the inclusive range [low, high]",
     "def clamp(value, low, high):\n    return max(low, min(high, value))",
     "assert clamp(15, 0, 10) == 10 and clamp(-3, 0, 10) == 0"),
    ("chunk_list",
     "splits the list items into consecutive chunks of length size (last chunk may be shorter)",
     "def chunk_list(items, size):\n"
     "    return [items[i:i + size] for i in range(0, len(items), size)]",
     "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]"),
    ("is_leap_year",
     "returns True if year is a leap year in the Gregorian calendar",
     "def is_leap_year(year):\n"
     "    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
     "assert is_leap_year(2000) is True and is_leap_year(1900) is False"),
    ("word_frequencies",
     "returns a dict mapping each word in the string s (lowercased) to its count",
     "def word_frequencies(s):\n"
     "    freq = {}\n"
     "    for w in s.lower().split():\n"
     "        freq[w] = freq.get(w, 0) + 1\n"
     "    return freq",
     "assert word_frequencies('a b A b') == {'a': 2, 'b': 2}"),
    ("longest_word",
     "returns the longest word in the string s (first one on ties)",
     "def longest_word(s):\n"
     "    words = s.split()\n"
     "    best = words[0]\n"
     "    for w in words[1:]:\n"
     "        if len(w) > len(best):\n"
     "            best = w\n"
     "    return best",
     "assert longest_word('a bb ccc dd') == 'ccc'"),
    ("running_total",
     "returns a list of the cumulative sums of nums",
     "def running_total(nums):\n"
     "    out, total = [], 0\n"
     "    for n in nums:\n"
     "        total += n\n"
     "        out.append(total)\n"
     "    return out",
     "assert running_total([1, 2, 3]) == [1, 3, 6]"),
    ("second_largest",
     "returns the second largest distinct value in the list nums",
     "def second_largest(nums):\n"
     "    distinct = sorted(set(nums))\n"
     "    return distinct[-2]",
     "assert second_largest([4, 1, 4, 3]) == 3"),
    ("title_case",
     "capitalizes the first letter of every word in the string s, lowercasing the rest",
     "def title_case(s):\n"
     "    return ' '.join(w[:1].upper() + w[1:].lower() for w in s.split())",
     "assert title_case('hello WORLD') == 'Hello World'"),
    ("dot_product",
     "returns the dot product of two equal-length numeric lists a and b",
     "def dot_product(a, b):\n    return sum(x * y for x, y in zip(a, b))",
     "assert dot_product([1, 2, 3], [4, 5, 6]) == 32"),
    ("flatten",
     "flattens a list of lists one level into a single list",
     "def flatten(lists):\n    return [x for sub in lists for x in sub]",
     "assert flatten([[1, 2], [3], [4, 5]]) == [1, 2, 3, 4, 5]"),
    ("count_occurrences",
     "returns how many times target appears in the list items",
     "def count_occurrences(items, target):\n"
     "    return sum(1 for x in items if x == target)",
     "assert count_occurrences([1, 2, 1, 1], 1) == 3"),
    ("swap_case",
     "returns the string s with uppercase letters lowercased and vice versa, without str.swapcase",
     "def swap_case(s):\n"
     "    return ''.join(c.lower() if c.isupper() else c.upper() for c in s)",
     "assert swap_case('aB c') == 'Ab C'"),
    ("digits_sum",
     "returns the sum of the decimal digits of a non-negative integer n",
     "def digits_sum(n):\n    return sum(int(d) for d in str(n))",
     "assert digits_sum(4712) == 14"),
    ("remove_falsy",
     "returns the list items without falsy values (0, '', None, False, empty containers)",
     "def remove_falsy(items):\n    return [x for x in items if x]",
     "assert remove_falsy([0, 1, '', 'a', None, [], 2]) == [1, 'a', 2]"),
    ("invert_dict",
     "returns a new dict with keys and values of d swapped (values are unique)",
     "def invert_dict(d):\n    return {v: k for k, v in d.items()}",
     "assert invert_dict({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}"),
]

# mechanical mutations that create realistic bugs
_MUTATIONS = [(" > ", " < "), (" < ", " > "), (" >= ", " <= "), (" <= ", " >= "),
              (" == ", " != "), (" + ", " - "), (" - ", " + "), (" * ", " + "),
              ("n + 1", "n"), ("[::-1]", ""), (".lower()", ""), (" or ", " and "),
              ("result *= i", "result += i"), ("a, b = b, a + b", "a, b = b, a"),
              ("[-2]", "[-1]"), ("total += n", "total = n"), ("(0, ", "(1, "),
              ("% 2 == 0", "% 2 == 1"), ("max(low, min(high, value))",
                                         "min(low, max(high, value))")]


def _broken(reference):
    """Return a mutated (buggy) version of the reference implementation."""
    candidates = [m for m in _MUTATIONS if m[0] in reference]
    random.shuffle(candidates)
    for old, new in candidates:
        buggy = reference.replace(old, new, 1)
        if buggy != reference:
            return buggy
    return None


def gen_code_gen(rng):
    name, desc, ref, assert_line = rng.choice(_CODE_SPECS)
    ask = rng.choice([
        f"Write a Python function {name} that {desc}.",
        f"Implement a Python function called {name} that {desc}.",
        f"Create a function {name}(...) in Python that {desc}.",
        f"Write a function {name} in Python that {desc}. Include one assert as a test.",
        f"I need a Python function {name} that {desc}. Please write it.",
        f"For a small utility module, write a Python function {name} that {desc}.",
        f"As a coding exercise, implement {name} in Python: it {desc}.",
        f"Please produce a Python function named {name} that {desc}.",
        f"Write Python code implementing a function {name} that {desc}.",
        f"Define a Python function {name} that {desc}, with a single assert to verify it.",
    ])
    answer = f"```python\n{ref}\n{assert_line}\n```"
    return ask, answer


def gen_code_debug(rng):
    name, desc, ref, assert_line = rng.choice(_CODE_SPECS)
    buggy = _broken(ref)
    if buggy is None:
        return None
    ask = rng.choice([
        f"Fix the bug in this function:\n```python\n{buggy}\n```\nIt should {desc}.",
        f"This function is broken:\n```python\n{buggy}\n```\nCorrect it so that it {desc}.",
        f"Debug the following code:\n```python\n{buggy}\n```\nExpected behavior: it {desc}.",
        f"The function below returns wrong results:\n```python\n{buggy}\n```\nFix it so that it {desc}.",
        f"There is a logic error in this code:\n```python\n{buggy}\n```\nRepair it; the function should {desc}.",
        f"My tests fail with this implementation:\n```python\n{buggy}\n```\nCorrect the function so it {desc}.",
    ])
    answer = f"```python\n{ref}\n{assert_line}\n```"
    return ask, answer


GENERATORS = {
    "math": gen_math, "ner": gen_ner, "sentiment": gen_sentiment,
    "summarization": gen_summarization, "logic": gen_logic,
    "factual": gen_factual, "code_gen": gen_code_gen, "code_debug": gen_code_debug,
}
# per-category share of --count; procedurally infinite cats absorb any shortfall
SHARES = {"math": 0.17, "ner": 0.15, "sentiment": 0.15, "summarization": 0.13,
          "logic": 0.14, "factual": 0.09, "code_gen": 0.085, "code_debug": 0.085}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--val-frac", type=float, default=0.02)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    random.seed(args.seed)  # _broken uses module-level random

    samples, seen, dups = [], set(), 0
    for cat, share in SHARES.items():
        target = round(args.count * share)
        made, attempts = 0, 0
        while made < target and attempts < target * 60:
            attempts += 1
            out = GENERATORS[cat](rng)
            if out is None:
                continue
            prompt, answer = out
            if prompt in seen:
                dups += 1
                continue
            seen.add(prompt)
            samples.append({"messages": [
                {"role": "system", "content": SYSTEM[cat]},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer}],
                "category": cat})
            made += 1
        print(f"{cat:14s} {made:5d} samples ({attempts} attempts)")

    while len(samples) < args.count:  # top up from the infinite generator
        prompt, answer = gen_math(rng)
        if prompt in seen:
            continue
        seen.add(prompt)
        samples.append({"messages": [
            {"role": "system", "content": SYSTEM["math"]},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer}], "category": "math"})

    rng.shuffle(samples)
    n_val = max(1, int(len(samples) * args.val_frac))
    os.makedirs(args.out_dir, exist_ok=True)
    for name, part in (("finetune_train.jsonl", samples[n_val:]),
                       ("finetune_val.jsonl", samples[:n_val])):
        path = os.path.join(args.out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            for s in part:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"wrote {len(part):5d} -> {path}")
    print(f"total {len(samples)} | duplicate prompts skipped: {dups}")


if __name__ == "__main__":
    main()
