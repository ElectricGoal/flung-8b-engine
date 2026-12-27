"""Fixed prompts shared by the golden dumps and the eval harness."""

GSM8K_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
HUMANEVAL_PREFIX = "Complete the following Python function. Return the full function in one ```python code block.\n\n```python\n"


def gsm8k_messages(question: str) -> list[dict]:
    return [{"role": "user", "content": question + GSM8K_SUFFIX}]


def humaneval_messages(prompt: str) -> list[dict]:
    return [{"role": "user", "content": HUMANEVAL_PREFIX + prompt + "```"}]


GSM8K_0 = (
    "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
    "friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. "
    "How much in dollars does she make every day at the farmers' market?"
)
HUMANEVAL_0 = '''from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    """
'''
CHAT_0 = "Write a short, friendly note (3-4 sentences) inviting my neighbor to a weekend barbecue."

GSM8K_TRAIN_0 = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
                 "How many clips did Natalia sell altogether in April and May?")

GOLDEN_PROMPTS = {
    "natalia": gsm8k_messages(GSM8K_TRAIN_0),
    "gsm8k0": gsm8k_messages(GSM8K_0),
    "humaneval0": humaneval_messages(HUMANEVAL_0),
    "chat0": [{"role": "user", "content": CHAT_0}],
}

# Calibration set (disjoint from the golden/eval prompts): math (GSM8K train style), code, chat.
CALIB_PROMPTS = {
    "c_math1": gsm8k_messages("James writes a 3-page letter to 2 different friends twice a week. How many pages "
                              "does he write a year?"),
    "c_math2": gsm8k_messages("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of "
                              "babysitting. How much did she earn?"),
    "c_code1": [{"role": "user", "content": "Write a Python function `merge_intervals(intervals)` that merges "
                                            "overlapping intervals and returns them sorted. Include a docstring."}],
    "c_code2": [{"role": "user", "content": "Implement binary search in C++ over a sorted std::vector<int> and "
                                            "explain its complexity briefly."}],
    "c_chat1": [{"role": "user", "content": "What are three tips for sleeping better? Keep it concise."}],
    "c_chat2": [{"role": "user", "content": "Summarize the causes of the French Revolution in one paragraph."}],
}

# Prompts for self-generated calibration (ref/soloq_run.py): written for it, not taken from a dataset or an exam.
_MATH = [
    ('A bakery sells muffins in boxes of 6. On Monday it sold 14 boxes and on Tuesday 9 boxes. If each muffin '
     'costs $1.50, how much money did the bakery earn on the two days together?'),
    ('Tom reads 24 pages every weekday and 40 pages on each weekend day. How many weeks does it take him to finish '
     'a book of 800 pages?'),
    ('A water tank holds 960 liters. A pump fills it at 45 liters per minute while a leak drains 5 liters per '
     'minute. How many minutes does it take to fill the empty tank?'),
    'Lena is three times as old as her brother. In 8 years she will be twice as old as he will be then. How old is Lena now?',
    'A train leaves at 9:20 and travels 210 km at an average speed of 84 km/h. At what time does it arrive?',
    'A shop reduces a jacket by 20% and then takes a further $12 off. The final price is $68. What was the original price?',
    ('There are 36 students in a class. Two thirds of them play a sport, and a quarter of those who play a sport '
     'play tennis. How many students play tennis?'),
    'Marco buys 5 notebooks and 3 pens for $19. A notebook costs $2 more than a pen. How much does one pen cost?',
    'A rectangle has a perimeter of 54 cm and its length is twice its width. What is its area in square centimeters?',
    'Eva saves $15 in the first week and each following week $5 more than the week before. How much has she saved after 8 weeks?',
    'A farmer has chickens and goats, 30 animals in total, with 86 legs. How many goats are there?',
    'Three painters need 8 hours to paint a hall. How many hours do 4 painters need at the same pace?',
    'What is the sum of all positive integers less than 100 that are divisible by 7?',
    'Solve for x: 3(2x - 5) - 4 = 5x + 9.',
    ('A car uses 6.5 liters of fuel per 100 km. Fuel costs $1.80 per liter. What does a 340 km trip cost? Round to '
     'the nearest cent.'),
    'Of 240 tickets, 35% were sold online, 90 at the counter, and the rest were given away. How many tickets were given away?',
]
_CODE = [
    ('def rotate_left(items: list, k: int) -> list:\n    """ Return a new list with the items rotated left by k '
     'positions.\n    >>> rotate_left([1, 2, 3, 4], 1)\n    [2, 3, 4, 1]\n    """\n'),
    ('def word_lengths(text: str) -> dict:\n    """ Map every distinct lowercase word of text to its length. '
     'Punctuation at word ends is ignored.\n    >>> word_lengths("Red, red wine")\n    {\'red\': 3, \'wine\': '
     '4}\n    """\n'),
    ('from typing import List, Optional\n\n\ndef second_largest(nums: List[int]) -> Optional[int]:\n    """ Return '
     'the second largest distinct value, or None if there is none.\n    >>> second_largest([4, 4, 1])\n    1\n    '
     '"""\n'),
    ('def is_valid_ipv4(address: str) -> bool:\n    """ Check whether address is a dotted IPv4 address without '
     'leading zeros.\n    >>> is_valid_ipv4("192.168.0.1")\n    True\n    >>> is_valid_ipv4("256.1.1.1")\n    '
     'False\n    """\n'),
    ('def run_length_encode(s: str) -> str:\n    """ Encode runs of equal characters as character plus count.\n    '
     '>>> run_length_encode("aaabcc")\n    \'a3b1c2\'\n    """\n'),
    ('def transpose(matrix):\n    """ Transpose a rectangular matrix given as a list of rows.\n    >>> '
     'transpose([[1, 2, 3], [4, 5, 6]])\n    [[1, 4], [2, 5], [3, 6]]\n    """\n'),
    ('def moving_average(values, window):\n    """ Return the list of averages of every full window of the given '
     'size.\n    >>> moving_average([1, 2, 3, 4], 2)\n    [1.5, 2.5, 3.5]\n    """\n'),
    ('def balanced_split(nums):\n    """ Return an index i such that sum(nums[:i]) == sum(nums[i:]), or -1 if '
     'there is none.\n    >>> balanced_split([1, 2, 3])\n    2\n    """\n'),
]
_CHAT = [
    ('Write a SQL query that returns the three customers with the highest total order value in 2023. Tables: '
     'customers(id, name), orders(id, customer_id, total, created_at).'),
    'Explain what a hash table is and how collisions are handled.',
    'Write a JavaScript function that debounces another function, and show how to use it.',
    ('Fix this Python code and explain the bug:\n\ndef average(xs):\n    total = 0\n    for x in xs:\n        '
     'total += x\n        return total / len(xs)'),
    'Write a bash script that finds all files larger than 100 MB under a directory and prints them sorted by size.',
    'Implement a stack with push, pop and min in O(1) in Java.',
    'What is the difference between a process and a thread? Answer in a few sentences.',
    'Explain photosynthesis to a ten-year-old.',
    'Give me a recipe for a simple vegetable soup for four people.',
    'What are the main differences between the Roman Republic and the Roman Empire?',
    'Write a polite email asking my landlord to repair the heating in my apartment.',
    'List five good questions to ask at the end of a job interview.',
    ('Summarize this text in two sentences: The Great Barrier Reef is the largest coral reef system in the world. '
     'It stretches over 2,300 kilometres along the coast of Queensland, Australia. Rising sea temperatures have '
     'caused several mass bleaching events since 1998, and researchers are testing ways to breed corals that '
     'tolerate more heat.'),
    'Translate into French: The meeting has been moved to Thursday afternoon because two colleagues are ill.',
    'Write a short story of about 120 words about a lighthouse keeper who finds a message in a bottle.',
    'Why is the sky blue and why are sunsets red?',
    'Compare electric cars and petrol cars in a small table: cost, range, refuelling time, emissions.',
    "What does the idiom 'to bite the bullet' mean? Give two example sentences.",
    'Plan a three-day trip to Lisbon for a couple who like food and architecture.',
    "Who wrote 'Pride and Prejudice', and what is the novel about?",
    'Explain the difference between correlation and causation with an example.',
    'Schreibe eine kurze Zusammenfassung der Handlung von Goethes Faust.',
    'Escribe un poema corto sobre el mar en invierno.',
    'What are the advantages and disadvantages of working from home?',
    'Give me a workout plan for beginners: three days a week, no equipment.',
    'How does a bill become a law in the United States? Keep it short.',
    'Is it safe to eat eggs after the best-before date? What should I check?',
    'Write a haiku about autumn rain and explain its structure.',
    "Explain Newton's three laws of motion, one sentence each, with an everyday example for each.",
    'A user reports that a web page loads slowly. List the first six things you would check, in order.',
    ("Classify the sentiment of each review as positive, negative or neutral: 1) 'Arrived late but works fine.' 2) "
     "'Terrible sound, returned it.' 3) 'Best purchase this year!'"),
    'What is the capital of Australia, and why is it not Sydney?',
]
SELF_PROMPTS = [m + GSM8K_SUFFIX for m in _MATH] + [HUMANEVAL_PREFIX + c + "```" for c in _CODE] + _CHAT
