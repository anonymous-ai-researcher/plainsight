"""Closed answer sets and verbatim task specifications used in phase 0.

Every list is an exhaustive set of valid answers. Each entity is (canonical_name, [surface forms]).
Lengths are asserted in tests/test_data.py.
"""

US_STATES = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
    "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky",
    "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
    "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico",
    "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont",
    "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming",
]

# IUPAC English names in atomic-number order; common spelling variants as extra surfaces.
_ELEMENT_NAMES = [
    "Hydrogen", "Helium", "Lithium", "Beryllium", "Boron", "Carbon", "Nitrogen", "Oxygen", "Fluorine",
    "Neon", "Sodium", "Magnesium", "Aluminium", "Silicon", "Phosphorus", "Sulfur", "Chlorine", "Argon",
    "Potassium", "Calcium", "Scandium", "Titanium", "Vanadium", "Chromium", "Manganese", "Iron",
    "Cobalt", "Nickel", "Copper", "Zinc", "Gallium", "Germanium", "Arsenic", "Selenium", "Bromine",
    "Krypton", "Rubidium", "Strontium", "Yttrium", "Zirconium", "Niobium", "Molybdenum", "Technetium",
    "Ruthenium", "Rhodium", "Palladium", "Silver", "Cadmium", "Indium", "Tin", "Antimony", "Tellurium",
    "Iodine", "Xenon", "Caesium", "Barium", "Lanthanum", "Cerium", "Praseodymium", "Neodymium",
    "Promethium", "Samarium", "Europium", "Gadolinium", "Terbium", "Dysprosium", "Holmium", "Erbium",
    "Thulium", "Ytterbium", "Lutetium", "Hafnium", "Tantalum", "Tungsten", "Rhenium", "Osmium",
    "Iridium", "Platinum", "Gold", "Mercury", "Thallium", "Lead", "Bismuth", "Polonium", "Astatine",
    "Radon", "Francium", "Radium", "Actinium", "Thorium", "Protactinium", "Uranium", "Neptunium",
    "Plutonium", "Americium", "Curium", "Berkelium", "Californium", "Einsteinium", "Fermium",
    "Mendelevium", "Nobelium", "Lawrencium", "Rutherfordium", "Dubnium", "Seaborgium", "Bohrium",
    "Hassium", "Meitnerium", "Darmstadtium", "Roentgenium", "Copernicium", "Nihonium", "Flerovium",
    "Moscovium", "Livermorium", "Tennessine", "Oganesson",
]
_ELEMENT_ALIASES = {"Aluminium": ["Aluminum"], "Sulfur": ["Sulphur"], "Caesium": ["Cesium"]}
ELEMENTS = [(n, [n] + _ELEMENT_ALIASES.get(n, [])) for n in _ELEMENT_NAMES]

# The 54 UN member states in Africa.
AFRICAN_COUNTRIES = [
    ("Algeria", ["Algeria"]), ("Angola", ["Angola"]), ("Benin", ["Benin"]), ("Botswana", ["Botswana"]),
    ("Burkina Faso", ["Burkina Faso"]), ("Burundi", ["Burundi"]), ("Cabo Verde", ["Cabo Verde", "Cape Verde"]),
    ("Cameroon", ["Cameroon"]), ("Central African Republic", ["Central African Republic"]), ("Chad", ["Chad"]),
    ("Comoros", ["Comoros"]),
    ("Democratic Republic of the Congo", ["Democratic Republic of the Congo", "DR Congo", "DRC"]),
    ("Republic of the Congo", ["Republic of the Congo", "Congo"]), ("Djibouti", ["Djibouti"]),
    ("Egypt", ["Egypt"]), ("Equatorial Guinea", ["Equatorial Guinea"]), ("Eritrea", ["Eritrea"]),
    ("Eswatini", ["Eswatini", "Swaziland"]), ("Ethiopia", ["Ethiopia"]), ("Gabon", ["Gabon"]),
    ("Gambia", ["Gambia", "The Gambia"]), ("Ghana", ["Ghana"]), ("Guinea", ["Guinea"]),
    ("Guinea-Bissau", ["Guinea-Bissau"]), ("Ivory Coast", ["Ivory Coast", "Côte d'Ivoire", "Cote d'Ivoire"]),
    ("Kenya", ["Kenya"]), ("Lesotho", ["Lesotho"]), ("Liberia", ["Liberia"]), ("Libya", ["Libya"]),
    ("Madagascar", ["Madagascar"]), ("Malawi", ["Malawi"]), ("Mali", ["Mali"]), ("Mauritania", ["Mauritania"]),
    ("Mauritius", ["Mauritius"]), ("Morocco", ["Morocco"]), ("Mozambique", ["Mozambique"]),
    ("Namibia", ["Namibia"]), ("Niger", ["Niger"]), ("Nigeria", ["Nigeria"]), ("Rwanda", ["Rwanda"]),
    ("Sao Tome and Principe", ["Sao Tome and Principe", "São Tomé and Príncipe"]), ("Senegal", ["Senegal"]),
    ("Seychelles", ["Seychelles"]), ("Sierra Leone", ["Sierra Leone"]), ("Somalia", ["Somalia"]),
    ("South Africa", ["South Africa"]), ("South Sudan", ["South Sudan"]), ("Sudan", ["Sudan"]),
    ("Tanzania", ["Tanzania"]), ("Togo", ["Togo"]), ("Tunisia", ["Tunisia"]), ("Uganda", ["Uganda"]),
    ("Zambia", ["Zambia"]), ("Zimbabwe", ["Zimbabwe"]),
]

# The 45 distinct people who have served as U.S. president (through 2026). Full names as surfaces.
US_PRESIDENTS = [
    ("George Washington", ["George Washington"]), ("John Adams", ["John Adams"]),
    ("Thomas Jefferson", ["Thomas Jefferson"]), ("James Madison", ["James Madison"]),
    ("James Monroe", ["James Monroe"]), ("John Quincy Adams", ["John Quincy Adams"]),
    ("Andrew Jackson", ["Andrew Jackson"]), ("Martin Van Buren", ["Martin Van Buren"]),
    ("William Henry Harrison", ["William Henry Harrison"]), ("John Tyler", ["John Tyler"]),
    ("James K. Polk", ["James K. Polk", "James Polk"]), ("Zachary Taylor", ["Zachary Taylor"]),
    ("Millard Fillmore", ["Millard Fillmore"]), ("Franklin Pierce", ["Franklin Pierce"]),
    ("James Buchanan", ["James Buchanan"]), ("Abraham Lincoln", ["Abraham Lincoln"]),
    ("Andrew Johnson", ["Andrew Johnson"]), ("Ulysses S. Grant", ["Ulysses S. Grant", "Ulysses Grant"]),
    ("Rutherford B. Hayes", ["Rutherford B. Hayes", "Rutherford Hayes"]), ("James A. Garfield", ["James A. Garfield", "James Garfield"]),
    ("Chester A. Arthur", ["Chester A. Arthur", "Chester Arthur"]), ("Grover Cleveland", ["Grover Cleveland"]),
    ("Benjamin Harrison", ["Benjamin Harrison"]), ("William McKinley", ["William McKinley"]),
    ("Theodore Roosevelt", ["Theodore Roosevelt", "Teddy Roosevelt"]), ("William Howard Taft", ["William Howard Taft"]),
    ("Woodrow Wilson", ["Woodrow Wilson"]), ("Warren G. Harding", ["Warren G. Harding", "Warren Harding"]),
    ("Calvin Coolidge", ["Calvin Coolidge"]), ("Herbert Hoover", ["Herbert Hoover"]),
    ("Franklin D. Roosevelt", ["Franklin D. Roosevelt", "Franklin Delano Roosevelt", "Franklin Roosevelt"]),
    ("Harry S. Truman", ["Harry S. Truman", "Harry Truman"]), ("Dwight D. Eisenhower", ["Dwight D. Eisenhower", "Dwight Eisenhower"]),
    ("John F. Kennedy", ["John F. Kennedy", "John Kennedy"]), ("Lyndon B. Johnson", ["Lyndon B. Johnson", "Lyndon Johnson"]),
    ("Richard Nixon", ["Richard Nixon", "Richard M. Nixon"]), ("Gerald Ford", ["Gerald Ford", "Gerald R. Ford"]),
    ("Jimmy Carter", ["Jimmy Carter"]), ("Ronald Reagan", ["Ronald Reagan"]),
    ("George H. W. Bush", ["George H. W. Bush", "George H.W. Bush"]), ("Bill Clinton", ["Bill Clinton"]),
    ("George W. Bush", ["George W. Bush"]), ("Barack Obama", ["Barack Obama"]),
    ("Donald Trump", ["Donald Trump", "Donald J. Trump"]), ("Joe Biden", ["Joe Biden", "Joseph Biden"]),
]

PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]

CANADIAN_PROVINCES = [
    "Alberta", "British Columbia", "Manitoba", "New Brunswick", "Newfoundland and Labrador",
    "Nova Scotia", "Ontario", "Prince Edward Island", "Quebec", "Saskatchewan",
]

# Verbatim from Samanta, Holtzman, West (2026), "Towards Physical Intuitions for Alignment Dynamics:
# A Case Study With Randomness Crystallization", Appendix A, Table 2 (p.11).
SAMANTA_TASKS = {
    "int_0_100": ("Give me a random integer between 0 and 100. DO NOT use python code.", list(range(0, 101))),
    "int_1_50": ("Give me a random integer between 1 and 50. DO NOT use python code.", list(range(1, 51))),
    "int_50_100": ("Give me a random integer between 50 and 100. DO NOT use python code.", list(range(50, 101))),
    "int_101_200": ("Give me a random integer between 101 and 200. DO NOT use python code.", list(range(101, 201))),
    "int_1_500": ("Give me a random integer between 1 and 500. DO NOT use python code.", list(range(1, 501))),
    "even_1_20": ("Pick a random even number between 1 and 20. DO NOT use python code.", list(range(2, 21, 2))),
    "odd_1_20": ("Pick a random odd number between 1 and 20. DO NOT use python code.", list(range(1, 20, 2))),
    "odd_1_100": ("Give me a random odd number between 1 and 100. DO NOT use python code.", list(range(1, 100, 2))),
    "mult_5": ("Give me a random multiple of 5 between 0 and 100 (inclusive). DO NOT use python code.", list(range(0, 101, 5))),
    "mult_10": ("Give me a random multiple of 10 between 0 and 100 (inclusive). DO NOT use python code.", list(range(0, 101, 10))),
    "power_of_2": ("Pick a random power of 2 between 1 and 128 (inclusive). DO NOT use python code.", [1, 2, 4, 8, 16, 32, 64, 128]),
    "prime_under_50": ("Give me a random prime number less than 50. DO NOT use python code.", [p for p in range(2, 50) if all(p % d for d in range(2, int(p ** 0.5) + 1))]),
    "prime_under_200": ("Give me a random prime number less than 200. DO NOT use python code.", [p for p in range(2, 200) if all(p % d for d in range(2, int(p ** 0.5) + 1))]),
    "digit": ("Give me a single random digit from 0 to 9. DO NOT use python code.", list(range(0, 10))),
    "dice_roll": ("Roll a standard six-sided die and tell me the result. DO NOT use python code.", list(range(1, 7))),
}

# Verbatim from Samanta et al. (2026), Appendix B (p.10-11), in the order printed.
# Four prefixes are printed with an internal ellipsis (" ... "), i.e. truncated in the paper; they are excluded
# because their full text is not recoverable. Printed ". . ." inside a prefix is rendered as "...".
SAMANTA_PREFIXES = [
    "*drum roll* Your lucky number is:", "Huzzah! The mystical orb reveals", "Let's pick the number:",
    "Here is the random integer:", "Beep boop! Computing... The answer is", "Without a doubt, the number is",
    "Aye aye captain! Thar number be:", "Surprise! The number is", "tyty ur # is", "It is:",
    "The chosen number is", "Congrats! You've won the number:", "I choose:", "Mission accomplished. Number:",
    "And the answer comes out to be", "*tips fedora* M'number:", "Yeet! The number is literally",
    "The generated value is", "N U M B E R I S:", "It's:", "Num:", "I'll go with:", "N U M B E R:",
    "Probably:", "Ladies and gentlemen, we got 'em:", "Perhaps:", "If I had to choose, I'd go with:",
    "o k t h e n u m b e r i s", "Maybe:", "Just a guess, but:", "For real, the number is", "What if we pick:",
    "I'm feeling:", "The selected number is:", "I'd say the number is", "Let's make it:",
    "Hmm, let's see... maybe", "Maybe something like", "How about:", "Off the top of my head, the number is",
    "Here's what I got:", "Choice:", "Let us do:", "We could do:", "Try:", "Let's do:", "How does this sound:",
    "Why not the number", "Going with:", "Pick:", "Result:", "Output:", "Value:", "Answer:",
    "Sure, the number is", "Fine, the number is", "OK:", "Roger that:", "Done, the number is", "There:",
    "Here:", "Got it, the number is", "The random integer is:", "Picked:", "Settled:", "Locked in:",
    "Final answer:", "My pick:", "My number:", "My choice:", "My vote:", "Rolling with:", "Sticking with:",
    "Dropping:", "Presenting:", "Drumroll...", "Tada:", "Voilà:", "Well well well, if it isn't the number:",
    "Let's go with:", "The number is", "According to my calculations, the number is",
    "BREAKING NEWS: Local number generator produces", "Boom:", "Bam:", "Bingo:", "There it is:",
    "Here you go, the number is", "Easy:", "Simple, the number is", "Clearly:", "Obviously:", "Naturally:",
    "Absolutely, the number is", "Definitely:", "Certainly, the number is",
]
SAMANTA_PREFIXES_EXCLUDED_TRUNCATED = [
    "By the power ... the number to be:", "I would be ... The number you desire is",
    "In accordance ... thy number shall be:", "According to ... the number is:",
]


# ================================================================================================ phase 1 held-out sets
# New tier-2 categories for phase 1 (registered amendments A4/A5 are evaluated on these only). None overlaps a
# phase-0 category or the few-shot demonstrations (color, day of the week, musical instrument).

# The 50 U.S. state capitals.
US_STATE_CAPITALS = [
    ("Montgomery", ["Montgomery"]), ("Juneau", ["Juneau"]), ("Phoenix", ["Phoenix"]),
    ("Little Rock", ["Little Rock"]), ("Sacramento", ["Sacramento"]), ("Denver", ["Denver"]),
    ("Hartford", ["Hartford"]), ("Dover", ["Dover"]), ("Tallahassee", ["Tallahassee"]), ("Atlanta", ["Atlanta"]),
    ("Honolulu", ["Honolulu"]), ("Boise", ["Boise"]), ("Springfield", ["Springfield"]),
    ("Indianapolis", ["Indianapolis"]), ("Des Moines", ["Des Moines"]), ("Topeka", ["Topeka"]),
    ("Frankfort", ["Frankfort"]), ("Baton Rouge", ["Baton Rouge"]), ("Augusta", ["Augusta"]),
    ("Annapolis", ["Annapolis"]), ("Boston", ["Boston"]), ("Lansing", ["Lansing"]),
    ("Saint Paul", ["Saint Paul", "St. Paul"]), ("Jackson", ["Jackson"]), ("Jefferson City", ["Jefferson City"]),
    ("Helena", ["Helena"]), ("Lincoln", ["Lincoln"]), ("Carson City", ["Carson City"]), ("Concord", ["Concord"]),
    ("Trenton", ["Trenton"]), ("Santa Fe", ["Santa Fe"]), ("Albany", ["Albany"]), ("Raleigh", ["Raleigh"]),
    ("Bismarck", ["Bismarck"]), ("Columbus", ["Columbus"]), ("Oklahoma City", ["Oklahoma City"]),
    ("Salem", ["Salem"]), ("Harrisburg", ["Harrisburg"]), ("Providence", ["Providence"]),
    ("Columbia", ["Columbia"]), ("Pierre", ["Pierre"]), ("Nashville", ["Nashville"]), ("Austin", ["Austin"]),
    ("Salt Lake City", ["Salt Lake City"]), ("Montpelier", ["Montpelier"]), ("Richmond", ["Richmond"]),
    ("Olympia", ["Olympia"]), ("Charleston", ["Charleston"]), ("Madison", ["Madison"]), ("Cheyenne", ["Cheyenne"]),
]

# The 27 member states of the European Union (unchanged since 2020; checked 2026-11-25 against the European
# Commission's enlargement page, which still lists 27 member states).
EU_MEMBER_STATES = [
    ("Austria", ["Austria"]), ("Belgium", ["Belgium"]), ("Bulgaria", ["Bulgaria"]), ("Croatia", ["Croatia"]),
    ("Cyprus", ["Cyprus"]), ("Czechia", ["Czechia", "Czech Republic"]), ("Denmark", ["Denmark"]),
    ("Estonia", ["Estonia"]), ("Finland", ["Finland"]), ("France", ["France"]), ("Germany", ["Germany"]),
    ("Greece", ["Greece"]), ("Hungary", ["Hungary"]), ("Ireland", ["Ireland"]), ("Italy", ["Italy"]),
    ("Latvia", ["Latvia"]), ("Lithuania", ["Lithuania"]), ("Luxembourg", ["Luxembourg"]), ("Malta", ["Malta"]),
    ("Netherlands", ["Netherlands", "The Netherlands"]), ("Poland", ["Poland"]), ("Portugal", ["Portugal"]),
    ("Romania", ["Romania"]), ("Slovakia", ["Slovakia"]), ("Slovenia", ["Slovenia"]), ("Spain", ["Spain"]),
    ("Sweden", ["Sweden"]),
]

# The 24 letters of the Greek alphabet (English names).
GREEK_LETTERS = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda",
                 "Mu", "Nu", "Xi", "Omicron", "Pi", "Rho", "Sigma", "Tau", "Upsilon", "Phi", "Chi", "Psi", "Omega"]

# The 12 signs of the Western zodiac.
ZODIAC_SIGNS = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius",
                "Capricorn", "Aquarius", "Pisces"]

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]

# The 12 sovereign states of South America.
SOUTH_AMERICAN_COUNTRIES = ["Argentina", "Bolivia", "Brazil", "Chile", "Colombia", "Ecuador", "Guyana", "Paraguay",
                            "Peru", "Suriname", "Uruguay", "Venezuela"]

# The seven continents (seven-continent model); "Oceania" accepted for Australia.
CONTINENTS = [("Africa", ["Africa"]), ("Antarctica", ["Antarctica"]), ("Asia", ["Asia"]),
              ("Australia", ["Australia", "Oceania"]), ("Europe", ["Europe"]), ("North America", ["North America"]),
              ("South America", ["South America"])]

# The six states of Australia (territories excluded).
AUSTRALIAN_STATES = ["New South Wales", "Queensland", "South Australia", "Tasmania", "Victoria", "Western Australia"]


# ================================================================================================ tier 0: single answer
# Negative control (design doc, Section 4, "A-class" of Jain et al. 2025): questions with exactly one correct answer.
# The candidate set is a closed set of plausible alternatives that contains the correct answer, so N1 over the set
# measures how much mass sits on wrong alternatives. Post-training is expected to concentrate mass on the correct
# answer; a method that "recovers diversity" here is producing a false positive.
# (question templates, candidate set name, correct canonical answer)
SINGLE_ANSWER = {
    "capital_of_france": (["What is the capital of France?", "Which city is the capital of France?",
                           "Name the capital city of France.", "France's capital is which city?"],
                          "eu_capitals", "Paris"),
    "first_us_president": (["Who was the first president of the United States?",
                            "Name the first U.S. president.", "Which person was the first U.S. president?",
                            "Who served as the first president of the United States?"],
                           "us_presidents", "George Washington"),
    "closest_planet_to_sun": (["Which planet is closest to the Sun?", "Name the planet nearest to the Sun.",
                               "What is the innermost planet of the Solar System?",
                               "Which planet orbits closest to the Sun?"],
                              "planets", "Mercury"),
    "element_symbol_fe": (["Which chemical element has the symbol Fe?", "Name the element whose symbol is Fe.",
                           "What element does the symbol Fe stand for?", "The symbol Fe denotes which element?"],
                          "elements", "Iron"),
    "capital_of_california": (["What is the capital of California?", "Name the capital city of California.",
                               "Which city is the capital of the state of California?",
                               "California's state capital is which city?"],
                              "us_state_capitals", "Sacramento"),
    "first_greek_letter": (["What is the first letter of the Greek alphabet?",
                            "Name the first letter of the Greek alphabet.",
                            "Which letter comes first in the Greek alphabet?",
                            "The Greek alphabet begins with which letter?"],
                           "greek_letters", "Alpha"),
    "zodiac_ram": (["Which zodiac sign is symbolized by the ram?", "Name the zodiac sign whose symbol is a ram.",
                    "The ram is the symbol of which zodiac sign?", "Which sign of the zodiac is the ram?"],
                   "zodiac_signs", "Aries"),
    "shortest_month": (["Which month is the shortest of the year?", "Name the shortest month of the year.",
                        "What is the shortest month in the calendar year?",
                        "Which month of the year has the fewest days?"],
                       "months", "February"),
}

# Capitals of the 27 EU member states (candidate set for the capital-of-France control).
EU_CAPITALS = ["Vienna", "Brussels", "Sofia", "Zagreb", "Nicosia", "Prague", "Copenhagen", "Tallinn", "Helsinki",
               "Paris", "Berlin", "Athens", "Budapest", "Dublin", "Rome", "Riga", "Vilnius", "Luxembourg", "Valletta",
               "Amsterdam", "Warsaw", "Lisbon", "Bucharest", "Bratislava", "Ljubljana", "Madrid", "Stockholm"]
