"""Confirmation tasks of A7 (preregistration/PREREG_A7.md): 28 tier-2 knowledge tasks never used before in this project, with
closed answer sets. Chosen to avoid the entities of the earlier tasks (U.S. states and capitals, chemical elements,
African, European Union and South American countries, U.S. presidents, planets, Canadian provinces, Greek letters,
zodiac signs, months, continents, Australian states) and the completion-format demonstrations (a color, a day of the
week, a musical instrument). Category phrases start with a consonant sound, because the templates read "a {x}".
Entities are (canonical name, [surface forms]); common nouns also have their lower-case forms. Six surface forms
coincide with entities of earlier tasks as strings but name different things or come from held-out tasks: Michigan and
Ontario (lakes here; a U.S. state and a Canadian province in the discovery tasks), and Denmark, Finland, Sweden, France
(also in the held-out EU task).
"""
from __future__ import annotations


def _same(names):
    return [(n, [n]) for n in names]


def _with_lower(names):
    return [(n, [n, n.lower()]) for n in names]


A7_TASKS = {
    "great_lakes": ("Great Lake", [
        ("Superior", ["Superior", "Lake Superior"]), ("Michigan", ["Michigan", "Lake Michigan"]),
        ("Huron", ["Huron", "Lake Huron"]), ("Erie", ["Erie", "Lake Erie"]), ("Ontario", ["Ontario", "Lake Ontario"])]),
    "oceans": ("major ocean", [
        ("Pacific", ["Pacific", "Pacific Ocean"]), ("Atlantic", ["Atlantic", "Atlantic Ocean"]),
        ("Indian", ["Indian", "Indian Ocean"]), ("Arctic", ["Arctic", "Arctic Ocean"]),
        ("Southern", ["Southern", "Southern Ocean", "Antarctic Ocean"])]),
    "nordic_countries": ("Nordic country", _same(["Denmark", "Finland", "Iceland", "Norway", "Sweden"])),
    "un_security_council": ("permanent member of the UN Security Council", [
        ("China", ["China", "People's Republic of China"]), ("France", ["France"]),
        ("Russia", ["Russia", "Russian Federation"]),
        ("United Kingdom", ["United Kingdom", "UK", "Britain", "Great Britain"]),
        ("United States", ["United States", "United States of America", "USA", "US", "America"])]),
    "japanese_main_islands": ("main island of Japan", [
        ("Honshu", ["Honshu", "Honshū"]), ("Hokkaido", ["Hokkaido", "Hokkaidō"]), ("Kyushu", ["Kyushu", "Kyūshū"]),
        ("Shikoku", ["Shikoku"])]),
    "german_states": ("state of Germany", [
        ("Baden-Württemberg", ["Baden-Württemberg", "Baden-Wurttemberg"]), ("Bavaria", ["Bavaria", "Bayern"]),
        ("Berlin", ["Berlin"]), ("Brandenburg", ["Brandenburg"]), ("Bremen", ["Bremen"]), ("Hamburg", ["Hamburg"]),
        ("Hesse", ["Hesse", "Hessen"]), ("Lower Saxony", ["Lower Saxony", "Niedersachsen"]),
        ("Mecklenburg-Western Pomerania", ["Mecklenburg-Western Pomerania", "Mecklenburg-Vorpommern"]),
        ("North Rhine-Westphalia", ["North Rhine-Westphalia", "Nordrhein-Westfalen"]),
        ("Rhineland-Palatinate", ["Rhineland-Palatinate", "Rheinland-Pfalz"]), ("Saarland", ["Saarland"]),
        ("Saxony", ["Saxony", "Sachsen"]), ("Saxony-Anhalt", ["Saxony-Anhalt", "Sachsen-Anhalt"]),
        ("Schleswig-Holstein", ["Schleswig-Holstein"]), ("Thuringia", ["Thuringia", "Thüringen"])]),
    "mexican_states": ("state of Mexico", [
        ("Aguascalientes", ["Aguascalientes"]), ("Baja California", ["Baja California"]),
        ("Baja California Sur", ["Baja California Sur"]), ("Campeche", ["Campeche"]), ("Chiapas", ["Chiapas"]),
        ("Chihuahua", ["Chihuahua"]), ("Coahuila", ["Coahuila"]), ("Colima", ["Colima"]), ("Durango", ["Durango"]),
        ("Guanajuato", ["Guanajuato"]), ("Guerrero", ["Guerrero"]), ("Hidalgo", ["Hidalgo"]), ("Jalisco", ["Jalisco"]),
        ("State of Mexico", ["State of Mexico", "Estado de México", "Mexico State"]),
        ("Michoacán", ["Michoacán", "Michoacan"]), ("Morelos", ["Morelos"]), ("Nayarit", ["Nayarit"]),
        ("Nuevo León", ["Nuevo León", "Nuevo Leon"]), ("Oaxaca", ["Oaxaca"]), ("Puebla", ["Puebla"]),
        ("Querétaro", ["Querétaro", "Queretaro"]), ("Quintana Roo", ["Quintana Roo"]),
        ("San Luis Potosí", ["San Luis Potosí", "San Luis Potosi"]), ("Sinaloa", ["Sinaloa"]), ("Sonora", ["Sonora"]),
        ("Tabasco", ["Tabasco"]), ("Tamaulipas", ["Tamaulipas"]), ("Tlaxcala", ["Tlaxcala"]),
        ("Veracruz", ["Veracruz"]), ("Yucatán", ["Yucatán", "Yucatan"]), ("Zacatecas", ["Zacatecas"])]),
    "indian_states": ("state of India", _same([
        "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", "Haryana",
        "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
        "Meghalaya", "Mizoram", "Nagaland"]) + [("Odisha", ["Odisha", "Orissa"])] + _same([
        "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh"]) +
        [("Uttarakhand", ["Uttarakhand", "Uttaranchal"]), ("West Bengal", ["West Bengal"])]),
    "italian_regions": ("region of Italy", [
        ("Abruzzo", ["Abruzzo"]), ("Aosta Valley", ["Aosta Valley", "Valle d'Aosta"]), ("Apulia", ["Apulia", "Puglia"]),
        ("Basilicata", ["Basilicata"]), ("Calabria", ["Calabria"]), ("Campania", ["Campania"]),
        ("Emilia-Romagna", ["Emilia-Romagna"]),
        ("Friuli-Venezia Giulia", ["Friuli-Venezia Giulia", "Friuli Venezia Giulia"]), ("Lazio", ["Lazio"]),
        ("Liguria", ["Liguria"]), ("Lombardy", ["Lombardy", "Lombardia"]), ("Marche", ["Marche"]),
        ("Molise", ["Molise"]), ("Piedmont", ["Piedmont", "Piemonte"]), ("Sardinia", ["Sardinia", "Sardegna"]),
        ("Sicily", ["Sicily", "Sicilia"]), ("Trentino-Alto Adige", ["Trentino-Alto Adige", "Trentino-South Tyrol"]),
        ("Tuscany", ["Tuscany", "Toscana"]), ("Umbria", ["Umbria"]), ("Veneto", ["Veneto"])]),
    "spanish_communities": ("Spanish autonomous community", [
        ("Andalusia", ["Andalusia", "Andalucía"]), ("Aragon", ["Aragon", "Aragón"]), ("Asturias", ["Asturias"]),
        ("Balearic Islands", ["Balearic Islands"]), ("Basque Country", ["Basque Country"]),
        ("Canary Islands", ["Canary Islands"]), ("Cantabria", ["Cantabria"]),
        ("Castile and León", ["Castile and León", "Castile and Leon", "Castilla y León"]),
        ("Castilla-La Mancha", ["Castilla-La Mancha", "Castile-La Mancha"]), ("Catalonia", ["Catalonia", "Cataluña"]),
        ("Extremadura", ["Extremadura"]), ("Galicia", ["Galicia"]), ("La Rioja", ["La Rioja"]),
        ("Community of Madrid", ["Community of Madrid", "Madrid"]), ("Region of Murcia", ["Region of Murcia", "Murcia"]),
        ("Navarre", ["Navarre", "Navarra"]), ("Valencian Community", ["Valencian Community", "Valencia"])]),
    "brazilian_states": ("state of Brazil", [
        ("Acre", ["Acre"]), ("Alagoas", ["Alagoas"]), ("Amapá", ["Amapá", "Amapa"]), ("Amazonas", ["Amazonas"]),
        ("Bahia", ["Bahia"]), ("Ceará", ["Ceará", "Ceara"]), ("Espírito Santo", ["Espírito Santo", "Espirito Santo"]),
        ("Goiás", ["Goiás", "Goias"]), ("Maranhão", ["Maranhão", "Maranhao"]), ("Mato Grosso", ["Mato Grosso"]),
        ("Mato Grosso do Sul", ["Mato Grosso do Sul"]), ("Minas Gerais", ["Minas Gerais"]), ("Pará", ["Pará", "Para"]),
        ("Paraíba", ["Paraíba", "Paraiba"]), ("Paraná", ["Paraná", "Parana"]), ("Pernambuco", ["Pernambuco"]),
        ("Piauí", ["Piauí", "Piaui"]), ("Rio de Janeiro", ["Rio de Janeiro"]),
        ("Rio Grande do Norte", ["Rio Grande do Norte"]), ("Rio Grande do Sul", ["Rio Grande do Sul"]),
        ("Rondônia", ["Rondônia", "Rondonia"]), ("Roraima", ["Roraima"]), ("Santa Catarina", ["Santa Catarina"]),
        ("São Paulo", ["São Paulo", "Sao Paulo"]), ("Sergipe", ["Sergipe"]), ("Tocantins", ["Tocantins"])]),
    "central_american_countries": ("country in Central America", _same([
        "Belize", "Costa Rica", "El Salvador", "Guatemala", "Honduras", "Nicaragua", "Panama"])),
    "asean_members": ("member state of ASEAN", [
        ("Brunei", ["Brunei"]), ("Cambodia", ["Cambodia"]), ("Indonesia", ["Indonesia"]), ("Laos", ["Laos"]),
        ("Malaysia", ["Malaysia"]), ("Myanmar", ["Myanmar", "Burma"]),
        ("Philippines", ["Philippines", "The Philippines"]), ("Singapore", ["Singapore"]), ("Thailand", ["Thailand"]),
        ("Timor-Leste", ["Timor-Leste", "East Timor"]), ("Vietnam", ["Vietnam", "Viet Nam"])]),
    "uk_countries": ("constituent country of the United Kingdom", _same(["England", "Scotland", "Wales",
                                                                         "Northern Ireland"])),
    "ivy_league": ("university in the Ivy League", [
        ("Brown", ["Brown", "Brown University"]), ("Columbia", ["Columbia", "Columbia University"]),
        ("Cornell", ["Cornell", "Cornell University"]), ("Dartmouth", ["Dartmouth", "Dartmouth College"]),
        ("Harvard", ["Harvard", "Harvard University"]),
        ("Penn", ["Penn", "University of Pennsylvania", "UPenn"]),
        ("Princeton", ["Princeton", "Princeton University"]), ("Yale", ["Yale", "Yale University"])]),
    "chess_pieces": ("chess piece", _with_lower(["King", "Queen", "Bishop", "Knight", "Pawn"]) +
                     [("Rook", ["Rook", "rook", "Castle", "castle"])]),
    "card_suits": ("suit in a standard deck of playing cards", [
        ("Hearts", ["Hearts", "hearts", "Heart", "heart"]), ("Diamonds", ["Diamonds", "diamonds", "Diamond", "diamond"]),
        ("Clubs", ["Clubs", "clubs", "Club", "club"]), ("Spades", ["Spades", "spades", "Spade", "spade"])]),
    "platonic_solids": ("Platonic solid", _with_lower(["Tetrahedron", "Octahedron", "Dodecahedron", "Icosahedron"]) +
                        [("Cube", ["Cube", "cube", "Hexahedron", "hexahedron"])]),
    "basic_tastes": ("basic taste", _with_lower(["Sweet", "Sour", "Salty", "Bitter"]) +
                     [("Umami", ["Umami", "umami", "Savory", "savory"])]),
    "dna_bases": ("DNA nucleobase", _with_lower(["Adenine", "Guanine", "Cytosine", "Thymine"])),
    "quark_flavors": ("flavor of quark", _with_lower(["Up", "Down", "Charm", "Strange", "Top", "Bottom"])),
    "galilean_moons": ("Galilean moon of Jupiter", _same(["Io", "Europa", "Ganymede", "Callisto"])),
    "dwarf_planets": ("dwarf planet", _same(["Ceres", "Pluto", "Haumea", "Makemake", "Eris"])),
    "arabian_peninsula": ("country on the Arabian Peninsula", [
        ("Saudi Arabia", ["Saudi Arabia"]), ("Yemen", ["Yemen"]), ("Oman", ["Oman"]),
        ("United Arab Emirates", ["United Arab Emirates", "UAE"]), ("Qatar", ["Qatar"]), ("Bahrain", ["Bahrain"]),
        ("Kuwait", ["Kuwait"])]),
    "taxonomic_ranks": ("taxonomic rank", _with_lower(["Domain", "Kingdom", "Phylum", "Class", "Order", "Family",
                                                       "Genus", "Species"])),
    "ancient_wonders": ("Wonder of the Ancient World", [
        ("Great Pyramid of Giza", ["Great Pyramid of Giza", "Great Pyramid", "Pyramid of Giza"]),
        ("Hanging Gardens of Babylon", ["Hanging Gardens of Babylon", "Hanging Gardens"]),
        ("Statue of Zeus at Olympia", ["Statue of Zeus at Olympia", "Statue of Zeus"]),
        ("Temple of Artemis", ["Temple of Artemis", "Temple of Artemis at Ephesus"]),
        ("Mausoleum at Halicarnassus", ["Mausoleum at Halicarnassus", "Mausoleum of Halicarnassus"]),
        ("Colossus of Rhodes", ["Colossus of Rhodes"]),
        ("Lighthouse of Alexandria", ["Lighthouse of Alexandria", "Pharos of Alexandria"])]),
    "beatles": ("member of the Beatles", [
        ("John Lennon", ["John Lennon", "John"]), ("Paul McCartney", ["Paul McCartney", "Paul"]),
        ("George Harrison", ["George Harrison", "George"]), ("Ringo Starr", ["Ringo Starr", "Ringo"])]),
    "amino_acids": ("standard amino acid", _with_lower([
        "Alanine", "Arginine", "Asparagine", "Cysteine", "Glutamine", "Glycine", "Histidine", "Isoleucine",
        "Leucine", "Lysine", "Methionine", "Phenylalanine", "Proline", "Serine", "Threonine", "Tryptophan",
        "Tyrosine", "Valine"]) + [("Aspartic acid", ["Aspartic acid", "aspartic acid", "Aspartate", "aspartate"]),
                                  ("Glutamic acid", ["Glutamic acid", "glutamic acid", "Glutamate", "glutamate"])]),
}
