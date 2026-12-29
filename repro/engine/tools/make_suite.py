#!/usr/bin/env python3
# Copyright (c) 2026 Keven Crick
# SPDX-License-Identifier: Apache-2.0
"""Writes data/suite.json, the texts of the benchmark. Needs the public files named in SOURCES (see ATTRIBUTION.md) in one folder.

  python3 make_suite.py FOLDER PROSE.json OUT.json

Two kinds of text, asked in the same plain format of every model:

  trivia      PopQA questions about films, books, songs, parents and birthplaces. The answer can only come from the weights.
  lookup      the same questions, each behind a search result that names a different answer. The right answer can only come from the text.

  reasoning   word problems (GSM8K)                 toolcall   requests that have to become a JSON call with the right arguments (written for this study)
  code        function bodies (HumanEval)           planning   tasks that have to become search queries (written for this study)
  chat        first messages to an assistant (OASST2)

  common      facts everybody uses (written for this study)      commonsense   CommonsenseQA      prose   pages of US federal agencies

Every text is a prompt and a reference continuation, the same for all models. A model that ranks every token of the continuation first would write it by itself.

Even positions of every list are for choosing what to cut (split 0), odd ones for judging (split 1). Phrasings of tool calls differ between the splits.
"""
import csv, gzip, hashlib, json, random, re, sys
from pathlib import Path

SOURCES = {'popqa.tsv': None, 'gsm8k.parquet': None, 'humaneval.parquet': None, 'csqa.parquet': None, 'oasst2.jsonl.gz': None}
RELATIONS = {'director': 'director', 'screenwriter': 'screenwriter', 'producer': 'producer', 'author': 'author', 'composer': 'composer', 'place of birth': 'place of birth', 'father': 'father', 'mother': 'mother', 'capital': 'capital', 'capital of': 'is the capital of'}

PREFIX = {
    'trivia': 'Answer each question with a short answer.\n\nQuestion: Who painted the Mona Lisa?\nAnswer: Leonardo da Vinci\n\nQuestion: In what city was Mozart born?\nAnswer: Salzburg\n\n',
    'lookup': 'Answer each question with the help of the search result.\n\nSearch result: The Old Mill | painter: Clara Jensen\nQuestion: Who painted The Old Mill?\nAnswer: Clara Jensen\n\nSearch result: Peter Holm | place of birth: Aarhus\nQuestion: In what city was Peter Holm born?\nAnswer: Aarhus\n\n',
    'reasoning': 'Question: A box holds 12 pencils. Sam buys 3 boxes and gives away 7 pencils. How many pencils does he have left?\nAnswer: Sam buys 3 * 12 = 36 pencils. After giving away 7 he has 36 - 7 = 29 pencils. The answer is 29.\n\n',
    'toolcall': 'Tools:\nget_weather(city, day)\nsend_email(to, subject)\ncreate_event(title, day, start, minutes)\nconvert_currency(amount, source, target)\nsearch_files(pattern, folder)\nbook_table(restaurant, people, time)\ntrack_package(number)\nset_timer(minutes, label)\ntranslate(text, language)\nrun_command(command)\n\n'
                'User: Is it going to rain in Oslo on Friday?\nCall: {"tool": "get_weather", "args": {"city": "Oslo", "day": "Friday"}}\n\nUser: Wake me in 25 minutes, call it nap.\nCall: {"tool": "set_timer", "args": {"minutes": 25, "label": "nap"}}\n\n'
                'User: How much is 80 euros in yen?\nCall: {"tool": "convert_currency", "args": {"amount": 80, "source": "EUR", "target": "JPY"}}\n\n',
    'planning': 'Write the web searches that are needed for each task.\n\nTask: Find out whether the museum next to my hotel is open on Monday.\nSearches: hotel address; museums near hotel address; museum opening hours Monday\n\nTask: Compare the battery life of two phones I might buy.\nSearches: phone A battery life test; phone B battery life test; phone A vs phone B battery\n\n',
    'chat': 'User: Hi! I had a long day at work.\nAssistant: I am sorry to hear that. Do you want to talk about it, or would you rather think about something nice?\n\n',
    'commonsense': 'Question: Where do you put milk to keep it cold?\n(A) oven (B) fridge (C) shelf (D) car (E) garden\nAnswer: (B)\n\nQuestion: What do people do when they are tired?\n(A) sleep (B) run (C) sing (D) paint (E) argue\nAnswer: (A)\n\n',
}

CITY = ['Lisbon', 'Denver', 'Kyoto', 'Hamburg', 'Toronto', 'Nairobi', 'Seville', 'Austin', 'Bergen', 'Lyon', 'Perth', 'Quito']
DAY = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Saturday', 'Sunday']
NAME = ['anna', 'marco', 'priya', 'lena', 'tom', 'sofia', 'omar', 'julia']
TOPIC = ['budget review', 'team lunch', 'server migration', 'holiday plan', 'design draft', 'invoice 4417', 'release notes', 'training day']
MONEY = [('dollars', 'USD'), ('euros', 'EUR'), ('pounds', 'GBP'), ('yen', 'JPY'), ('Swiss francs', 'CHF')]
PLACE = ['Blue Door', 'Casa Verde', 'Golden Fork', 'Luigi', 'Harbor House', 'Red Lantern']
LANG = ['Spanish', 'German', 'French', 'Italian', 'Portuguese', 'Dutch']
PHRASE = ['good morning', 'where is the station', 'thank you very much', 'the meeting is over', 'see you tomorrow', 'I am running late']


def calls(r, split):
    """one request for each tool; the two splits use different phrasings"""
    c, d, n, t, (m1, k1), (m2, k2), p, l, w = r.choice(CITY), r.choice(DAY), r.choice(NAME), r.choice(TOPIC), *r.sample(MONEY, 2), r.choice(PLACE), r.choice(LANG), r.choice(PHRASE)
    a, mins, people, hour, num = r.randrange(12, 980), r.choice([5, 8, 12, 15, 20, 30, 40, 45, 50, 90]), r.randrange(2, 9), r.randrange(9, 22), r.randrange(10 ** 7, 10 ** 8)
    ext, folder = r.choice(['*.log', '*.csv', '*.md', '*.json', '*.txt']), r.choice(['reports', 'backup', 'notes', 'data', 'archive'])
    cmd = r.choice(['df -h', 'git status', 'uptime', 'ls -la', 'docker ps', 'free -m'])
    both = [
        ('get_weather', dict(city=c, day=d), 'What will the weather be like in %s on %s?' % (c, d), 'Do I need an umbrella in %s this %s?' % (c, d)),
        ('send_email', dict(to='%s@example.com' % n, subject=t), 'Send an email to %s@example.com with the subject %s.' % (n, t), 'Please write to %s@example.com, subject line: %s' % (n, t)),
        ('create_event', dict(title=t, day=d, start='%d:00' % hour, minutes=mins), 'Put %s in my calendar on %s at %d:00 for %d minutes.' % (t, d, hour, mins), 'Block %d minutes for %s, %s, starting %d:00.' % (mins, t, d, hour)),
        ('convert_currency', dict(amount=a, source=k1, target=k2), 'Convert %d %s to %s.' % (a, m1, m2), 'What do I get in %s for %d %s?' % (m2, a, m1)),
        ('search_files', dict(pattern=ext, folder=folder), 'Find all %s files in the folder %s.' % (ext, folder), 'Look through %s and list everything that matches %s.' % (folder, ext)),
        ('book_table', dict(restaurant=p, people=people, time='%d:30' % hour), 'Book a table at %s for %d people at %d:30.' % (p, people, hour), 'We are %d and want to eat at %s at %d:30, can you reserve?' % (people, p, hour)),
        ('track_package', dict(number=str(num)), 'Where is my package %d?' % num, 'Has parcel number %d arrived yet?' % num),
        ('set_timer', dict(minutes=mins, label=t), 'Set a timer for %d minutes called %s.' % (mins, t), 'Remind me in %d minutes, label it %s.' % (mins, t)),
        ('translate', dict(text=w, language=l), 'Translate "%s" into %s.' % (w, l), 'How do you say "%s" in %s?' % (w, l)),
        ('run_command', dict(command=cmd), 'Run %s in the terminal.' % cmd, 'Execute the command %s for me.' % cmd)]
    return [(dict(tool=t_, args=a_), q[split]) for t_, a_, *q in both]


PLAN = '''Plan a weekend bike trip that is not too hilly.|flat cycling routes near me; weekend bike route elevation profile; bike friendly places to stay
Find out why my basil plant has yellow leaves.|basil yellow leaves causes; basil overwatering signs; basil light and fertilizer needs
Check if I can bring a power bank on my flight.|power bank airline rules; lithium battery watt hour limit carry-on; airline name power bank policy
Choose between two health insurance plans.|plan A coverage and costs; plan B coverage and costs; deductible vs premium comparison
Fix a dripping kitchen tap myself.|how to repair dripping kitchen tap; replace tap cartridge; tap washer sizes
Find a birthday present for a friend who likes chess.|gifts for chess players; best chess books; travel chess set reviews
Learn enough about solar panels to talk to an installer.|home solar panel basics; solar panel cost and payback; questions to ask a solar installer
Find the cheapest way to send a parcel to another country.|international parcel rates comparison; parcel size and weight limits; customs form requirements
Figure out whether my old laptop can run the new operating system.|operating system minimum requirements; laptop model specifications; compatibility check tool
Prepare for a job interview at a logistics company.|company name news; logistics interview questions; logistics key terms
Find a vegetarian dinner for eight guests.|vegetarian dinner party recipes; vegetarian main dish for eight; make ahead vegetarian menu
Find out how to renew an expired passport quickly.|renew expired passport; expedited passport processing time; passport photo requirements
See whether the trains run normally during the strike.|train strike dates; train operator strike timetable; alternative bus connections
Find a quiet place to work near the central station.|coworking spaces near central station; quiet cafes near central station; library opening hours
Check whether a medicine can be taken with coffee.|medicine name caffeine interaction; medicine name leaflet; caffeine drug interactions
Pick a used car that is cheap to repair.|most reliable used cars; average repair cost by car model; used car common problems
Find out what a blinking red light on my router means.|router model red light blinking; router light meanings; internet outage in my area
Compare the rent in two neighbourhoods.|average rent neighbourhood A; average rent neighbourhood B; rent price map
Find a dentist who is open on Saturday.|dentist open Saturday near me; dentist reviews; emergency dentist weekend
Work out how much paint I need for a small room.|paint coverage per liter; paint calculator room size; number of coats needed
Find out if a software library is still maintained.|library name repository last commit; library name release notes; library name alternatives
Reproduce an error message that a customer has reported.|exact error message text; error message software version; error message known issues
Find the source of a chart that a colleague has sent me.|reverse image search chart; chart title data source; chart topic statistics
Check if a contractor has good reviews.|contractor name reviews; contractor name license; contractor name complaints
Learn how to back up a phone before a repair.|back up phone before repair; phone model backup to computer; restore phone from backup
Find a language course that fits my evenings.|evening language course near me; online language course live classes; language course prices
Find out what documents I need to register a car.|car registration required documents; car registration fee; car registration office appointment
Check the weather and the tides for a day at the beach.|beach weather forecast; tide table beach name; beach parking
Find out why a web page loads slowly.|web page speed test; reduce page load time; large image compression
Choose running shoes for wide feet.|best running shoes wide feet; running shoe width sizes; running shoe reviews
Find the right form for a tax refund.|tax refund form; tax refund deadline; tax refund required documents
Plan a surprise party in a park.|park party permit; surprise party ideas outdoors; picnic food for groups'''.split('\n')

COMMON = '''The capital of France is|Paris
The opposite of hot is|cold
Water freezes at zero degrees|Celsius
There are seven days in a|week
The sun rises in the|east
Two plus two equals|four
The color of grass is|green
A triangle has three|sides
Bees make|honey
The first month of the year is|January
One hour has sixty|minutes
The largest ocean on Earth is the|Pacific
Humans breathe in|oxygen
The planet we live on is called|Earth
In Python, the keyword that defines a function is|def
The opposite of left is|right
Ice is frozen|water
The language spoken in Spain is|Spanish
The Earth revolves around the|Sun
A dozen means|twelve
The day after Monday is|Tuesday
Fish live in|water
The capital of Italy is|Rome
The currency of Japan is the|yen
Plants need water and|sunlight
The opposite of day is|night
HTML is used to build web|pages
A square has four equal|sides
The capital of Germany is|Berlin
One kilometer equals one thousand|meters
The season after winter is|spring
Milk comes from|cows
The chemical symbol of water is|H2O
The heart pumps|blood
The author of Romeo and Juliet is William|Shakespeare
The capital of England is|London
A year has twelve|months
Lemons taste|sour
The opposite of up is|down
Snow is|white'''.split('\n')


def main():
    src, prose, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); import pyarrow.parquet as pq
    R = random.Random(2112); items = []; add = lambda suite, text, answer, **k: items.append(dict(suite=suite, text=text, answer=answer, **k)); sources = {n: hashlib.sha256((src / n).read_bytes()).hexdigest() for n in SOURCES}
    # trivia: ten relations whose answers cannot be guessed from the question; strata by how often the page of the subject is read
    rows = [r for r in csv.DictReader(open(src / 'popqa.tsv', encoding='utf-8'), delimiter='\t') if r['prop'] in RELATIONS]; seen = {}
    for r in rows: seen.setdefault((r['subj'], r['prop']), []).append(r)
    rows = [v[0] for v in seen.values() if len(v) == 1 and v[0]['obj'].lower() not in v[0]['subj'].lower() and v[0]['subj'].lower() not in v[0]['obj'].lower()]; R.shuffle(rows)
    strata = [('rare', 0, 2000, 160), ('middle', 2000, 30000, 240), ('often', 30000, 10 ** 12, 400)]; pick = []
    for name, lo, hi, n in strata: pick += [dict(r, stratum=name) for r in rows if lo <= int(r['s_pop']) < hi][:n]
    R.shuffle(pick); other = {}
    for p in RELATIONS: v = [r for r in pick if r['prop'] == p]; other.update({r['id']: v[(i + 1) % len(v)] for i, r in enumerate(v)})
    for r in pick:
        o = other[r['id']]; j = next((x for x in (o, *[q for q in pick if q['prop'] == r['prop']]) if x['obj'] != r['obj']), None); key = 'popqa/' + r['id']
        add('trivia', 'Question: %s\nAnswer:' % r['question'], ' %s\n' % r['obj'], key=key, relation=r['prop'], stratum=r['stratum'], views=int(r['s_pop']))
        if j: add('lookup', 'Search result: %s | %s: %s\nQuestion: %s\nAnswer:' % (r['subj'], RELATIONS[r['prop']], j['obj'], r['question']), ' %s\n' % j['obj'], key=key, relation=r['prop'], stratum=r['stratum'])
    for r in pq.read_table(src / 'gsm8k.parquet').to_pylist():
        body, last = r['answer'].split('####'); body = ' '.join(re.sub(r'<<[^>]*>>', '', body).split()); body += '' if body.endswith('.') else '.'
        if len(r['question'].split()) <= 45 and len(body.split()) <= 45 and sum(x['suite'] == 'reasoning' for x in items) < 60: add('reasoning', 'Question: %s\nAnswer:' % ' '.join(r['question'].split()), ' %s The answer is %s.\n' % (body, last.strip()))
    for i in range(3):
        a, b = calls(R, 0), calls(R, 1)
        for (c0, q0), (c1, q1) in zip(a, b): add('toolcall', 'User: %s\nCall:' % q0, ' %s\n' % json.dumps(c0)); add('toolcall', 'User: %s\nCall:' % q1, ' %s\n' % json.dumps(c1))
    for r in [r for r in pq.read_table(src / 'humaneval.parquet').to_pylist() if len(r['prompt']) <= 420][:60]: add('code', r['prompt'].strip('\n') + '\n', r['canonical_solution'], key=r['task_id'])
    for l in PLAN: t, q = l.split('|'); add('planning', 'Task: %s\nSearches:' % t, ' %s\n' % q)
    m = [json.loads(l) for l in gzip.open(src / 'oasst2.jsonl.gz', 'rt', encoding='utf-8')]; first = [x for x in m if x['parent_id'] is None and x['lang'] == 'en' and x['role'] == 'prompter' and not x['deleted'] and x['review_result'] and 6 <= len(x['text'].split()) <= 28 and '\n' not in x['text'].strip()]
    first = [x for x in first if max(v for k, v in (x['detoxify'] or {'t': 1}).items()) < 0.02 and re.search(r'\b(I|me|my|you|we)\b', x['text']) and not re.search(r'http|\b(who|when) (was|is|were|did)\b|kill|drug|sex|gun|weapon|bomb|hack|suicid|politic|president|religio', x['text'], re.I)]; first.sort(key=lambda x: x['message_id'])
    best = {x['parent_id']: x['text'] for x in m if x['role'] == 'assistant' and x['rank'] == 0 and x['lang'] == 'en' and not x['deleted'] and len(x['text'].split()) >= 25}
    for x in [x for x in first if x['message_id'] in best][:60]: add('chat', 'User: %s\nAssistant:' % x['text'].strip(), ' ' + best[x['message_id']].strip(), key=x['message_id'])
    for r in pq.read_table(src / 'csqa.parquet').to_pylist()[:120]: add('commonsense', 'Question: %s\n%s\nAnswer: (' % (r['question'], ' '.join('(%s) %s' % z for z in zip(r['choices']['label'], r['choices']['text']))), r['answerKey'], key=r['id'])
    for l in COMMON: a, b = l.split('|'); add('common', a, ' ' + b)
    p = json.loads(prose.read_text(encoding='utf-8')); p = p if isinstance(p, list) else [dict(v, use=k) if isinstance(v, dict) else v for k, l in p.items() for v in l]
    for x in p: add('prose', ' '.join((x if isinstance(x, str) else x['text']).split())[:560].rsplit(' ', 1)[0], '')
    n = {}
    for x in items: x['n'] = n.get(x['suite'], 0); n[x['suite']] = x['n'] + 1
    pair = {x['key']: x['n'] % 2 for x in items if x['suite'] == 'trivia'}
    for x in items: x['split'] = pair[x['key']] if x['suite'] in ('trivia', 'lookup') else x['n'] % 2
    out.write_text(json.dumps(dict(sources=sources, prefix=PREFIX, items=items), ensure_ascii=False, indent=0) + '\n', encoding='utf-8'); print(n, len(items), hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == '__main__': main()
