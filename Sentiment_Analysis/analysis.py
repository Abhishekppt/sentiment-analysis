"""
Advanced Sentiment Analysis Engine
Features:
- VADER sentiment (word-level)
- TextBlob polarity + subjectivity
- Sentence-level sentiment breakdown
- Emotion detection via emotions.txt
- Keyword / keyphrase extraction
- Sentiment intensity classification
- Text statistics (readability, word count, avg sentence length)
- Negation detection
- Aspect-based sentiment (simple)
- Sarcasm Detection
- Toxicity Scoring
- Sentiment Momentum (Timeline/Arc)
- Confidence Score
- Writing Style Profiler
- User Intent Classification
- Psychological Indicators
- Behaviour Pattern
- OCEAN Personality Model
- Emotional Volatility
- Manipulation Detection
- Lexical Diversity
- Communication Risk Score
"""

import os
import sys
import re
import string
from collections import Counter

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# VADER
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
_vader = SentimentIntensityAnalyzer()

# TextBlob
try:
    from textblob import TextBlob
    TEXTBLOB_READY = True
except ImportError:
    TEXTBLOB_READY = False

# NLTK
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.util import ngrams
    NLTK_READY = True
except ImportError:
    NLTK_READY = False

# Emotion map
EMOTION_MAP = {}
_emo_path = os.path.join(os.path.dirname(__file__), 'emotions.txt')
try:
    with open(_emo_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip().strip(',')
            if ':' not in line:
                continue
            parts = line.split(':', 1)
            word = parts[0].strip().strip("' \"")
            emo = parts[1].strip().strip("' \",")
            if word and emo:
                EMOTION_MAP[word] = emo
except Exception:
    pass

# Negation words
NEGATIONS = {'not','no','never','neither','nor','nobody','nothing',
             'nowhere','hardly','barely','scarcely','without','cannot',
             "can't","won't","don't","didn't","isn't","wasn't","aren't",
             "weren't","hasn't","haven't","hadn't","doesn't","doesn't"}

# Intensifiers
INTENSIFIERS = {'very','extremely','absolutely','completely','totally',
                'utterly','highly','deeply','strongly','incredibly',
                'terribly','awfully','quite','rather','fairly'}


def _clean(text):
    return text.lower().translate(str.maketrans('', '', string.punctuation))


def _tokenize(text):
    cleaned = _clean(text)
    if NLTK_READY:
        try:
            tokens = word_tokenize(cleaned)
            stop = set(stopwords.words('english'))
            lemma = WordNetLemmatizer()
            return [lemma.lemmatize(w) for w in tokens if w.isalpha() and w not in stop]
        except Exception:
            pass
    return [w for w in cleaned.split() if w.isalpha()]


def _sentences(text):
    if NLTK_READY:
        try:
            return sent_tokenize(text)
        except Exception:
            pass
    return re.split(r'(?<=[.!?])\s+', text.strip())


def vader_analysis(text):
    s = _vader.polarity_scores(text)
    compound = s['compound']
    if compound >= 0.05:
        label = 'Positive'
    elif compound <= -0.05:
        label = 'Negative'
    else:
        label = 'Neutral'

    abs_c = abs(compound)
    if abs_c >= 0.75:
        intensity = 'Strong'
    elif abs_c >= 0.4:
        intensity = 'Moderate'
    elif abs_c >= 0.05:
        intensity = 'Mild'
    else:
        intensity = 'Neutral'

    return {
        'positive': round(s['pos'] * 100, 1),
        'neutral': round(s['neu'] * 100, 1),
        'negative': round(s['neg'] * 100, 1),
        'compound': round(compound, 4),
        'overall': label,
        'intensity': intensity
    }


def textblob_analysis(text):
    if not TEXTBLOB_READY:
        return {'polarity': None, 'subjectivity': None, 'assessment': None}
    blob = TextBlob(text)
    pol = round(blob.sentiment.polarity, 4)
    sub = round(blob.sentiment.subjectivity, 4)
    assessment = 'Objective' if sub < 0.4 else ('Balanced' if sub < 0.7 else 'Subjective')
    return {
        'polarity': pol,
        'subjectivity': sub,
        'assessment': assessment
    }


def sentence_breakdown(text):
    sentences = _sentences(text)
    result = []
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        s = _vader.polarity_scores(sent)
        c = s['compound']
        label = 'Positive' if c >= 0.05 else ('Negative' if c <= -0.05 else 'Neutral')
        result.append({
            'text': sent[:120] + ('…' if len(sent) > 120 else ''),
            'label': label,
            'compound': round(c, 3),
            'positive': round(s['pos'] * 100, 1),
            'negative': round(s['neg'] * 100, 1)
        })
    return result


def emotion_detection(text):
    words = _tokenize(text)
    found = [EMOTION_MAP[w] for w in words if w in EMOTION_MAP]
    counts = dict(Counter(found))
    top = max(counts, key=counts.get) if counts else 'neutral'
    return {'emotions': counts, 'top_emotion': top}


def keyword_extraction(text):
    words = _tokenize(text)
    freq = Counter(words)
    keywords = [{'word': w, 'count': c} for w, c in freq.most_common(10)]

    bigram_list = []
    if NLTK_READY:
        try:
            raw_tokens = word_tokenize(_clean(text))
            stop = set(stopwords.words('english'))
            filtered = [w for w in raw_tokens if w.isalpha() and w not in stop]
            bigram_counts = Counter(ngrams(filtered, 2))
            bigram_list = [
                {'phrase': f"{a} {b}", 'count': c}
                for (a, b), c in bigram_counts.most_common(5)
            ]
        except Exception:
            pass

    return {'keywords': keywords, 'bigrams': bigram_list}


def negation_detection(text):
    words = text.lower().split()
    negated_phrases = []
    for i, w in enumerate(words):
        clean_w = w.strip(string.punctuation)
        if clean_w in NEGATIONS and i + 1 < len(words):
            phrase = f"{clean_w} {words[i+1].strip(string.punctuation)}"
            negated_phrases.append(phrase)
    return {
        'has_negation': len(negated_phrases) > 0,
        'negated_phrases': negated_phrases[:8]
    }


def text_statistics(text):
    sentences = _sentences(text)
    words_raw = text.split()
    chars = len(text.replace(' ', ''))
    avg_sent = round(len(words_raw) / max(len(sentences), 1), 1)

    syllables = sum(_count_syllables(w) for w in words_raw)
    if len(words_raw) > 0 and len(sentences) > 0:
        flesch = 206.835 - 1.015*(len(words_raw)/len(sentences)) - 84.6*(syllables/max(len(words_raw),1))
        flesch = round(max(0, min(100, flesch)), 1)
        if flesch >= 70:
            readability = 'Easy'
        elif flesch >= 50:
            readability = 'Moderate'
        else:
            readability = 'Difficult'
    else:
        flesch, readability = 0, 'N/A'

    words_lower = [w.strip(string.punctuation).lower() for w in words_raw]
    intensifier_count = sum(1 for w in words_lower if w in INTENSIFIERS)

    return {
        'word_count': len(words_raw),
        'sentence_count': len(sentences),
        'char_count': chars,
        'avg_sentence_len': avg_sent,
        'flesch_score': flesch,
        'readability': readability,
        'intensifier_count': intensifier_count
    }


def _count_syllables(word):
    word = word.lower().strip(string.punctuation)
    count = 0
    vowels = 'aeiouy'
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith('e') and count > 1:
        count -= 1
    return max(1, count)


ASPECT_KEYWORDS = {
    'service': ['service','support','staff','agent','help','response','assist'],
    'quality': ['quality','product','item','material','build','design','feature'],
    'delivery': ['delivery','shipping','arrived','package','dispatch','courier'],
    'price': ['price','cost','expensive','cheap','value','worth','affordable'],
    'experience': ['experience','feel','feeling','overall','general','impression']
}

def aspect_sentiment(text):
    sentences = _sentences(text)
    aspects = {}
    for aspect, kws in ASPECT_KEYWORDS.items():
        related = [s for s in sentences if any(k in s.lower() for k in kws)]
        if not related:
            continue
        combined = ' '.join(related)
        s = _vader.polarity_scores(combined)
        c = s['compound']
        aspects[aspect] = {
            'label': 'Positive' if c >= 0.05 else ('Negative' if c <= -0.05 else 'Neutral'),
            'compound': round(c, 3),
            'sentences': len(related)
        }
    return aspects


SARCASM_POSITIVE = {'great','amazing','wonderful','fantastic','brilliant',
                    'awesome','perfect','excellent','love','best','nice',
                    'good','fine','sure','totally','absolutely','clearly'}
SARCASM_NEGATIVE_CONTEXT = {'but','however','unfortunately','anyway','though',
                             'yet','still','despite','although','except'}
SARCASM_PATTERNS = [
    r'oh\s+(great|sure|wow|yeah|right|really|nice|perfect|brilliant)',
    r'(yeah|yep|sure|right|totally|absolutely)\s*[!.]{1,3}',
    r'(so|very|extremely|totally)\s+(helpful|useful|great|nice|good)\s*[!.]*\s*(not)?',
    r'thanks\s+(a\s+lot|so\s+much)\s*[!.]*\s*(not|never|for\s+nothing)',
    r'wow\s*[!.]+',
    r'(clearly|obviously|definitely)\s+(not|never|wrong)',
]

def sarcasm_detection(text):
    text_lower = text.lower()
    words = set(text_lower.split())
    score = 0
    signals = []

    pos_hits = words & SARCASM_POSITIVE
    neg_hits = words & SARCASM_NEGATIVE_CONTEXT
    if pos_hits and neg_hits:
        score += 30
        signals.append("Positive words with negative context")

    for pat in SARCASM_PATTERNS:
        if re.search(pat, text_lower):
            score += 25
            signals.append("Sarcastic phrase pattern")
            break

    if re.search(r'[!?]{2,}', text):
        score += 15
        signals.append("Excessive punctuation")

    caps_words = [w for w in text.split() if w.isupper() and len(w) > 2]
    if caps_words:
        score += 10
        signals.append("Capitalized emphasis")

    vader_c = _vader.polarity_scores(text)['compound']
    if TEXTBLOB_READY:
        tb_pol = TextBlob(text).sentiment.polarity
        if (vader_c > 0.2 and tb_pol < -0.1) or (vader_c < -0.2 and tb_pol > 0.1):
            score += 20
            signals.append("Sentiment contradiction")

    score = min(score, 100)
    level = 'High' if score >= 60 else ('Possible' if score >= 30 else 'Unlikely')

    return {'score': score, 'level': level, 'signals': signals[:4]}


TOXIC_WORDS = {
    'hate':3,'kill':3,'stupid':2,'idiot':2,'moron':2,'dumb':2,'ugly':1,
    'terrible':1,'horrible':2,'awful':2,'disgusting':2,'pathetic':2,
    'useless':2,'worthless':2,'trash':2,'garbage':2,'loser':2,'fool':1,
    'liar':2,'cheat':2,'fraud':3,'scam':2,'worst':2,'failure':1,
    'incompetent':2,'ridiculous':1,'absurd':1,'nonsense':1,'rubbish':2,
    'crap':2,'damn':1,'hell':1,'jerk':2,'idiocy':2,'insane':1,'mad':1
}
TOXIC_CATEGORIES = {
    'insult': ['stupid','idiot','moron','dumb','fool','loser','jerk','incompetent'],
    'threat': ['kill','destroy','ruin','hurt','attack'],
    'profanity': ['damn','hell','crap'],
    'fraud': ['fraud','scam','cheat','liar'],
    'hate': ['hate','disgusting','pathetic','worthless','trash','garbage','rubbish']
}

def toxicity_scoring(text):
    words_lower = [w.strip(string.punctuation).lower() for w in text.split()]
    raw_score = 0
    found_words = []
    categories = {}

    for w in words_lower:
        if w in TOXIC_WORDS:
            raw_score += TOXIC_WORDS[w]
            found_words.append(w)

    for cat, kws in TOXIC_CATEGORIES.items():
        hits = [w for w in words_lower if w in kws]
        if hits:
            categories[cat] = hits

    max_possible = max(len(words_lower) * 0.5, 1)
    score = round(min((raw_score / max_possible) * 100, 100), 1)

    if score >= 60:
        level = 'High'
    elif score >= 30:
        level = 'Moderate'
    elif score >= 10:
        level = 'Low'
    else:
        level = 'Clean'

    return {
        'score': score,
        'level': level,
        'toxic_words': list(set(found_words))[:8],
        'categories': categories
    }


def sentiment_momentum(text):
    sentences = _sentences(text)
    timeline = []
    compounds = []

    for i, sent in enumerate(sentences):
        sent = sent.strip()
        if not sent:
            continue
        c = round(_vader.polarity_scores(sent)['compound'], 3)
        compounds.append(c)
        timeline.append({'index': i + 1, 'compound': c,
                         'text': sent[:80] + ('…' if len(sent) > 80 else '')})

    if not compounds:
        return {'timeline': [], 'trend': 'flat', 'swing': 0, 'arc': 'flat', 'delta': 0}

    mid = len(compounds) // 2 or 1
    first = sum(compounds[:mid]) / mid
    last = sum(compounds[mid:]) / max(len(compounds[mid:]), 1)
    delta = round(last - first, 3)

    if delta > 0.15:
        trend = 'improving'
    elif delta < -0.15:
        trend = 'declining'
    else:
        trend = 'stable'

    swing = round(max(compounds) - min(compounds), 3)

    if len(compounds) >= 3:
        peak_idx = compounds.index(max(compounds))
        if peak_idx == 0:
            arc = 'declining'
        elif peak_idx == len(compounds) - 1:
            arc = 'rising'
        elif peak_idx < len(compounds) // 2:
            arc = 'peak-early'
        else:
            arc = 'peak-late'
    else:
        arc = trend

    return {
        'timeline': timeline,
        'trend': trend,
        'delta': delta,
        'swing': swing,
        'arc': arc
    }


def confidence_score(text):
    signals = []
    weights = []

    vader_c = abs(_vader.polarity_scores(text)['compound'])
    vader_w = round(vader_c * 40, 1)
    signals.append({'name': 'VADER Strength', 'score': vader_w, 'max': 40})
    weights.append(vader_w)

    if TEXTBLOB_READY:
        tb_pol = TextBlob(text).sentiment.polarity
        vader_p = _vader.polarity_scores(text)['compound']
        agree = 1 - abs(vader_p - tb_pol) / 2
        tb_w = round(agree * 25, 1)
        signals.append({'name': 'VADER–TextBlob Agreement', 'score': tb_w, 'max': 25})
        weights.append(tb_w)
    else:
        weights.append(12)

    sents = _sentences(text)
    comps = [_vader.polarity_scores(s)['compound'] for s in sents if s.strip()]
    if len(comps) > 1:
        mean_c = sum(comps) / len(comps)
        variance = sum((c - mean_c) ** 2 for c in comps) / len(comps)
        consist = round(max(0, 1 - variance) * 20, 1)
    else:
        consist = 15
    signals.append({'name': 'Sentence Consistency', 'score': consist, 'max': 20})
    weights.append(consist)

    wc = len(text.split())
    len_w = round(min(wc / 50, 1) * 15, 1)
    signals.append({'name': 'Text Length', 'score': len_w, 'max': 15})
    weights.append(len_w)

    total = round(sum(weights), 1)
    level = 'High' if total >= 75 else ('Medium' if total >= 45 else 'Low')

    return {'score': total, 'level': level, 'signals': signals}


FORMAL_MARKERS = {'therefore','however','furthermore','consequently','nevertheless',
                  'accordingly','moreover','thus','hence','whereas','notwithstanding'}
INFORMAL_MARKERS = {'gonna','wanna','gotta','kinda','sorta','yeah','nope','yep',
                    'lol','omg','btw','tbh','imo','idk','ngl','fr','bruh'}
AGGRESSIVE_WORDS = {'demand','insist','must','immediately','unacceptable','ridiculous',
                    'outrageous','furious','disgusting','pathetic','incompetent','useless'}
CONFIDENT_WORDS = {'definitely','certainly','absolutely','clearly','obviously',
                   'undoubtedly','surely','confident','certain','positive'}
UNCERTAIN_WORDS = {'maybe','perhaps','possibly','might','could','unsure','uncertain',
                   'guess','think','suppose','probably','seems','appears'}
URGENT_WORDS = {'urgent','immediately','asap','critical','emergency',
                'deadline','priority','instant','right away','at once'}

def writing_style_profile(text):
    words_lower = [w.strip(string.punctuation).lower() for w in text.split()]
    wc = max(len(words_lower), 1)
    formality = round(sum(1 for w in words_lower if w in FORMAL_MARKERS) / wc * 100, 1)
    informality = round(sum(1 for w in words_lower if w in INFORMAL_MARKERS) / wc * 100, 1)
    aggression = round(sum(1 for w in words_lower if w in AGGRESSIVE_WORDS) / wc * 100, 1)
    confidence = round(sum(1 for w in words_lower if w in CONFIDENT_WORDS) / wc * 100, 1)
    uncertainty = round(sum(1 for w in words_lower if w in UNCERTAIN_WORDS) / wc * 100, 1)
    urgency = round(sum(1 for w in words_lower if w in URGENT_WORDS) / wc * 100, 1)
    scores = {'Formal': formality, 'Informal': informality, 'Aggressive': aggression,
              'Confident': confidence, 'Uncertain': uncertainty, 'Urgent': urgency}
    dominant = max(scores, key=scores.get) if any(scores.values()) else 'Neutral'
    sentences = _sentences(text)
    q_ratio = round(sum(1 for s in sentences if s.strip().endswith('?')) / max(len(sentences),1) * 100, 1)
    e_ratio = round(sum(1 for s in sentences if s.strip().endswith('!')) / max(len(sentences),1) * 100, 1)
    return {'formality': formality, 'informality': informality, 'aggression': aggression,
            'confidence': confidence, 'uncertainty': uncertainty, 'urgency': urgency,
            'dominant_style': dominant, 'question_ratio': q_ratio, 'exclamation_ratio': e_ratio}


INTENT_PATTERNS = {
    'Complaint': ['terrible','awful','horrible','worst','broken','failed','disappointed',
                  'unacceptable','refund','complaint','issue','problem','bug','error','wrong'],
    'Praise': ['excellent','amazing','wonderful','fantastic','love','great','best',
               'perfect','outstanding','brilliant','superb','impressed','thank'],
    'Query': ['how','what','when','where','why','which','can you','could you',
              'is there','do you','does it','will it','would it'],
    'Request': ['please','kindly','could you','would you','need','want','require',
                'looking for','help me','assist','provide','send'],
    'Feedback': ['suggest','improve','better','should','recommend','consider',
                 'feature','update','change','add','remove','fix'],
    'Threat': ['sue','legal','lawyer','court','report','expose','viral','media',
               'authority','police','action','consequences'],
}

def user_intent(text):
    text_lower = text.lower()
    scores = {}
    for intent, kws in INTENT_PATTERNS.items():
        hit = sum(1 for kw in kws if kw in text_lower)
        if hit:
            scores[intent] = hit
    if not scores:
        return {'primary': 'General', 'secondary': None, 'scores': {}}
    sorted_intents = sorted(scores.items(), key=lambda x: -x[1])
    return {'primary': sorted_intents[0][0],
            'secondary': sorted_intents[1][0] if len(sorted_intents) > 1 else None,
            'scores': scores}


STRESS_WORDS = {'stressed','overwhelmed','exhausted','tired','anxious','worried',
                'panic','pressure','burden','struggling','desperate','helpless'}
DECEPTION_MARKERS = {'honestly','truthfully','believe me','trust me','i swear',
                     'to be honest','frankly','sincerely','i promise','i guarantee'}
COGNITIVE_LOAD = {'complex','complicated','confusing','difficult','hard',
                  'unclear','ambiguous','vague','uncertain','mixed'}

def psychological_indicators(text):
    text_lower = text.lower()
    words_lower = [w.strip(string.punctuation) for w in text_lower.split()]
    wc = max(len(words_lower), 1)
    stress_score = round(sum(1 for w in words_lower if w in STRESS_WORDS) / wc * 100, 1)
    deception_hits = [m for m in DECEPTION_MARKERS if m in text_lower]
    deception_score = round(min(len(deception_hits) * 20, 100), 1)
    cog_load = round(sum(1 for w in words_lower if w in COGNITIVE_LOAD) / wc * 100, 1)
    self_refs = sum(1 for w in words_lower if w in {'i','me','my','myself','mine'})
    self_ref_ratio = round(self_refs / wc * 100, 1)
    hedge_words = {'maybe','perhaps','possibly','might','could','seem','appears',
                   'somewhat','fairly','rather'}
    hedging = round(sum(1 for w in words_lower if w in hedge_words) / wc * 100, 1)
    return {'stress_score': stress_score, 'deception_score': deception_score,
            'deception_markers': deception_hits[:4], 'cognitive_load': cog_load,
            'self_ref_ratio': self_ref_ratio, 'hedging_score': hedging}


OCEAN_LEXICON = {
    'openness': {
        'pos': {'creative','imagine','curious','explore','novel','idea','wonder','dream',
                'artistic','innovative','unique','diverse','philosophy','abstract','theory'},
        'neg': {'routine','traditional','conventional','simple','plain','ordinary','basic'}
    },
    'conscientiousness': {
        'pos': {'organized','plan','careful','detail','responsible','thorough','disciplined',
                'punctual','systematic','precise','efficient','goal','achieve','complete'},
        'neg': {'careless','lazy','messy','disorganized','impulsive','forget','procrastinate'}
    },
    'extraversion': {
        'pos': {'excited','fun','party','social','talk','friends','energy','outgoing',
                'enthusiastic','lively','active','bold','adventure','together','share'},
        'neg': {'alone','quiet','shy','reserved','introvert','solitude','private','silent'}
    },
    'agreeableness': {
        'pos': {'kind','helpful','cooperative','trust','warm','gentle','empathy','care',
                'support','generous','polite','friendly','compassion','understand','forgive'},
        'neg': {'selfish','rude','hostile','aggressive','cold','harsh','critical','blame'}
    },
    'neuroticism': {
        'pos': {'anxious','worried','stressed','nervous','fear','upset','tense','moody',
                'sensitive','emotional','overwhelmed','panic','insecure','doubt','fragile'},
        'neg': {'calm','stable','relaxed','secure','confident','steady','composed','balanced'}
    }
}

def ocean_personality(text):
    words = set(_clean(text).split())
    scores = {}
    for trait, lexicon in OCEAN_LEXICON.items():
        pos = len(words & lexicon['pos'])
        neg = len(words & lexicon['neg'])
        raw = pos - neg
        score = round(min(max(50 + raw * 8, 0), 100), 1)
        scores[trait] = {
            'score': score,
            'level': 'High' if score >= 65 else ('Low' if score <= 35 else 'Moderate'),
            'pos_hits': pos, 'neg_hits': neg
        }
    dominant = max(scores, key=lambda t: abs(scores[t]['score'] - 50))
    return {'traits': scores, 'dominant_trait': dominant}


MANIP_PATTERNS = {
    'guilt_tripping': [
        r'after everything (i|we) (did|have done)',
        r'you (never|always|don\'t)',
        r'(nobody|no one) cares',
        r'i (sacrificed|gave up|did) (everything|so much)',
        r'you (made|make) me feel',
        r'because of you',
    ],
    'gaslighting': [
        r'that (never|didn\'t) happen',
        r'you\'re (crazy|overreacting|too sensitive|imagining)',
        r'you (always|never) (exaggerate|misunderstand)',
        r'(everyone|nobody) (agrees|thinks) (with you|so)',
        r'you\'re (being|acting) (dramatic|paranoid)',
    ],
    'fear_mongering': [
        r'(if you don\'t|unless you)',
        r'(terrible|horrible|disaster|catastrophe) will (happen|occur)',
        r'you (will|would) (regret|suffer|lose)',
        r'(danger|risk|threat|warning)',
        r'(everyone|people) (is|are) (against|watching)',
    ],
    'love_bombing': [
        r'you\'re (the only|my everything|perfect|amazing)',
        r'i (have never|never) (felt|loved|met) (like this|anyone)',
        r'(destiny|meant to be|soulmate)',
        r'(always|forever) (be|love|need) you',
    ],
    'victimhood': [
        r'(poor|unfortunate) me',
        r'(nobody|no one) (understands|helps|cares about) me',
        r'i (always|never) (get|have|receive)',
        r'(life|everything|everyone) (is|are) (against|unfair to) me',
    ]
}

def manipulation_detection(text):
    text_lower = text.lower()
    found = {}
    total_score = 0
    for tactic, patterns in MANIP_PATTERNS.items():
        hits = [p for p in patterns if re.search(p, text_lower)]
        if hits:
            found[tactic] = len(hits)
            total_score += len(hits) * 20
    score = round(min(total_score, 100), 1)
    level = 'High' if score >= 60 else ('Possible' if score >= 20 else 'None')
    return {'score': score, 'level': level, 'tactics': found}


def lexical_diversity(text):
    words_raw = [w.strip(string.punctuation).lower() for w in text.split() if w.strip(string.punctuation)]
    if not words_raw:
        return {'ttr': 0, 'unique_words': 0, 'total_words': 0,
                'richness': 'N/A', 'avg_word_len': 0, 'long_word_ratio': 0}
    total = len(words_raw)
    unique = len(set(words_raw))
    ttr = round(unique / total, 3)
    avg_len = round(sum(len(w) for w in words_raw) / total, 2)
    long_wds = sum(1 for w in words_raw if len(w) >= 7)
    long_ratio = round(long_wds / total * 100, 1)
    richness = 'Rich' if ttr >= 0.7 else ('Moderate' if ttr >= 0.4 else 'Repetitive')
    return {'ttr': ttr, 'unique_words': unique, 'total_words': total,
            'richness': richness, 'avg_word_len': avg_len, 'long_word_ratio': long_ratio}


def emotional_volatility(text):
    sentences = _sentences(text)
    comps = [_vader.polarity_scores(s.strip())['compound']
             for s in sentences if s.strip()]
    if len(comps) < 2:
        return {'score': 0, 'level': 'Stable', 'shifts': 0, 'max_swing': 0, 'pattern': []}

    shifts = 0
    pattern = []
    for i in range(1, len(comps)):
        delta = comps[i] - comps[i-1]
        if abs(delta) > 0.3:
            shifts += 1
        direction = 'up' if delta > 0.1 else ('down' if delta < -0.1 else 'flat')
        pattern.append(direction)

    max_swing = round(max(comps) - min(comps), 3)
    volatility = round(min((shifts / max(len(comps)-1, 1)) * 100 + max_swing * 30, 100), 1)
    level = 'High' if volatility >= 60 else ('Moderate' if volatility >= 30 else 'Stable')

    return {'score': volatility, 'level': level,
            'shifts': shifts, 'max_swing': max_swing, 'pattern': pattern}


def communication_risk(text, toxicity_r, sarcasm_r, manip_r, psych_r):
    flags = []
    score = 0

    if toxicity_r.get('score', 0) >= 30:
        score += toxicity_r['score'] * 0.30
        flags.append(f"Toxic content ({toxicity_r['level']})")

    if sarcasm_r.get('score', 0) >= 40:
        score += sarcasm_r['score'] * 0.20
        flags.append(f"Sarcasm detected ({sarcasm_r['level']})")

    if manip_r.get('score', 0) >= 20:
        score += manip_r['score'] * 0.30
        tactics = ', '.join(manip_r.get('tactics', {}).keys())
        flags.append(f"Manipulation: {tactics}")

    if psych_r.get('stress_score', 0) >= 5:
        score += psych_r['stress_score'] * 0.10
        flags.append("Elevated stress signals")

    if psych_r.get('deception_score', 0) >= 20:
        score += psych_r['deception_score'] * 0.10
        flags.append("Deception markers present")

    score = round(min(score, 100), 1)
    level = 'Critical' if score >= 70 else ('High' if score >= 45 else
            ('Moderate' if score >= 20 else 'Low'))
    color = {'Critical': '#e74c3c', 'High': '#e67e22',
             'Moderate': '#f39c12', 'Low': '#2ecc71'}[level]
    return {'score': score, 'level': level, 'color': color, 'flags': flags}


def behaviour_pattern(text, typing_data=None):
    wc = len(text.split())
    result = {'word_count': wc}
    if typing_data:
        time_ms = typing_data.get('time_ms', 0)
        bk = typing_data.get('backspace_count', 0)
        pauses = typing_data.get('pause_count', 0)
        wpm = round((wc / max(time_ms, 1)) * 60000, 1) if time_ms else None
        result.update({
            'typing_speed_wpm': wpm,
            'hesitation_index': round(bk / max(wc, 1), 2),
            'pause_rate': round(pauses / max(wc, 1), 2),
            'backspace_count': bk,
            'engagement_level': 'High' if wpm and wpm > 40 else ('Medium' if wpm and wpm > 20 else 'Low')
        })
    return result


def full_analysis(text, typing_data=None):
    tox = toxicity_scoring(text)
    sarc = sarcasm_detection(text)
    psyc = psychological_indicators(text)
    manip = manipulation_detection(text)
    return {
        **vader_analysis(text),
        'textblob': textblob_analysis(text),
        'sentences': sentence_breakdown(text),
        **emotion_detection(text),
        **keyword_extraction(text),
        'negation': negation_detection(text),
        'stats': text_statistics(text),
        'aspects': aspect_sentiment(text),
        'sarcasm': sarc,
        'toxicity': tox,
        'momentum': sentiment_momentum(text),
        'confidence': confidence_score(text),
        'style': writing_style_profile(text),
        'intent': user_intent(text),
        'psych': psyc,
        'behaviour': behaviour_pattern(text, typing_data),
        'ocean': ocean_personality(text),
        'volatility': emotional_volatility(text),
        'manipulation': manip,
        'lexical': lexical_diversity(text),
        'risk': communication_risk(text, tox, sarc, manip, psyc),
    }