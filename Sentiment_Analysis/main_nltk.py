"""
Advanced NLTK Pipeline — file-based batch analysis
Reads read.txt and produces full sentiment + emotion report
"""
import os
import string
from collections import Counter
from analysis import full_analysis

# ── Read input file ──────────────────────────────────────────────────────────
_dir  = os.path.dirname(os.path.abspath(__file__))
_file = os.path.join(_dir, 'read.txt')

try:
    text = open(_file, encoding='utf-8').read().strip()
except FileNotFoundError:
    print("read.txt not found. Please add text to read.txt")
    exit(1)

if not text:
    print("read.txt is empty.")
    exit(1)

# ── Run full analysis ────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  ADVANCED SENTIMENT ANALYSIS REPORT")
print("="*60)

result = full_analysis(text)

# 1. VADER Scores
print(f"\n📊 VADER SENTIMENT")
print(f"   Overall   : {result['overall']} ({result['intensity']})")
print(f"   Positive  : {result['positive']}%")
print(f"   Neutral   : {result['neutral']}%")
print(f"   Negative  : {result['negative']}%")
print(f"   Compound  : {result['compound']}")

# 2. TextBlob
tb = result['textblob']
if tb['polarity'] is not None:
    print(f"\n🔍 TEXTBLOB ANALYSIS")
    print(f"   Polarity     : {tb['polarity']} (-1=negative, +1=positive)")
    print(f"   Subjectivity : {tb['subjectivity']} (0=objective, 1=subjective)")
    print(f"   Assessment   : {tb['assessment']}")

# 3. Text Statistics
st = result['stats']
print(f"\n📝 TEXT STATISTICS")
print(f"   Words          : {st['word_count']}")
print(f"   Sentences      : {st['sentence_count']}")
print(f"   Characters     : {st['char_count']}")
print(f"   Avg Sent Len   : {st['avg_sentence_len']} words")
print(f"   Readability    : {st['readability']} (Flesch: {st['flesch_score']})")
print(f"   Intensifiers   : {st['intensifier_count']}")

# 4. Negation
neg = result['negation']
print(f"\n🚫 NEGATION DETECTION")
print(f"   Has Negation   : {neg['has_negation']}")
if neg['negated_phrases']:
    print(f"   Phrases        : {', '.join(neg['negated_phrases'])}")

# 5. Emotions
print(f"\n😊 EMOTION DETECTION")
print(f"   Top Emotion    : {result['top_emotion']}")
if result['emotions']:
    for emo, cnt in sorted(result['emotions'].items(), key=lambda x: -x[1])[:8]:
        bar = '█' * cnt
        print(f"   {emo:<18}: {bar} ({cnt})")
else:
    print("   No emotions detected")

# 6. Keywords
print(f"\n🔑 TOP KEYWORDS")
for kw in result['keywords'][:8]:
    print(f"   {kw['word']:<20}: {kw['count']}")

if result['bigrams']:
    print(f"\n🔗 TOP BIGRAMS")
    for bg in result['bigrams']:
        print(f"   {bg['phrase']:<25}: {bg['count']}")

# 7. Aspect Sentiment
if result['aspects']:
    print(f"\n🎯 ASPECT-BASED SENTIMENT")
    for aspect, data in result['aspects'].items():
        icon = '✅' if data['label'] == 'Positive' else ('❌' if data['label'] == 'Negative' else '➖')
        print(f"   {icon} {aspect:<14}: {data['label']} (compound: {data['compound']}, sentences: {data['sentences']})")

# 8. Sentence Breakdown
print(f"\n📋 SENTENCE-LEVEL BREAKDOWN")
for i, s in enumerate(result['sentences'], 1):
    icon = '✅' if s['label'] == 'Positive' else ('❌' if s['label'] == 'Negative' else '➖')
    print(f"   {i:>2}. {icon} [{s['compound']:+.3f}] {s['text']}")

print("\n" + "="*60 + "\n")
