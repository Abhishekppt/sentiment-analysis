"""
Settings — Auto-download all required NLTK data packages
Run this once before using the sentiment analysis pipeline.
"""
import nltk
import subprocess
import sys

REQUIRED = [
    'punkt',
    'punkt_tab',
    'stopwords',
    'wordnet',
    'omw-1.4',
    'averaged_perceptron_tagger',
    'vader_lexicon'
]

print("Downloading required NLTK packages...")
for pkg in REQUIRED:
    try:
        nltk.download(pkg, quiet=False)
        print(f"  ✅ {pkg}")
    except Exception as e:
        print(f"  ❌ {pkg} — {e}")

# Install textblob if missing
try:
    from textblob import TextBlob
    print("\n  ✅ textblob already installed")
except ImportError:
    print("\n  Installing textblob...")
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'textblob'])
    print("  ✅ textblob installed")

print("\nAll dependencies ready. You can now run main_nltk.py\n")
