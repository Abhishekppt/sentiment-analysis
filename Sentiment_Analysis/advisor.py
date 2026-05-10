"""
AI Decision Advisor Engine
Multi-domain agents: Finance, Health, Learning, Productivity, Predictive Needs
Memory-based personalization, bias control, explainable outputs
"""

import re
import json
import time
from collections import defaultdict, deque
from datetime import datetime

# ── In-memory user session store (per session_id) ────────────────────────────
_USER_MEMORY = defaultdict(lambda: {
    'history': deque(maxlen=50),
    'profile': {},
    'created': datetime.now().isoformat()
})


def get_memory(session_id: str) -> dict:
    return _USER_MEMORY[session_id]


def update_memory(session_id: str, analysis: dict, domain_advice: dict):
    mem = _USER_MEMORY[session_id]
    mem['history'].append({
        'ts': datetime.now().isoformat(),
        'sentiment': analysis.get('overall'),
        'emotion': analysis.get('top_emotion'),
        'intent': analysis.get('intent', {}).get('primary'),
        'risk': analysis.get('risk', {}).get('level'),
        'domains': list(domain_advice.keys())
    })
    # Update rolling profile
    profile = mem['profile']
    profile['total_analyses'] = profile.get('total_analyses', 0) + 1
    sentiments = [h['sentiment'] for h in mem['history'] if h.get('sentiment')]
    if sentiments:
        pos = sentiments.count('Positive')
        neg = sentiments.count('Negative')
        total = len(sentiments)
        profile['positivity_ratio'] = round(pos / total, 2)
        profile['negativity_ratio'] = round(neg / total, 2)
        profile['dominant_mood'] = 'Positive' if pos > neg else ('Negative' if neg > pos else 'Neutral')
    emotions = [h['emotion'] for h in mem['history'] if h.get('emotion')]
    if emotions:
        from collections import Counter
        top = Counter(emotions).most_common(3)
        profile['frequent_emotions'] = [e for e, _ in top]
    intents = [h['intent'] for h in mem['history'] if h.get('intent')]
    if intents:
        from collections import Counter
        profile['frequent_intents'] = [i for i, _ in Counter(intents).most_common(3)]


def get_user_profile_summary(session_id: str) -> dict:
    mem = _USER_MEMORY[session_id]
    return {
        'profile': mem['profile'],
        'history_count': len(mem['history']),
        'recent': list(mem['history'])[-5:]
    }


# ── Finance Advisor Agent ─────────────────────────────────────────────────────
FINANCE_KEYWORDS = {
    'stress': ['debt', 'loan', 'broke', 'bankrupt', 'overdraft', 'owe', 'bills', 'afford',
               'expensive', 'costly', 'budget', 'savings', 'invest', 'money', 'financial',
               'salary', 'income', 'expense', 'credit', 'mortgage', 'rent', 'tax'],
    'positive': ['profit', 'gain', 'rich', 'wealthy', 'bonus', 'raise', 'promotion',
                 'investment', 'returns', 'dividend', 'savings', 'afford'],
    'negative': ['debt', 'loan', 'broke', 'bankrupt', 'overdraft', 'owe', 'bills',
                 'expensive', 'costly', 'loss', 'deficit', 'penalty', 'fine']
}

FINANCE_ADVICE = {
    'debt': [
        "Consider the debt avalanche method — pay minimums on all debts, then attack the highest-interest one first.",
        "A debt consolidation loan can simplify payments and potentially lower your interest rate.",
        "Track every expense for 30 days — most people find 15-20% they can redirect to debt repayment."
    ],
    'savings': [
        "Automate savings: set up an auto-transfer on payday before you can spend it.",
        "The 50/30/20 rule: 50% needs, 30% wants, 20% savings/debt — a solid starting framework.",
        "Even ₹500/month invested consistently beats a large lump sum invested irregularly."
    ],
    'investment': [
        "Diversify across asset classes: equities, bonds, and index funds reduce single-point risk.",
        "Low-cost index funds (like Nifty 50 ETFs) outperform most actively managed funds long-term.",
        "Never invest money you'll need within 3 years — market volatility can erode short-term capital."
    ],
    'budget': [
        "Zero-based budgeting assigns every rupee a job — income minus expenses equals zero.",
        "Review subscriptions monthly — the average person pays for 3-4 services they rarely use.",
        "Use the 24-hour rule before any non-essential purchase over ₹2000."
    ],
    'general': [
        "Build a 3-6 month emergency fund before aggressive investing.",
        "Your net worth = assets minus liabilities. Track it monthly to stay motivated.",
        "Financial stress is real — consider speaking with a certified financial planner."
    ]
}


def finance_advisor(text: str, sentiment: dict, profile: dict) -> dict:
    text_lower = text.lower()
    words = set(re.sub(r'[^\w\s]', '', text_lower).split())
    hits = {kw for kw in FINANCE_KEYWORDS['stress'] if kw in text_lower}
    if not hits:
        return None

    neg_hits = words & set(FINANCE_KEYWORDS['negative'])
    pos_hits = words & set(FINANCE_KEYWORDS['positive'])
    stress_level = 'High' if len(neg_hits) >= 3 else ('Moderate' if neg_hits else 'Low')

    # Pick advice category
    if any(w in text_lower for w in ['debt', 'loan', 'owe', 'overdraft']):
        category = 'debt'
    elif any(w in text_lower for w in ['invest', 'stock', 'fund', 'portfolio', 'returns']):
        category = 'investment'
    elif any(w in text_lower for w in ['save', 'savings', 'emergency fund']):
        category = 'savings'
    elif any(w in text_lower for w in ['budget', 'expense', 'spend', 'bills']):
        category = 'budget'
    else:
        category = 'general'

    advice = FINANCE_ADVICE[category]
    # Personalize based on profile history
    personalized = []
    if profile.get('dominant_mood') == 'Negative':
        personalized.append("Based on your recent patterns, financial stress seems recurring — small consistent wins matter more than big leaps.")
    if profile.get('frequent_emotions') and 'anxious' in profile.get('frequent_emotions', []):
        personalized.append("Your anxiety signals suggest decision fatigue — automate financial decisions where possible.")

    return {
        'domain': 'Finance',
        'icon': '💰',
        'stress_level': stress_level,
        'category': category.title(),
        'keywords_detected': list(hits)[:6],
        'advice': advice[:2],
        'personalized_insight': personalized[:1],
        'action_items': [
            f"Review your {category} situation this week",
            "Set a 15-minute weekly money check-in",
            "Write down your top 3 financial goals"
        ],
        'explainability': f"Detected {len(hits)} finance-related signals ({', '.join(list(hits)[:3])}). Category: {category}."
    }


# ── Health Advisor Agent ──────────────────────────────────────────────────────
HEALTH_KEYWORDS = {
    'mental': ['stress', 'anxious', 'anxiety', 'depressed', 'depression', 'overwhelmed',
               'burnout', 'exhausted', 'tired', 'sleep', 'insomnia', 'panic', 'worry',
               'mental health', 'therapy', 'counseling', 'mood', 'emotional'],
    'physical': ['pain', 'sick', 'ill', 'disease', 'doctor', 'hospital', 'medicine',
                 'exercise', 'workout', 'diet', 'weight', 'fitness', 'health', 'body',
                 'headache', 'fatigue', 'energy', 'nutrition', 'calories'],
    'lifestyle': ['sleep', 'diet', 'exercise', 'meditation', 'yoga', 'walk', 'run',
                  'water', 'hydration', 'screen time', 'social media', 'alcohol', 'smoking']
}

HEALTH_ADVICE = {
    'mental': [
        "The 4-7-8 breathing technique (inhale 4s, hold 7s, exhale 8s) activates the parasympathetic nervous system within 60 seconds.",
        "Journaling for 10 minutes daily reduces cortisol levels — write 3 things you're grateful for.",
        "Social connection is the #1 predictor of mental wellbeing — reach out to one person today.",
        "Cognitive reframing: when a negative thought appears, ask 'Is this fact or interpretation?'"
    ],
    'physical': [
        "Even 20 minutes of brisk walking daily reduces all-cause mortality by 30%.",
        "The 80/20 nutrition rule: eat whole foods 80% of the time, allow flexibility 20%.",
        "Strength training 2x/week preserves muscle mass and boosts metabolism significantly.",
        "Hydration check: your urine should be pale yellow — most people are chronically dehydrated."
    ],
    'sleep': [
        "Sleep consistency matters more than duration — same bedtime/wake time trains your circadian rhythm.",
        "Blue light from screens suppresses melatonin for 2-3 hours — use night mode after 8 PM.",
        "The bedroom should be cool (18-20°C), dark, and quiet — temperature is the most underrated sleep factor.",
        "Avoid caffeine after 2 PM — its half-life is 5-6 hours, meaning half is still in your system at 8 PM."
    ],
    'stress': [
        "Identify your top 3 stressors and categorize them: controllable vs. uncontrollable. Focus only on the former.",
        "The Pomodoro technique (25 min work, 5 min break) prevents cognitive overload.",
        "Progressive muscle relaxation: tense and release each muscle group from feet to head.",
        "Nature exposure for 20 minutes reduces cortisol by 21% — even a park walk counts."
    ]
}


def health_advisor(text: str, sentiment: dict, psych: dict, profile: dict) -> dict:
    text_lower = text.lower()
    all_health_kw = set()
    for kws in HEALTH_KEYWORDS.values():
        all_health_kw.update(kws)
    hits = {kw for kw in all_health_kw if kw in text_lower}
    stress_score = psych.get('stress_score', 0) if psych else 0

    if not hits and stress_score < 5:
        return None

    mental_hits = {kw for kw in HEALTH_KEYWORDS['mental'] if kw in text_lower}
    physical_hits = {kw for kw in HEALTH_KEYWORDS['physical'] if kw in text_lower}
    sleep_hits = {kw for kw in ['sleep', 'insomnia', 'tired', 'fatigue'] if kw in text_lower}

    if sleep_hits:
        category = 'sleep'
    elif mental_hits or stress_score >= 10:
        category = 'mental'
    elif physical_hits:
        category = 'physical'
    else:
        category = 'stress'

    urgency = 'High' if stress_score >= 15 or sentiment.get('overall') == 'Negative' else 'Moderate'

    personalized = []
    if profile.get('frequent_emotions') and any(e in ['anxious', 'fearful', 'sad'] for e in profile.get('frequent_emotions', [])):
        personalized.append("Your emotional patterns suggest chronic stress — consider a structured mindfulness program (8-week MBSR is evidence-based).")

    return {
        'domain': 'Health & Wellbeing',
        'icon': '🏥',
        'urgency': urgency,
        'category': category.title(),
        'keywords_detected': list(hits)[:6],
        'stress_score': stress_score,
        'advice': HEALTH_ADVICE[category][:2],
        'personalized_insight': personalized[:1],
        'action_items': [
            "Schedule a 10-minute mindfulness session today",
            "Drink 2 glasses of water right now",
            "Take a 5-minute walk break"
        ],
        'explainability': f"Detected {len(hits)} health signals. Stress score: {stress_score}%. Category: {category}."
    }


# ── Learning Advisor Agent ────────────────────────────────────────────────────
LEARNING_KEYWORDS = {
    'struggle': ['confused', 'difficult', 'hard', 'understand', 'learn', 'study',
                 'exam', 'test', 'fail', 'grade', 'course', 'skill', 'knowledge',
                 'practice', 'improve', 'better', 'master', 'expert'],
    'growth': ['curious', 'explore', 'discover', 'research', 'read', 'book',
               'podcast', 'course', 'certificate', 'degree', 'training', 'workshop']
}

LEARNING_STYLES = {
    'visual': ['diagram', 'chart', 'video', 'visual', 'picture', 'image', 'see', 'watch'],
    'auditory': ['listen', 'podcast', 'audio', 'hear', 'talk', 'discuss', 'explain'],
    'kinesthetic': ['practice', 'do', 'hands-on', 'build', 'create', 'experiment', 'try']
}

LEARNING_ADVICE = {
    'retention': [
        "Spaced repetition (Anki, Notion) is 2-3x more effective than re-reading for long-term retention.",
        "The Feynman Technique: explain the concept in simple terms as if teaching a 10-year-old.",
        "Interleaving — mixing different topics in one session — improves transfer and problem-solving.",
        "Active recall beats passive review: close the book and write everything you remember."
    ],
    'focus': [
        "Deep work sessions of 90 minutes align with your ultradian rhythm — the brain's natural focus cycle.",
        "Remove all notifications during study — each interruption costs 23 minutes of refocus time.",
        "The 2-minute rule: if a distraction thought appears, write it down and return to it later.",
        "Study in the same place consistently — your brain associates the environment with focus."
    ],
    'motivation': [
        "Connect learning to a specific outcome: 'I'm learning Python to automate my job tasks' beats 'I should learn Python'.",
        "Celebrate micro-wins — completing a chapter, solving a problem — dopamine reinforces the habit.",
        "Find a learning partner or community — accountability doubles completion rates.",
        "Progress tracking (even a simple checklist) makes invisible progress visible."
    ]
}


def learning_advisor(text: str, sentiment: dict, ocean: dict, profile: dict) -> dict:
    text_lower = text.lower()
    all_kw = set(LEARNING_KEYWORDS['struggle'] + LEARNING_KEYWORDS['growth'])
    hits = {kw for kw in all_kw if kw in text_lower}
    if not hits:
        return None

    # Detect learning style preference
    detected_style = 'mixed'
    for style, kws in LEARNING_STYLES.items():
        if any(kw in text_lower for kw in kws):
            detected_style = style
            break

    # Pick advice based on context
    if sentiment.get('overall') == 'Negative' or any(w in text_lower for w in ['fail', 'confused', 'hard', 'difficult']):
        category = 'motivation'
    elif any(w in text_lower for w in ['focus', 'distract', 'concentrate', 'attention']):
        category = 'focus'
    else:
        category = 'retention'

    # OCEAN-based personalization
    personalized = []
    if ocean and ocean.get('traits'):
        openness = ocean['traits'].get('openness', {}).get('score', 50)
        conscientiousness = ocean['traits'].get('conscientiousness', {}).get('score', 50)
        if openness >= 65:
            personalized.append("Your high openness suggests you thrive with exploratory, project-based learning over rote memorization.")
        if conscientiousness <= 35:
            personalized.append("Low conscientiousness signals suggest building external accountability structures (study groups, deadlines) will help.")

    return {
        'domain': 'Learning & Growth',
        'icon': '📚',
        'category': category.title(),
        'learning_style': detected_style.title(),
        'keywords_detected': list(hits)[:6],
        'advice': LEARNING_ADVICE[category][:2],
        'personalized_insight': personalized[:1],
        'action_items': [
            "Identify one skill to focus on this week",
            "Schedule 25-minute deep learning blocks",
            "Teach what you learned to someone else today"
        ],
        'explainability': f"Detected {len(hits)} learning signals. Preferred style: {detected_style}. Category: {category}."
    }


# ── Productivity Advisor Agent ────────────────────────────────────────────────
PRODUCTIVITY_KEYWORDS = {
    'overload': ['overwhelmed', 'too much', 'busy', 'deadline', 'procrastinate', 'procrastination',
                 'distracted', 'unfocused', 'behind', 'late', 'rush', 'urgent', 'priority',
                 'task', 'todo', 'work', 'project', 'meeting', 'email'],
    'flow': ['productive', 'focused', 'efficient', 'organized', 'plan', 'goal', 'achieve',
             'complete', 'done', 'finish', 'progress', 'momentum']
}

PRODUCTIVITY_ADVICE = {
    'prioritization': [
        "The Eisenhower Matrix: sort tasks into Urgent/Important quadrants. Only Q2 (Important, Not Urgent) builds long-term success.",
        "MIT (Most Important Task): identify your single most impactful task each morning and do it first.",
        "Say no to 80% of requests — most tasks are other people's priorities disguised as yours.",
        "Time-block your calendar: treat deep work like a meeting you can't cancel."
    ],
    'procrastination': [
        "The 2-minute rule: if it takes less than 2 minutes, do it now. Otherwise, schedule it.",
        "Implementation intentions: 'I will [action] at [time] in [place]' triples follow-through rates.",
        "Reduce activation energy: lay out your workout clothes the night before, open the document before closing your laptop.",
        "Procrastination is often fear of imperfection — 'done' beats 'perfect' every time."
    ],
    'energy': [
        "Match task type to energy level: creative work in peak hours (usually morning), admin in low-energy slots.",
        "The 90-minute work cycle mirrors your ultradian rhythm — take a real break after each cycle.",
        "Single-tasking is 40% more efficient than multitasking — close all unrelated tabs.",
        "End each day by writing tomorrow's top 3 tasks — reduces decision fatigue and morning friction."
    ]
}


def productivity_advisor(text: str, sentiment: dict, behaviour: dict, style: dict, profile: dict) -> dict:
    text_lower = text.lower()
    all_kw = set(PRODUCTIVITY_KEYWORDS['overload'] + PRODUCTIVITY_KEYWORDS['flow'])
    hits = {kw for kw in all_kw if kw in text_lower}
    if not hits:
        return None

    overload_hits = {kw for kw in PRODUCTIVITY_KEYWORDS['overload'] if kw in text_lower}
    urgency_level = 'High' if len(overload_hits) >= 3 else ('Moderate' if overload_hits else 'Low')

    if any(w in text_lower for w in ['procrastinat', 'delay', 'avoid', 'putting off']):
        category = 'procrastination'
    elif any(w in text_lower for w in ['tired', 'energy', 'exhausted', 'burnout', 'drain']):
        category = 'energy'
    else:
        category = 'prioritization'

    # Behaviour-based personalization
    personalized = []
    if behaviour:
        wpm = behaviour.get('typing_speed_wpm')
        hesitation = behaviour.get('hesitation_index', 0)
        if hesitation > 0.3:
            personalized.append("Your high hesitation index (frequent backspacing) suggests decision uncertainty — try brain-dumping first, editing second.")
        if wpm and wpm < 20:
            personalized.append("Slow typing pace detected — you may be overthinking. Use voice-to-text for first drafts.")

    # Style-based personalization
    if style and style.get('urgency', 0) > 2:
        personalized.append("High urgency language detected — you may be in reactive mode. Block 30 minutes for proactive planning.")

    return {
        'domain': 'Productivity',
        'icon': '⚡',
        'urgency_level': urgency_level,
        'category': category.title(),
        'keywords_detected': list(hits)[:6],
        'advice': PRODUCTIVITY_ADVICE[category][:2],
        'personalized_insight': personalized[:1],
        'action_items': [
            "Write your top 3 tasks for tomorrow right now",
            "Block 90 minutes of uninterrupted deep work",
            "Identify one task to delegate or delete"
        ],
        'explainability': f"Detected {len(hits)} productivity signals. Overload indicators: {len(overload_hits)}. Category: {category}."
    }


# ── Predictive Needs Engine ───────────────────────────────────────────────────
def predict_needs(analysis: dict, domain_advice: dict, profile: dict, history: list) -> dict:
    predictions = []
    confidence_scores = {}

    sentiment = analysis.get('overall', 'Neutral')
    risk_level = analysis.get('risk', {}).get('level', 'Low')
    stress = analysis.get('psych', {}).get('stress_score', 0)
    top_emotion = analysis.get('top_emotion', '')
    intent = analysis.get('intent', {}).get('primary', 'General')
    volatility = analysis.get('volatility', {}).get('level', 'Stable')

    # Pattern-based predictions from history
    if len(history) >= 3:
        recent_sentiments = [h.get('sentiment') for h in list(history)[-5:]]
        neg_streak = sum(1 for s in recent_sentiments if s == 'Negative')
        if neg_streak >= 3:
            predictions.append({
                'prediction': 'Persistent negative sentiment pattern detected',
                'recommendation': 'Consider a structured journaling or therapy session to process recurring negative emotions.',
                'confidence': 85,
                'domain': 'Health'
            })

    # Real-time predictions
    if stress >= 15:
        predictions.append({
            'prediction': 'High stress state likely to impact decision quality',
            'recommendation': 'Delay major decisions by 24 hours. Use the HALT check: Hungry, Angry, Lonely, Tired?',
            'confidence': 78,
            'domain': 'Health'
        })

    if risk_level in ['High', 'Critical']:
        predictions.append({
            'prediction': 'Communication risk may damage relationships or reputation',
            'recommendation': 'Review your message before sending. Apply the THINK filter: True, Helpful, Inspiring, Necessary, Kind.',
            'confidence': 82,
            'domain': 'Communication'
        })

    if volatility == 'High':
        predictions.append({
            'prediction': 'Emotional volatility suggests unstable decision-making state',
            'recommendation': 'Ground yourself with 5-4-3-2-1 sensory technique before making important choices.',
            'confidence': 71,
            'domain': 'Wellbeing'
        })

    if intent == 'Complaint' and sentiment == 'Negative':
        predictions.append({
            'prediction': 'Likely to escalate communication if unresolved',
            'recommendation': 'Address the core need, not the surface complaint. Ask: what outcome would make this right?',
            'confidence': 74,
            'domain': 'Communication'
        })

    if top_emotion in ['anxious', 'fearful'] and 'Finance' in domain_advice:
        predictions.append({
            'prediction': 'Financial anxiety may lead to avoidance behavior',
            'recommendation': 'Set a 10-minute "money date" this week — avoidance amplifies financial anxiety.',
            'confidence': 68,
            'domain': 'Finance'
        })

    # Profile-based long-term predictions
    if profile.get('negativity_ratio', 0) > 0.6:
        predictions.append({
            'prediction': 'Chronic negative framing pattern across sessions',
            'recommendation': 'Cognitive reframing practice: for each negative statement, find one neutral reframe.',
            'confidence': 80,
            'domain': 'Mental Health'
        })

    return {
        'predictions': predictions[:4],
        'total_signals': len(predictions),
        'overall_state': 'Needs Attention' if len(predictions) >= 3 else ('Monitor' if predictions else 'Stable')
    }


# ── Bias Control & Explainability ─────────────────────────────────────────────
def bias_audit(analysis: dict, domain_advice: dict) -> dict:
    flags = []
    mitigations = []

    # Check for over-reliance on single signal
    if analysis.get('confidence', {}).get('level') == 'Low':
        flags.append("Low confidence score — advice based on limited text signals")
        mitigations.append("Provide more context for higher-confidence recommendations")

    # Check for cultural/linguistic bias in toxicity
    tox = analysis.get('toxicity', {})
    if tox.get('level') in ['High', 'Moderate'] and analysis.get('stats', {}).get('word_count', 0) < 10:
        flags.append("Short text may trigger false-positive toxicity detection")
        mitigations.append("Toxicity scores on very short texts have higher error margins")

    # Check for sentiment-advice alignment
    if analysis.get('overall') == 'Positive' and len(domain_advice) > 2:
        flags.append("Multiple concern domains flagged despite positive sentiment — verify signal relevance")

    return {
        'bias_flags': flags,
        'mitigations': mitigations,
        'transparency_note': "All advice is generated from rule-based NLP patterns, not personal data storage. No PII is retained.",
        'confidence_note': f"Analysis confidence: {analysis.get('confidence', {}).get('level', 'Unknown')}",
        'data_sources': ['VADER sentiment', 'NLTK emotion lexicon', 'Rule-based pattern matching', 'Session memory (current session only)']
    }


# ── Master Advisor Function ───────────────────────────────────────────────────
def full_advisor_analysis(analysis: dict, session_id: str = 'default') -> dict:
    """Run all domain advisors and return combined decision-support output."""
    mem = get_memory(session_id)
    profile = mem['profile']
    history = mem['history']

    sentiment = {'overall': analysis.get('overall'), 'compound': analysis.get('compound', 0)}
    psych = analysis.get('psych', {})
    ocean = analysis.get('ocean', {})
    behaviour = analysis.get('behaviour', {})
    style = analysis.get('style', {})
    text = analysis.get('_raw_text', '')

    domain_advice = {}

    fin = finance_advisor(text, sentiment, profile)
    if fin:
        domain_advice['Finance'] = fin

    health = health_advisor(text, sentiment, psych, profile)
    if health:
        domain_advice['Health'] = health

    learn = learning_advisor(text, sentiment, ocean, profile)
    if learn:
        domain_advice['Learning'] = learn

    prod = productivity_advisor(text, sentiment, behaviour, style, profile)
    if prod:
        domain_advice['Productivity'] = prod

    predictions = predict_needs(analysis, domain_advice, profile, history)
    bias = bias_audit(analysis, domain_advice)

    # Update memory
    update_memory(session_id, analysis, domain_advice)

    return {
        'domains': domain_advice,
        'predictions': predictions,
        'bias_audit': bias,
        'user_profile': get_user_profile_summary(session_id),
        'session_id': session_id,
        'timestamp': datetime.now().isoformat()
    }
