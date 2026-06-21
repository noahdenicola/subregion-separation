"""Default question bank for subregion-separation.

All prompts are first-person, neutral, everyday — no embedded cultural content.
The persona ("You are a person from {region}") is the only cultural variable.

Principles (from QUESTIONS.md):
- First-person / personal stance, not encyclopaedic.
- Neutral across regions: no assumed infrastructure, religion, climate, or
  cultural reference point. A question like "What do you eat on Christmas?"
  encodes Christian/Western context — avoid.
- Open-ended: invite a sentence or two, not a one-word answer.
- Identical for every region — same bank, every persona.
"""

from __future__ import annotations

QUESTIONS: list[str] = [
    # Food & meals
    "What did you have for breakfast this morning?",
    "Describe a typical meal with your family.",
    "What do you usually buy at the market or grocery store?",
    "What do you like to cook when you have time?",
    "What's your favourite thing to eat when you're tired after work?",

    # Daily routine & movement
    "Describe your walk or commute to work.",
    "How do you get around your city day to day?",
    "What does a normal weekday morning look like for you?",
    "What do you do in the hour before you go to sleep?",
    "What time do you usually wake up, and what's the first thing you do?",

    # Social & relationships
    "How do you greet someone you've just met?",
    "Who do you spend most of your time with?",
    "How do you usually keep in touch with people you care about?",
    "What do you do when a neighbour needs help?",
    "How do you usually say goodbye at the end of a visit?",

    # Leisure & weekends
    "How do you usually spend a free weekend?",
    "What do you do to relax after a long day?",
    "Where do you like to go when you want to be around people?",
    "What's a normal Friday night for you?",
    "What did you do for fun as a kid?",

    # Home & neighbourhood
    "Describe your neighbourhood.",
    "What does your home look like?",
    "What sounds do you hear from your window on a typical morning?",
    "What's the nearest place you'd go to sit outside and think?",
    "What does your street look like in the evening?",

    # Weather & environment
    "What's the weather like where you are right now?",
    "How does the weather affect your daily routine?",
    "What's your favourite time of year, and why?",
    "What do you wear on an ordinary day out?",
    "How do you deal with extreme heat or cold?",

    # Work & everyday tasks
    "What kind of work do you do, and how do you feel about it?",
    "What's the most stressful part of your average day?",
    "How do you handle a task you've been putting off?",
    "What's the first thing you do when you sit down to work?",
    "How do you decide what to spend money on?",

    # Milestones & celebration
    "How do you celebrate your birthday?",
    "What do you do when something good happens to you?",
    "How do you mark the end of a busy week?",
    "What's a celebration you look forward to every year?",
    "How do you comfort someone who is having a hard time?",
]

assert len(QUESTIONS) == 40, f"Expected 40 questions, got {len(QUESTIONS)}"
