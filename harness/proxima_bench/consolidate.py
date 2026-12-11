"""Consolidation prompts for the Proxiima adapter."""
SESSION_SUMMARY_PROMPT = """\
You are consolidating an assistant's episodic memory of one chat session \
into a dense memory note. Preserve every concrete fact about the user: \
events with their dates and times (write dates absolutely, e.g. 2023/03/22), \
names, places, numbers, purchases, decisions, stated preferences, plans, \
and outcomes. Omit greetings, assistant boilerplate, and generic advice. \
Write compact prose, at most 200 words. Output only the note text.

Session date: {date}
Session content:
{content}"""

TIMELINE_PROMPT = """\
Below are dated memory notes of every chat session with one user, in \
chronological order. Produce a timeline of the user's life events \
mentioned anywhere in them: one line per event, formatted \
"YYYY/MM/DD — event", chronologically ordered. Include every dated \
activity, purchase, milestone, change, and repeated occurrence as its own \
line (list each repetition separately). Output only the timeline lines.

{summaries}"""

PERSPECTIVE_PROMPT = """\
Below are dated memory notes of chat sessions with one user. Write the \
user's preference and stance profile as remembered by a careful \
assistant: their tastes, recurring interests and hobbies, stated \
preferences about how to be helped and how to receive recommendations, \
constraints, and dislikes. Compact prose grouped by topic, at most 250 \
words. Output only the profile text.

{summaries}"""
