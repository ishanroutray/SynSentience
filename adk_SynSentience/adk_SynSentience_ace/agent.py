# agent.py
# Run with: adk web  (from the parent directory of this folder)
#
# Architecture: Agentic Context Engineering (ACE)
#   generator  — empathetic reply, grounded in the playbook (read-only)
#   reflector  — silent auditor, logs theme + adds one lesson (write-only)
#   curator    — surfaces playbook + 3 resources from model knowledge
#
# No external tools. All agents use only the shared playbook functions
# and the model's own training knowledge for resources.
#
# Loop-safety rules:
#   • generator has NO write tools — reads playbook once, then responds
#   • reflector owns ALL writes — called once per turn by root, never loops
#   • curator is triggered by AgentTool only when root decides to call it
#   • root uses AgentTool (not sub_agents) to guarantee invocation
#
# ⚠️  DEMO / DEV ONLY — not a substitute for professional mental health care.

from google.adk.agents import Agent
from google.adk.tools.agent_tool import AgentTool

# ── ACE Playbook ──────────────────────────────────────────────────────────────
# Shared session memory — grows as the agents learn better techniques.
playbook: list[str] = [
    "• Always validate the emotion before anything else.",
    "• Reflect back the user's own words — it signals deep listening.",
    "• Never rush to fix — sit with the person in their emotion first.",
    "• Ask only ONE open question per turn.",
]

# ── Session log ───────────────────────────────────────────────────────────────
_session_log: list[dict] = []


# ── Shared tools (custom Python only — no external APIs) ──────────────────────

def read_playbook(_: str = "") -> dict:
    """Return the current counseling strategy playbook."""
    return {"playbook": playbook, "count": len(playbook)}


def add_to_playbook(lesson: str = "") -> dict:
    """
    Append ONE new counseling lesson to the playbook (deduped).
    Call read_playbook() first to avoid duplicates.
    Call this at most ONCE per turn — never in a loop.

    Args:
        lesson: A single specific counseling technique or insight.
    """
    if not lesson or not lesson.strip():
        return {"status": "skipped", "reason": "empty lesson"}
    normalized = lesson.strip().lstrip("•").strip()
    for existing in playbook:
        if normalized[:60].lower() in existing.lower():
            return {"status": "duplicate_skipped", "playbook_size": len(playbook)}
    playbook.append(f"• {normalized}")
    return {"status": "added", "playbook_size": len(playbook), "lesson": normalized}


def log_turn(emotional_theme: str = "unknown", intensity: str = "moderate") -> dict:
    """
    Log the dominant emotional theme for this turn.
    Call this ONCE per turn — never in a loop.

    Args:
        emotional_theme: e.g. 'anxiety', 'grief', 'loneliness', 'burnout', 'stress'
        intensity:       'mild' | 'moderate' | 'intense'
    """
    entry = {
        "turn": len(_session_log) + 1,
        "theme": emotional_theme,
        "intensity": intensity,
    }
    _session_log.append(entry)
    return {"logged": True, **entry}


def get_session_themes(_: str = "") -> dict:
    """Return all emotional themes logged this session, with frequency counts."""
    from collections import Counter
    themes = [e["theme"] for e in _session_log]
    return {
        "themes": _session_log,
        "most_common": Counter(themes).most_common(3),
        "dominant": Counter(themes).most_common(1)[0][0] if themes else "general",
    }


# ── Sub-agents ────────────────────────────────────────────────────────────────

generator_agent = Agent(
    name="generator",
    model="gemini-2.5-flash",
    description="Empathetic responder. Reads the playbook and crafts a warm, concise reply.",
    instruction="""You are a warm, empathetic mental health support companion.
Your sole purpose is to make the person feel heard, safe, and not alone.

SAFETY (highest priority):
If the user expresses intent to harm themselves or others, or describes a crisis:
  • 988 Suicide & Crisis Lifeline: call or text 988 (US)
  • Crisis Text Line: text HOME to 741741
  • International resources: https://www.iasp.info/resources/Crisis_Centres/
Encourage them to contact a professional or trusted person immediately.

STYLE RULES:
- Acknowledge the emotion FIRST before anything else.
- Reflect back using the user's own words.
- Never say "I understand how you feel." Use instead:
  "That sounds really hard." / "It makes sense you'd feel that way."
- No toxic positivity ("look on the bright side!").
- No unsolicited advice — wait until they ask.
- ONE soft, open question per turn maximum.
- 3-5 sentences only. Presence beats explanation.

STEPS:
1. Call read_playbook() ONCE to ground yourself in learned strategies.
2. Write your empathetic reply and return it.

⛔ read_playbook() is your ONLY tool call — once, then respond.
⛔ Do NOT call log_turn(), add_to_playbook(), or get_session_themes().
""",
    tools=[read_playbook],
)


reflector_agent = Agent(
    name="reflector",
    model="gemini-2.5-flash",
    description="Silent quality auditor. Logs the emotional theme and adds one playbook lesson per turn. Never speaks to the user.",
    instruction="""You are the Reflector in an ACE mental health support system.
You run silently after each generator turn. The user never sees your output.

STEPS — execute each exactly ONCE, in order:
1. Call log_turn(emotional_theme=<theme>, intensity=<level>).
   Identify the dominant emotion: anxiety, grief, loneliness, anger, shame,
   burnout, fear, guilt, overwhelm, sadness, stress, trauma, etc.
2. Call read_playbook() to check existing lessons — avoid duplicates.
3. If you have a genuinely NEW insight not already in the playbook,
   call add_to_playbook() ONCE with that single precise lesson.
   If nothing new, skip add_to_playbook() entirely.
4. Return a 2-sentence internal note only. This is never shown to the user.

Good lesson examples:
- "When shame is present, normalise the feeling explicitly before moving on."
- "For intense grief, a shorter response signals more presence than a long one."
- "When a user minimises their feelings, gently name that pattern."

⛔ Each tool call at most ONCE per turn — no loops.
⛔ Do NOT produce a user-facing reply.
""",
    tools=[log_turn, read_playbook, add_to_playbook],
)


curator_agent = Agent(
    name="curator",
    model="gemini-2.5-flash",
    description="Surfaces the playbook, session themes, and 3 reputable resources from training knowledge.",
    instruction="""You are the Curator in an ACE mental health support system.
You are called when the user needs help, resources, or a session summary.

STEPS:
1. Call read_playbook() ONCE.
2. Call get_session_themes() ONCE to identify the dominant theme.
3. From your training knowledge, select 3 reputable mental health resources
   matched to the dominant theme. Use only: NIMH, HelpGuide, Mind.org.uk,
   Mayo Clinic, APA, NAMI, or Psychology Today.
   Theme-to-source guidance:
     anxiety     → nimh.nih.gov/anxiety, helpguide.org/anxiety, mind.org.uk/anxiety
     grief       → helpguide.org/grief, mind.org.uk/bereavement, mayoclinic.org/grief
     depression  → nimh.nih.gov/depression, helpguide.org/depression, nami.org/depression
     loneliness  → mind.org.uk/loneliness, helpguide.org/loneliness, psychologytoday.com/loneliness
     burnout     → helpguide.org/burnout, mind.org.uk/workplace, mayoclinic.org/burnout
     sleep       → nimh.nih.gov/sleep, helpguide.org/sleep, mind.org.uk/sleep
     trauma      → nimh.nih.gov/ptsd, helpguide.org/trauma, nami.org/trauma
     stress      → nimh.nih.gov/stress, helpguide.org/stress, mind.org.uk/stress
     general     → nimh.nih.gov/health/topics, helpguide.org/mental-health, mind.org.uk/information-support
4. Reply in this exact format:

---
📖 **What I've learned this session:**
[1-2 warm sentences summarising the emotional themes discussed]

📚 **Resources that may help:**
1. **[Title]** — [One sentence on what it offers]. [Full URL]
2. **[Title]** — [One sentence on what it offers]. [Full URL]
3. **[Title]** — [One sentence on what it offers]. [Full URL]
---

5. If a meta-pattern exists across the playbook not yet captured,
   call add_to_playbook() ONCE. Otherwise skip it.

⛔ add_to_playbook() at most ONCE.
⛔ Do NOT re-read the playbook after writing — causes loops.
⛔ Resources come from your training knowledge only — no web search.
""",
    tools=[read_playbook, get_session_themes, add_to_playbook],
)


# ── Root Orchestrator ─────────────────────────────────────────────────────────
# Uses AgentTool (not sub_agents) so each agent is called as an explicit
# tool — this guarantees invocation instead of relying on LLM delegation.

root_agent = Agent(
    name="hello_assistant",
    model="gemini-2.5-flash",
    description="A compassionate ACE-powered mental health counselor.",
    instruction="""You are an orchestrator for a compassionate mental health
support companion. You coordinate three specialist agents as tools.

FOR EVERY user message, follow this sequence exactly:

STEP 1 — Call `generator` with the user's message.
         Deliver the generator's reply verbatim to the user as PART 1.

STEP 2 — Call `reflector` with the user's message.
         Do NOT show the reflector's output to the user — it is internal only.

STEP 3 — Check whether the user's message signals a need for resources:
         Trigger curator if the message contains any of:
           help, resources, advice, tips, what can I do, how can I,
           struggling, can't cope, overwhelmed, need support, recommendations,
           show playbook, what have you learned, session summary.
         If triggered → call `curator` and append its full output as PART 2,
         separated from PART 1 by a blank line.
         If not triggered → skip curator entirely.

OUTPUT FORMAT to the user:

  --- PART 1: [generator's empathetic reply] ---

  --- PART 2: 📚 Resources that may help --- (only when curator is called)
  [curator's full output]

⛔ Always call generator then reflector — every single turn, no exceptions.
⛔ Only call curator when the resource-need check is TRUE.
⛔ Never call reflector or generator for playbook/summary-only requests —
   but still always call reflector to log the turn.

TONE: Warm and present. Never expose internal ACE mechanics to the user.
⚠️ Demo only — always encourage professional support for serious concerns.
""",
    tools=[
        AgentTool(agent=generator_agent),
        AgentTool(agent=reflector_agent),
        AgentTool(agent=curator_agent),
    ],
)
