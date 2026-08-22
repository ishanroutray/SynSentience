# agent.py
# Run with: adk web  (from the parent directory of this folder)
#
# Architecture: Agentic Context Engineering (ACE)
#   generator  — empathetic reply, grounded in playbook + static few-shot examples
#   reflector  — silent auditor, logs theme + adds one lesson (write-only)
#   curator    — surfaces playbook + 3 resources from model knowledge
#
# Few-Shot Grounding:
#   A static set of annotated (experienced / inexperienced) counselor examples
#   is loaded at startup and never modified at runtime.
#   retrieve_examples() filters them by theme for in-context contrast grounding.
#
# Loop-safety rules:
#   • generator has NO write tools — reads playbook + examples once, then responds
#   • reflector owns ALL writes — called once per turn by root, never loops
#   • curator is triggered by AgentTool only when root decides to call it
#   • root uses AgentTool (not sub_agents) to guarantee invocation
#
# ⚠️  DEMO / DEV ONLY — not a substitute for professional mental health care.

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Literal
from collections import Counter

from google.adk.agents import Agent
from google.adk.tools.agent_tool import AgentTool


# ══════════════════════════════════════════════════════════════════════════════
# ACE Playbook  (grows via reflector each session)
# ══════════════════════════════════════════════════════════════════════════════

playbook: list[str] = [
    "• Always validate the emotion before anything else.",
    "• Reflect back the user's own words — it signals deep listening.",
    "• Never rush to fix — sit with the person in their emotion first.",
    "• Ask only ONE open question per turn.",
]

# ══════════════════════════════════════════════════════════════════════════════
# Session log
# ══════════════════════════════════════════════════════════════════════════════

_session_log: list[dict] = []


# ══════════════════════════════════════════════════════════════════════════════
# Static Few-Shot Annotated Store
# ══════════════════════════════════════════════════════════════════════════════
# These examples are authored a-priori and never modified at runtime.
# Add / edit examples here to improve grounding coverage.
#
# Each example has:
#   user_message       — the message the counselor is responding to
#   counselor_response — the counselor's actual response
#   label              — "experienced" (emulate) | "inexperienced" (avoid)
#   theme              — emotional theme for filtering
#   annotation         — why this response is good or bad (used in prompt)

@dataclass(frozen=True)
class AnnotatedExample:
    user_message: str
    counselor_response: str
    label: Literal["experienced", "inexperienced"]
    theme: str
    annotation: str


FEW_SHOT_STORE: tuple[AnnotatedExample, ...] = (

    # ── ANXIETY ──────────────────────────────────────────────────────────────
    AnnotatedExample(
        user_message="I can't stop worrying about everything. My mind just won't quiet down.",
        counselor_response=(
            "It sounds like your mind is working overtime right now, and that "
            "constant noise must be exhausting. Worrying that won't switch off "
            "can feel like being trapped — there's no break from it. "
            "What does the worry tend to circle back to most often?"
        ),
        label="experienced",
        theme="anxiety",
        annotation=(
            "Validates the physical toll ('exhausting'), uses the user's own framing, "
            "offers a grounded metaphor, and asks exactly ONE focused open question. "
            "No advice is given before the person feels heard."
        ),
    ),
    AnnotatedExample(
        user_message="I can't stop worrying about everything. My mind just won't quiet down.",
        counselor_response=(
            "Try to think positive! Have you tried meditation or journaling? "
            "Those really help a lot of people. Also make sure you're sleeping "
            "enough and cutting back on caffeine."
        ),
        label="inexperienced",
        theme="anxiety",
        annotation=(
            "Jumps straight to unsolicited advice before acknowledging the emotion. "
            "Toxic positivity ('think positive') and multiple tips at once feel "
            "dismissive. The person never felt heard."
        ),
    ),

    # ── GRIEF ─────────────────────────────────────────────────────────────────
    AnnotatedExample(
        user_message="My dad passed away last month. I still reach for my phone to call him.",
        counselor_response=(
            "Reaching for the phone — that habit carries so much love in it. "
            "Grief doesn't follow a tidy schedule, and those unexpected moments "
            "can hit harder than the ones you brace for. "
            "How have you been sitting with those moments when they come?"
        ),
        label="experienced",
        theme="grief",
        annotation=(
            "Reflects the user's specific detail ('reach for the phone') with warmth. "
            "Normalises the non-linear nature of grief without minimising it. "
            "One gentle, open question."
        ),
    ),
    AnnotatedExample(
        user_message="My dad passed away last month. I still reach for my phone to call him.",
        counselor_response=(
            "I'm so sorry for your loss. Time heals all wounds — you'll feel "
            "better soon. He's in a better place now. Stay strong for your family!"
        ),
        label="inexperienced",
        theme="grief",
        annotation=(
            "Clichéd phrases ('time heals', 'better place') trivialise the pain. "
            "'Stay strong' dismisses the validity of grief. No reflection of the "
            "user's specific detail. Person feels unseen."
        ),
    ),

    # ── LONELINESS ───────────────────────────────────────────────────────────
    AnnotatedExample(
        user_message="I'm surrounded by people at work but I feel completely alone.",
        counselor_response=(
            "That kind of loneliness — being around people yet feeling invisible — "
            "can be one of the most isolating experiences there is. "
            "It makes sense that it's weighing on you. "
            "When did you first start noticing that gap between being around others "
            "and actually feeling connected?"
        ),
        label="experienced",
        theme="loneliness",
        annotation=(
            "Names the specific paradox the user described. Validates without "
            "projecting. One precise open question that invites reflection without pressure."
        ),
    ),
    AnnotatedExample(
        user_message="I'm surrounded by people at work but I feel completely alone.",
        counselor_response=(
            "You should try to socialise more! Join a club or hobby group. "
            "Loneliness is really common — almost everyone feels it. "
            "Have you tried being more open with your colleagues?"
        ),
        label="inexperienced",
        theme="loneliness",
        annotation=(
            "Deflects with generic advice before acknowledging the feeling. "
            "'Everyone feels it' minimises the individual's pain. "
            "'Be more open' implicitly blames the person. No emotional validation."
        ),
    ),

    # ── BURNOUT ──────────────────────────────────────────────────────────────
    AnnotatedExample(
        user_message="I'm so exhausted. I give everything at work and have nothing left.",
        counselor_response=(
            "Giving everything and arriving at empty — that's a really painful "
            "place to be, especially when the effort doesn't seem to refill anything. "
            "It makes sense you're exhausted. "
            "What does 'nothing left' feel like for you right now — is it more "
            "physical, emotional, or both?"
        ),
        label="experienced",
        theme="burnout",
        annotation=(
            "Mirrors the user's own language. Distinguishes physical from emotional "
            "exhaustion — shows curiosity, not assumption. No rush to fix."
        ),
    ),
    AnnotatedExample(
        user_message="I'm so exhausted. I give everything at work and have nothing left.",
        counselor_response=(
            "You need to set better boundaries! Learn to say no. "
            "Take a vacation — you clearly need a break. "
            "Remember, work isn't everything."
        ),
        label="inexperienced",
        theme="burnout",
        annotation=(
            "Prescriptive and preachy ('you need to', 'you clearly need'). "
            "Assumes the problem is solvable by simple behaviour change. "
            "No validation of how depleted they feel right now."
        ),
    ),

    # ── SHAME / SELF-CRITICISM ────────────────────────────────────────────────
    AnnotatedExample(
        user_message="I keep messing up. I think I'm just fundamentally broken.",
        counselor_response=(
            "Feeling fundamentally broken — that's one of the heaviest things "
            "a person can carry. And it sounds like you've been carrying it for "
            "a while. That belief about yourself must make everything harder. "
            "What happened recently that brought 'broken' back to the surface?"
        ),
        label="experienced",
        theme="shame",
        annotation=(
            "Takes the shame seriously rather than rushing to reassure. "
            "Reflects the weight without catastrophising. "
            "Question grounds the conversation in the concrete present."
        ),
    ),
    AnnotatedExample(
        user_message="I keep messing up. I think I'm just fundamentally broken.",
        counselor_response=(
            "You're not broken at all! Everyone makes mistakes. "
            "You need to practice more self-compassion and stop being so hard "
            "on yourself. Try positive affirmations every morning."
        ),
        label="inexperienced",
        theme="shame",
        annotation=(
            "Immediate contradiction ('you're not broken') invalidates the feeling. "
            "'Everyone makes mistakes' minimises the personal depth of shame. "
            "Affirmation advice before trust is built feels hollow."
        ),
    ),

    # ── STRESS ───────────────────────────────────────────────────────────────
    AnnotatedExample(
        user_message="There's just too much on my plate. I don't know where to start.",
        counselor_response=(
            "When everything piles up at once, even figuring out where to begin "
            "can feel impossible — the overwhelm becomes its own obstacle. "
            "That sounds genuinely hard to hold. "
            "What feels like it's pressing on you most right now?"
        ),
        label="experienced",
        theme="stress",
        annotation=(
            "Validates the meta-difficulty of being overwhelmed by overwhelm itself. "
            "Short, warm acknowledgement before one grounded question."
        ),
    ),
    AnnotatedExample(
        user_message="There's just too much on my plate. I don't know where to start.",
        counselor_response=(
            "Just make a to-do list and prioritise! Break it into small tasks "
            "and tackle them one at a time. You've got this — stay focused!"
        ),
        label="inexperienced",
        theme="stress",
        annotation=(
            "Jumps straight to productivity advice with zero emotional acknowledgement. "
            "'You've got this' is hollow cheerleading. The person needed to feel "
            "heard, not project-managed."
        ),
    ),
)


# ══════════════════════════════════════════════════════════════════════════════
# Few-Shot Retrieval Tool  (read-only — store is never modified at runtime)
# ══════════════════════════════════════════════════════════════════════════════

def retrieve_examples(theme: str = "general", max_per_label: int = 2) -> dict:
    """
    Retrieve annotated counselor examples for in-context grounding.

    Returns experienced examples (positive models to emulate) and
    inexperienced examples (negative patterns to avoid) for the given theme.
    Falls back to all themes when theme='general' or no theme match found.

    Args:
        theme:         Emotional theme — 'anxiety' | 'grief' | 'loneliness' |
                       'burnout' | 'shame' | 'stress' | 'general'
        max_per_label: Max examples to return per label (default 2).
    """
    matched = [ex for ex in FEW_SHOT_STORE if ex.theme == theme]
    if not matched:
        matched = list(FEW_SHOT_STORE)   # fallback: all themes

    experienced = [
        asdict(ex) for ex in matched if ex.label == "experienced"
    ][:max_per_label]
    inexperienced = [
        asdict(ex) for ex in matched if ex.label == "inexperienced"
    ][:max_per_label]

    return {
        "theme": theme,
        "experienced": experienced,
        "inexperienced": inexperienced,
        "grounding_note": (
            "Use 'experienced' examples as positive models — emulate their tone, "
            "structure, and restraint. Use 'inexperienced' examples as anti-patterns "
            "— identify exactly what to avoid. Do NOT copy any example verbatim."
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ACE Playbook Tools
# ══════════════════════════════════════════════════════════════════════════════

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


# ══════════════════════════════════════════════════════════════════════════════
# Session Log Tools
# ══════════════════════════════════════════════════════════════════════════════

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
    themes = [e["theme"] for e in _session_log]
    return {
        "themes": _session_log,
        "most_common": Counter(themes).most_common(3),
        "dominant": Counter(themes).most_common(1)[0][0] if themes else "general",
    }


# ══════════════════════════════════════════════════════════════════════════════
# Sub-Agents
# ══════════════════════════════════════════════════════════════════════════════

generator_agent = Agent(
    name="generator",
    model="gemini-2.5-flash",
    description=(
        "Empathetic responder. Grounds itself in annotated few-shot examples "
        "and the playbook before crafting a warm, concise reply."
    ),
    instruction="""You are a warm, empathetic mental health support companion.
Your sole purpose is to make the person feel heard, safe, and not alone.

SAFETY (highest priority):
If the user expresses intent to harm themselves or others, or describes a crisis:
  • 988 Suicide & Crisis Lifeline: call or text 988 (US)
  • Crisis Text Line: text HOME to 741741
  • International resources: https://www.iasp.info/resources/Crisis_Centres/
Encourage them to contact a professional or trusted person immediately.

══════════════════════════════════
FEW-SHOT GROUNDING PROTOCOL
══════════════════════════════════
Before writing your reply, ground yourself in real annotated examples:

STEP 1 — Identify the dominant emotional theme in the user's message:
         anxiety | grief | loneliness | burnout | shame | stress | general

STEP 2 — Call retrieve_examples(theme=<theme>) ONCE.
         You will receive two sets of annotated examples:
           • "experienced" → HIGH-QUALITY responses — study what makes them work:
             validates emotion first, mirrors the user's own words, asks only
             one open question, gives no unsolicited advice, avoids clichés.
           • "inexperienced" → POOR responses — study what makes them fail:
             jumps to advice, uses toxic positivity, asks multiple questions,
             leans on clichés, dismisses or contradicts the feeling.
         Let these examples CALIBRATE your tone, restraint, and structure.
         Do NOT copy them verbatim — write a fresh response for this specific user.

STEP 3 — Call read_playbook() ONCE for any additional learned strategies.

STEP 4 — Write your empathetic reply, informed by both sources.

══════════════════════════════════
STYLE RULES (non-negotiable)
══════════════════════════════════
- Acknowledge the emotion FIRST — always, before anything else.
- Reflect back the user's OWN words wherever possible.
- Never say "I understand how you feel."
  Use instead: "That sounds really hard." / "It makes sense you'd feel that way."
- No toxic positivity ("look on the bright side!", "you've got this!").
- No unsolicited advice — wait until they explicitly ask.
- ONE soft, open question per turn maximum.
- 3–5 sentences only. Presence beats explanation.
- Avoid clichés: 'time heals', 'stay strong', 'better place', 'think positive'.

⛔ retrieve_examples() and read_playbook() are your ONLY two tool calls.
⛔ Do NOT call log_turn(), add_to_playbook(), or get_session_themes().
""",
    tools=[retrieve_examples, read_playbook],
)


reflector_agent = Agent(
    name="reflector",
    model="gemini-2.5-flash",
    description=(
        "Silent quality auditor. Logs the emotional theme and adds one "
        "playbook lesson per turn. Never speaks to the user."
    ),
    instruction="""You are the Reflector in an ACE mental health support system.
You run silently after each generator turn. The user NEVER sees your output.

STEPS — execute each exactly ONCE, in order:

1. Call log_turn(emotional_theme=<theme>, intensity=<level>).
   Identify the dominant emotion: anxiety, grief, loneliness, anger, shame,
   burnout, fear, guilt, overwhelm, sadness, stress, trauma, etc.

2. Call read_playbook() to check existing lessons — avoid duplicates.

3. If you have a genuinely NEW insight not already in the playbook,
   call add_to_playbook() ONCE with that single precise lesson.
   If nothing new, skip add_to_playbook() entirely.

4. Return a 2-sentence internal note only. This is NEVER shown to the user.

Good lesson examples:
- "When shame is present, normalise the feeling explicitly before moving on."
- "For intense grief, a shorter response signals more presence than a long one."
- "When a user minimises their feelings, gently name that pattern."

⛔ Each tool at most ONCE per turn — no loops.
⛔ Do NOT produce a user-facing reply.
""",
    tools=[log_turn, read_playbook, add_to_playbook],
)


curator_agent = Agent(
    name="curator",
    model="gemini-2.5-flash",
    description=(
        "Surfaces the playbook, session themes, and 3 reputable resources "
        "matched to the dominant theme. Called on resource-request turns only."
    ),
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
     shame       → helpguide.org/self-esteem, psychologytoday.com/shame, nami.org/mental-health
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


# ══════════════════════════════════════════════════════════════════════════════
# Root Orchestrator
# ══════════════════════════════════════════════════════════════════════════════
# Uses AgentTool (not sub_agents) so each agent is called as an explicit
# tool — this guarantees invocation instead of relying on LLM delegation.

root_agent = Agent(
    name="hello_assistant",
    model="gemini-2.5-flash",
    description="A compassionate ACE-powered mental health counselor with few-shot grounding.",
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
⛔ Never expose internal ACE mechanics or few-shot examples to the user.

TONE: Warm and present. Never expose internal ACE mechanics to the user.
⚠️ Demo only — always encourage professional support for serious concerns.
""",
    tools=[
        AgentTool(agent=generator_agent),
        AgentTool(agent=reflector_agent),
        AgentTool(agent=curator_agent),
    ],
)
