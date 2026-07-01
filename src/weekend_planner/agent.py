from dotenv import load_dotenv
load_dotenv()

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from crewai import Agent, Task, Crew, LLM, Process
from crewai_tools import SerperDevTool
import os
import re
import json
import boto3
import uuid
from datetime import datetime, timezone

app = BedrockAgentCoreApp()

llm = LLM(model="bedrock/us.amazon.nova-pro-v1:0")
serper = SerperDevTool(api_key=os.environ.get("SERPER_API_KEY"))

memory_client = boto3.client("bedrock-agentcore", region_name=os.environ.get("AWS_REGION_NAME", "us-east-1"))
MEMORY_ID = "weekend_planner-2t60Zi4BIb"


# ── Memory ─────────────────────────────────────────────────────────────────────

def get_memory_context(session_id: str) -> str:
    try:
        previous_events = memory_client.list_events(
            memoryId=MEMORY_ID,
            actorId="user",
            sessionId=session_id,
            maxResults=10,
        )
        events = previous_events.get("events", [])
        if not events:
            return "No prior history."
        lines = ["PAST INTERACTIONS — do not repeat anything already visited or done:"]
        for event in events:
            for item in event.get("payload", []):
                conv = item.get("conversational", {})
                role = conv.get("role", "")
                text = conv.get("content", {}).get("text", "")
                if text:
                    lines.append(f"[{role}]: {text[:400]}")
        return "\n".join(lines)
    except Exception as e:
        import traceback; traceback.print_exc()
        return "No prior history available."


def save_memory(session_id: str, user_input: str, plan: str):
    try:
        memory_client.create_event(
            memoryId=MEMORY_ID,
            actorId="user",
            sessionId=session_id,
            eventTimestamp=datetime.now(timezone.utc),
            payload=[
                {"conversational": {"content": {"text": user_input}, "role": "USER"}},
                {"conversational": {"content": {"text": plan}, "role": "ASSISTANT"}},
            ],
            clientToken=str(uuid.uuid4()),
        )
        print(f"Memory saved for session {session_id}")
    except Exception as e:
        import traceback; traceback.print_exc()


# ── Extract plain text from LLM response if wrapped in message JSON ────────────

def extract_text(raw) -> str:
    """Unwrap Nova Pro's message envelope if present, return plain text."""
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                data = json.loads(stripped)
            except Exception:
                return raw
            # {"messages": [{"content": [{"parts": [{"content": "..."}]}]}]}
            if isinstance(data, dict) and "messages" in data:
                parts = []
                for msg in data["messages"]:
                    for content_block in msg.get("content", []):
                        for part in content_block.get("parts", []):
                            if isinstance(part, dict) and "content" in part:
                                parts.append(part["content"])
                if parts:
                    return "\n\n".join(parts)
            # flat {"content": "..."} or {"text": "..."}
            if isinstance(data, dict):
                return data.get("content") or data.get("text") or raw
        return raw
    return str(raw)


# ── Post-processing ────────────────────────────────────────────────────────────

_MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}

def filter_past_dates(text: str, weekend_dates: str) -> str:
    target_month = None
    target_year = 2026
    for month_name, month_num in _MONTH_MAP.items():
        if month_name in weekend_dates.lower():
            target_month = month_num
            break
    m = re.search(r'20\d{2}', weekend_dates)
    if m:
        target_year = int(m.group())
    if target_month is None:
        return text

    filtered = []
    for line in text.splitlines():
        reject = False
        for month_name, month_num in _MONTH_MAP.items():
            if month_name in line.lower():
                yr_m = re.search(r'20\d{2}', line)
                line_year = int(yr_m.group()) if yr_m else target_year
                if (line_year < target_year) or (line_year == target_year and month_num < target_month):
                    reject = True
                    print(f"Date filter removed: {line.strip()}")
                    break
        if not reject:
            filtered.append(line)
    return "\n".join(filtered)


# ── Task output callback: unwrap Nova Pro JSON envelope ───────────────────────

def unwrap_output(output) -> None:
    """Callback fired after each task — strips Nova Pro's message JSON wrapper."""
    output.raw = extract_text(output.raw)


# ── Helper: make a specialist search agent ─────────────────────────────────────

def make_search_agent(role: str, goal: str) -> Agent:
    return Agent(
        role=role,
        goal=goal,
        backstory=(
            "You are a specialist researcher. You use your search tool to find real, "
            "current information. You ONLY report what you actually find in search results. "
            "You never invent event names, artists, venues, dates, or prices. "
            "If search returns nothing useful, you say so."
        ),
        tools=[serper],
        llm=llm,
        verbose=True,
        max_iter=5,
        max_retry_limit=2,
    )


# ── Crew builder ───────────────────────────────────────────────────────────────

def build_plan(weekend_dates: str, user_feedback: str, memory_context: str, current_plan: str = "") -> str:

    # ── 9 specialist search agents ──────────────────────────────────────────────
    movies_agent = make_search_agent(
        role="Cinema Research Specialist",
        goal="Find movies currently showing at Golden Village and other Singapore cinemas this weekend.",
    )
    concerts_agent = make_search_agent(
        role="Concerts & Shows Research Specialist",
        goal="Find real concerts, live music, theatre, and shows happening in Singapore this weekend via SISTIC and other sources.",
    )
    food_agent = make_search_agent(
        role="Food & Dining Research Specialist",
        goal="Find food festivals, hawker events, pop-up dining, and food markets in Singapore this weekend.",
    )
    outdoor_agent = make_search_agent(
        role="Outdoor Activities Research Specialist",
        goal="Find outdoor activities, nature parks, beaches, hiking trails, and cycling events in Singapore this weekend.",
    )
    arts_agent = make_search_agent(
        role="Arts & Culture Research Specialist",
        goal="Find art exhibitions, museum events, galleries, and cultural shows open in Singapore this weekend.",
    )
    family_agent = make_search_agent(
        role="Family Activities Research Specialist",
        goal="Find family-friendly and kids activities — zoo, science centre, playgrounds, theme parks in Singapore this weekend.",
    )
    nightlife_agent = make_search_agent(
        role="Nightlife Research Specialist",
        goal="Find nightlife events — clubs, rooftop bars, live music bars, night festivals in Singapore this weekend.",
    )
    experiences_agent = make_search_agent(
        role="Unique Experiences Research Specialist",
        goal="Find unique ticketed experiences on Klook, GetYourGuide, and similar platforms in Singapore this weekend.",
    )
    markets_agent = make_search_agent(
        role="Markets & Shopping Research Specialist",
        goal="Find weekend bazaars, flea markets, pop-up markets, and shopping events in Singapore this weekend.",
    )

    # ── Curator agent (no search tool) ─────────────────────────────────────────
    curator = Agent(
        role="Weekend Plan Curator",
        goal="Combine all specialist research into one clean, accurate Singapore weekend plan. Apply user feedback precisely.",
        backstory=(
            "You are a careful editor. You only include events that the specialist researchers found. "
            "You apply user feedback exactly — if they say no cartoons, remove all animated films. "
            "If they name a visited place, remove it. You never invent content."
        ),
        tools=[],
        llm=llm,
        verbose=True,
        max_iter=5,
        max_retry_limit=2,
    )

    # ── Search tasks (async = run in parallel) ─────────────────────────────────

    date_rule = (
        f"IMPORTANT: Only include items confirmed on {weekend_dates}. "
        f"If the date is not in the {weekend_dates} range, skip it. Never invent content."
    )

    movies_task = Task(
        description=f"""
Search for movies now showing in Singapore cinemas on {weekend_dates}.
Run these searches:
1. Search: "golden village singapore now showing July 2026"
2. Search: "shaw theatres singapore movies July 2026"
3. Search: "cathay cineplexes singapore now showing July 2026"

For each movie found report: Title, Cinema, Showtimes, Rating, Genre.
{date_rule}
""",
        expected_output="List of movies with title, cinema, showtimes, rating, genre. Only real results.",
        agent=movies_agent,
        async_execution=True,
        callback=unwrap_output,
    )

    concerts_task = Task(
        description=f"""
Search for concerts, live shows, and theatre performances in Singapore on {weekend_dates}.
Run these searches:
1. Search: "SISTIC Singapore concerts {weekend_dates} 2026"
2. Search: "Singapore live music shows events {weekend_dates} 2026"
3. Search: "Singapore theatre performance {weekend_dates} 2026"

For each show found report: Name, Artist/Performer, Venue, Date & Time, Ticket Price, Source URL.
{date_rule}
""",
        expected_output="List of concerts/shows with name, performer, venue, date/time, price, URL. Only real results.",
        agent=concerts_agent,
        async_execution=True,
        callback=unwrap_output,
    )

    food_task = Task(
        description=f"""
Search for food events, hawker festivals, and dining experiences in Singapore on {weekend_dates}.
Run these searches:
1. Search: "Singapore food festival hawker event {weekend_dates} 2026"
2. Search: "Singapore pop-up dining brunch event {weekend_dates} 2026"

For each event found report: Name, Location, Date & Time, Price if any.
{date_rule}
""",
        expected_output="List of food events with name, location, date/time, price. Only real results.",
        agent=food_agent,
        async_execution=True,
        callback=unwrap_output,
    )

    outdoor_task = Task(
        description=f"""
Search for outdoor and nature activities in Singapore suitable for the weekend of {weekend_dates}.
Parks, beaches, and nature spots are always open — do NOT require a specific event date.
Run these searches:
1. Search: "best outdoor activities Singapore 2026"
2. Search: "Singapore Sentosa beach parks hiking cycling things to do"
3. Search: "Singapore nature reserves gardens outdoor weekend"

For each activity found report: Name, Location, Opening Hours, Admission Cost.
Include permanent attractions (parks, beaches, nature reserves) even if they have no specific event date.
""",
        expected_output="List of outdoor activities with name, location, opening hours, cost. Permanent attractions are valid even without a specific event date.",
        agent=outdoor_agent,
        async_execution=True,
        callback=unwrap_output,
    )

    arts_task = Task(
        description=f"""
Search for art exhibitions and cultural attractions in Singapore open on weekends.
Run these searches:
1. Search: "Singapore art exhibition museum currently showing 2026"
2. Search: "Singapore gallery cultural event open weekends 2026"

For each item found report: Name, Venue, Opening Hours, Admission Price.
Permanent museums and galleries are valid — include them if open on weekends.
Only skip an exhibition if its end date is explicitly before {weekend_dates}.
""",
        expected_output="List of art/culture venues with name, venue, hours, price. Permanent attractions included if open weekends.",
        agent=arts_agent,
        async_execution=True,
        callback=unwrap_output,
    )

    family_task = Task(
        description=f"""
Search for family and kids activities in Singapore suitable for the weekend of {weekend_dates}.
Run these searches:
1. Search: "Singapore zoo aquarium science centre kids things to do 2026"
2. Search: "Singapore family activities kids weekend attractions 2026"

For each activity found report: Name, Location, Age Group, Cost.
Permanent attractions (zoo, science centre, theme parks) are valid even without a specific event date.
""",
        expected_output="List of family activities with name, location, age group, cost. Permanent attractions included.",
        agent=family_agent,
        async_execution=True,
        callback=unwrap_output,
    )

    nightlife_task = Task(
        description=f"""
Search for nightlife events in Singapore on {weekend_dates}.
Run these searches:
1. Search: "Singapore nightlife events bars {weekend_dates} 2026"
2. Search: "Singapore rooftop bar club event {weekend_dates} 2026"
3. Search: "Singapore night festival live music {weekend_dates} 2026"

For each venue/event found report: Name, Location, Type, Entry Fee if any.
{date_rule}
""",
        expected_output="List of nightlife options with name, location, type, entry fee. Only real results.",
        agent=nightlife_agent,
        async_execution=True,
        callback=unwrap_output,
    )

    experiences_task = Task(
        description=f"""
Search for unique ticketed experiences in Singapore on {weekend_dates}.
Run these searches:
1. Search: "Klook Singapore experiences activities July 2026"
2. Search: "GetYourGuide Singapore unique experiences {weekend_dates} 2026"

For each experience found report: Name, Provider, Location, Duration, Price.
{date_rule}
""",
        expected_output="List of unique experiences with name, provider, location, duration, price. Only real results.",
        agent=experiences_agent,
        async_execution=True,
        callback=unwrap_output,
    )

    markets_task = Task(
        description=f"""
Search for markets, bazaars, and shopping events in Singapore on {weekend_dates}.
Run these searches:
1. Search: "Singapore flea market bazaar pop-up {weekend_dates} 2026"
2. Search: "Singapore weekend market shopping event {weekend_dates} 2026"

For each market found report: Name, Location, Date & Time, What's sold.
{date_rule}
""",
        expected_output="List of markets with name, location, date/time, description. Only real results.",
        agent=markets_agent,
        async_execution=True,
        callback=unwrap_output,
    )

    # ── Curator task (runs after all parallel tasks complete) ──────────────────
    curator_task = Task(
        description=f"""
Combine all the specialist research below into one clean, well-formatted Singapore weekend plan.

WEEKEND DATES: {weekend_dates}

USER FEEDBACK TO APPLY:
{user_feedback if user_feedback else "None — first plan, present everything found."}

MEMORY — never suggest these again:
{memory_context}

{"CURRENT PLAN TO REFINE (apply feedback to this, do not ignore existing content):" + chr(10) + current_plan if current_plan else ""}

INSTRUCTIONS:
- Use ONLY what the specialist agents found. Do not add anything they didn't find.
- Apply user feedback exactly: "no cartoons" = remove all animated/cartoon films from movies section.
- Remove anything in the memory context (already visited/done).
- For event-based categories (Movies, Concerts, Food events, Nightlife, Markets): only include items confirmed on {weekend_dates}.
- For always-open categories (Outdoor, Arts, Family, Experiences): permanent attractions are valid — include them even without a specific event date.
- Format under these headers:
  🎬 Movies
  🎵 Concerts & Shows
  🍜 Food & Dining
  🌿 Outdoor & Nature
  🎨 Arts & Culture
  👨‍👩‍👧 Family Activities
  🌙 Nightlife
  🎟 Unique Experiences
  🛍 Markets & Shopping
- Each item: **Name** | Venue | Date/Time | Price | one-line description
- If a category had no results, write: *Nothing found for this weekend*
- Do NOT write TBD. Do NOT write "check website". Do NOT invent events.
""",
        expected_output="Complete, categorised Singapore weekend plan in Markdown. Only real found events. User feedback applied. No TBD or invented content.",
        agent=curator,
        context=[
            movies_task, concerts_task, food_task, outdoor_task, arts_task,
            family_task, nightlife_task, experiences_task, markets_task,
        ],
    )

    crew = Crew(
        agents=[
            movies_agent, concerts_agent, food_agent, outdoor_agent, arts_agent,
            family_agent, nightlife_agent, experiences_agent, markets_agent, curator,
        ],
        tasks=[
            movies_task, concerts_task, food_task, outdoor_task, arts_task,
            family_task, nightlife_task, experiences_task, markets_task,
            curator_task,
        ],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    text = extract_text(result.raw)
    return filter_past_dates(text, weekend_dates)


# ── AgentCore entrypoint ───────────────────────────────────────────────────────

@app.entrypoint
def invoke(payload, context):
    print(f"Payload: {payload}")
    try:
        weekend_dates = payload.get("weekend_dates", "this weekend")
        user_feedback = payload.get("user_feedback", "")
        current_plan  = payload.get("current_plan", "")

        # Use stable user_id as memory key — AgentCore sessionId changes every session
        user_id = payload.get("user_id", "default_user")
        print(f"User ID (memory key): {user_id}")

        memory_context = get_memory_context(user_id)
        print(f"Memory: {memory_context[:200]}")

        plan = build_plan(weekend_dates, user_feedback, memory_context, current_plan)

        user_input_text = f"Weekend: {weekend_dates}"
        if user_feedback:
            user_input_text += f" | Feedback: {user_feedback}"
        save_memory(user_id, user_input_text, plan)

        return {"plan": plan}

    except Exception as e:
        import traceback; traceback.print_exc()
        return {"error": str(e)}


if __name__ == "__main__":
    app.run(port=8080)
