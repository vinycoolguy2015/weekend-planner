import streamlit as st
import boto3
import json
import re

# ── Config ─────────────────────────────────────────────────────────────────────
AGENT_RUNTIME_ARN = "arn:aws:bedrock-agentcore:us-east-1:808658323399:runtime/weekend_planner_agent-Qqadl320Ti"
AWS_REGION = "us-east-1"



# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_plan(text: str) -> str:
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        lower = line.strip().lower()
        if re.search(r'\btbd\b', lower):
            continue
        if re.search(r'(check|visit|go to|see)\s+(the\s+)?(website|www\.|http)', lower):
            continue
        if lower in ("upcoming", "placeholder", "n/a", ""):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()

def run_agent(user_id: str, weekend_dates: str, feedback: str, current_plan: str = "") -> dict:
    try:
        client = boto3.client("bedrock-agentcore", region_name=AWS_REGION)
        payload = {
            "user_id": user_id,
            "weekend_dates": weekend_dates,
            "user_feedback": feedback,
            "current_plan": current_plan,
        }
        response = client.invoke_agent_runtime(
            agentRuntimeArn=AGENT_RUNTIME_ARN,
            payload=json.dumps(payload),
        )
        raw = response["response"].read().decode("utf-8")
        print(f"Raw response: {raw[:300]}")
        try:
            data = json.loads(raw)
            return data
        except json.JSONDecodeError:
            return {"plan": raw}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

# ── Session state init ─────────────────────────────────────────────────────────
if "plan" not in st.session_state:
    st.session_state.plan = ""
if "feedback_history" not in st.session_state:
    st.session_state.feedback_history = []
if "satisfied" not in st.session_state:
    st.session_state.satisfied = False

# ── Sidebar ────────────────────────────────────────────────────────────────────
USER_ID = "vpandey"

with st.sidebar:
    st.header("Settings")
    weekend_dates = st.text_input("Weekend Dates", value="5-6 July 2026")
    st.info("Your visited places are remembered across sessions automatically.")
    if st.button("Start Over"):
        st.session_state.plan = ""
        st.session_state.feedback_history = []
        st.session_state.satisfied = False
        st.rerun()

# ── Main UI ────────────────────────────────────────────────────────────────────
st.title("Singapore Weekend Planner")
st.caption("Powered by Amazon Bedrock AgentCore + Nova Pro")

# First plan button
if not st.session_state.plan:
    if st.button("Plan My Weekend", type="primary", use_container_width=True):
        with st.spinner("Searching events, movies, food, activities..."):
            result = run_agent(USER_ID, weekend_dates, "")
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                st.session_state.plan = clean_plan(result.get("plan", ""))
        st.rerun()

# Show plan and refinement loop
if st.session_state.plan and not st.session_state.satisfied:
    st.markdown("## Your Weekend Plan")
    st.markdown(st.session_state.plan)

    if st.session_state.feedback_history:
        with st.expander(f"Refinement history ({len(st.session_state.feedback_history)} rounds)"):
            for i, fb in enumerate(st.session_state.feedback_history, 1):
                st.markdown(f"**Round {i}:** {fb}")

    st.divider()
    st.subheader("Refine or Confirm")

    col1, col2 = st.columns([3, 1])
    with col1:
        feedback = st.text_area(
            "Tell me what to change",
            placeholder="e.g. Only veg restaurants, I've been to Gardens by the Bay, suggest more outdoor options, no nightlife",
            key=f"feedback_{len(st.session_state.feedback_history)}",
            height=80,
        )
    with col2:
        st.write("")
        st.write("")
        satisfied_btn = st.button("I'm Happy! Save Plan", use_container_width=True)
        refine_btn = st.button("Refine Plan", type="primary", use_container_width=True)

    if refine_btn and feedback.strip():
        cumulative_feedback = " | ".join(st.session_state.feedback_history + [feedback.strip()])
        with st.spinner("Applying your changes..."):
            result = run_agent(USER_ID, weekend_dates, cumulative_feedback, current_plan=st.session_state.plan)
        if "error" in result:
            st.error(f"Error: {result['error']}")
        else:
            st.session_state.feedback_history.append(feedback.strip())
            st.session_state.plan = clean_plan(result.get("plan", ""))
            st.rerun()

    if refine_btn and not feedback.strip():
        st.warning("Please describe what you'd like to change.")

    if satisfied_btn:
        st.session_state.satisfied = True
        with open("weekend_plan.md", "w", encoding="utf-8") as f:
            f.write(f"# Weekend Plan — {weekend_dates}\n\n")
            f.write(st.session_state.plan)
        st.rerun()

# Satisfied state
if st.session_state.satisfied:
    st.success("Your plan is saved to weekend_plan.md")
    st.markdown("## Final Weekend Plan")
    st.markdown(st.session_state.plan)
    if st.button("Start Over"):
        st.session_state.plan = ""
        st.session_state.feedback_history = []
        st.session_state.satisfied = False
        st.rerun()
