"""Streamlit web page: request -> draft + trace -> tutor edit -> approve -> Word file."""
import json
import os

import streamlit as st

from classprep import agent, agent_v2, db
from classprep.llm import MockLLM, OpenAILLM

st.set_page_config(page_title="ClassPrep Agent", layout="wide")
db.init_db()
st.title("ClassPrep Agent")

with st.sidebar:
    cls = st.selectbox("Class", ["A", "B", "C"])
    use_mock = st.checkbox("Offline mock LLM (demo only)", value=not os.environ.get("LLM_BASE_URL"))
    st.caption("Class labels only; no real student names.")

request = st.text_area("Lesson request", "Next lesson: ordering food in a restaurant. "
                       "Include a short reading text and 5 exercises.")

if st.button("Prepare materials", type="primary"):
    llm = MockLLM("normal") if use_mock else OpenAILLM()
    with st.spinner("Agent working..."):
        st.session_state["state"] = agent_v2.run_agent_v2(llm, cls, request)

state = st.session_state.get("state")
if state:
    st.subheader(f"Status: {state['status']}")
    with st.expander("Agent trace (what it checked and changed)", expanded=True):
        st.code(agent.render_trace(state), language="text", wrap_lines=True)
    if state["draft"]:
        st.subheader("Draft (edit if needed)")
        edited = st.text_area("Draft JSON", json.dumps(state["draft"], ensure_ascii=False, indent=2), height=360)
        try:
            draft = json.loads(edited)
        except json.JSONDecodeError as e:
            draft = None
            st.error(f"Draft is not valid JSON: {e}")
        if draft:
            chk = agent.recheck(state, draft)
            if chk["ok"]:
                st.success("Vocabulary level, script and pinyin checks pass on this version.")
            else:
                st.warning(json.dumps(chk, ensure_ascii=False, indent=2)[:1500])
            if st.button("Approve and export Word file"):
                res = agent.approve_and_save(state, True, draft)
                if res["ok"]:
                    st.success(f"Saved {res['path']}; class record updated.")
                else:
                    st.error(res["error"])
