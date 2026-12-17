import io
import contextlib
import requests
import streamlit as st
import streamlit.components.v1 as components

API_BASE = st.secrets.get("API_BASE", "http://127.0.0.1:8010/api/v1")

def render_mermaid(mermaid_code: str, height: int = 320):
    html = f"""
    <div class="mermaid">{mermaid_code}</div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{ startOnLoad: true, theme: 'dark' }});
    </script>
    """
    components.html(html, height=height, scrolling=True)

def render_tutor_enhancements(learner_id: str = "student_01"):
    tab_vision, tab_sandbox, tab_ops = st.tabs([
        "📷 Multimodal & Diagrams",
        "🐍 Live Python Sandbox",
        "📊 Telemetry & Mentor Alerts"
    ])

    with tab_vision:
        uploaded = st.file_uploader("Upload handwritten math or diagram", type=["png", "jpg", "jpeg"])
        note = st.text_input("Question or note about your work", value="Where did I go wrong?")
        if uploaded and st.button("Analyze with Gemini 2.5 Pro Vision"):
            files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
            data = {"learner_id": learner_id, "prompt": note}
            res = requests.post(f"{API_BASE}/tutor/multimodal", files=files, data=data, timeout=60).json()
            st.markdown(res.get("response", ""))

        mermaid_sample = st.text_area("Interactive Concept Flowchart (Mermaid)", value="graph TD;\n  A[Concept Check]-->B{Mastery > 0.8?};\n  B-->|Yes|C[Schedule FSRS Review];\n  B-->|No|D[Socratic Hint];")
        if st.button("Render Diagram"):
            render_mermaid(mermaid_sample)

    with tab_sandbox:
        code = st.text_area("Test Python snippet", value="def bkt_next(p, transit=0.15):\n    return round(p + (1 - p) * transit, 3)\n\nprint('Next mastery:', bkt_next(0.4))", height=160)
        if st.button("Run Snippet"):
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    exec(code, {"__builtins__": {"print": print, "range": range, "len": len, "round": round, "sum": sum}})
                st.code(buf.getvalue() or "(No output)")
            except Exception as e:
                st.error(f"Execution error: {e}")

    with tab_ops:
        if st.button("Refresh Telemetry & Mentor Queue"):
            stats = requests.get(f"{API_BASE}/telemetry/summary", timeout=15).json()
            st.subheader("🚨 At-Risk Learner & Mentor Queue")
            st.dataframe(stats.get("mentor_review_queue", []), use_container_width=True)
            st.subheader("⚡ Routing & Cost Telemetry")
            st.dataframe(stats.get("routing_metrics", []), use_container_width=True)
            st.subheader("💡 Hint Level Distribution")
            st.bar_chart({str(x["hint_level"]): x["count"] for x in stats.get("hint_distribution", [])})
