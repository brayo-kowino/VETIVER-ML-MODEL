import os
import streamlit as st
import config


def render_sidebar(cb_model) -> None:
    """Render friendly sidebar readiness, guide, and collapsed developer telemetry."""
    with st.sidebar:
        st.subheader(":material/eco: Vetiver AI Platform")
        st.caption("Geotechnical Site Assessment · 3D GIS Studio · AI Consultation ")
        st.divider()

        st.markdown("##### How to Use")
        st.caption(
            "1. **Select Site:** Enter GPS coords or pick a corridor in Tab 1 or Tab 2.\n\n"
            "2. **Assess Stability:** Review slope safety factor (FoS), root anchoring & remediations.\n\n"
            "3. **Design & Export:** Generate contractor BoQ, download reports, or chat with AI."
        )

        st.divider()
        # Advanced Developer Specs (Cleanly Collapsed)
        with st.expander("Advanced Engine Specs", expanded=False):
            st.caption(
                "• **Evidence Base:** 184 Empirical Trials (124 Success + 60 Failure Cases)\n"
                "• **Physics Boundaries:** 10 Deterministic Biomechanical Limit Rules\n"
                "• **Classifier:** CatBoost with grouped validation by source reference\n"
                "• **Explainability:** Native TreeSHAP Feature Attributions\n"
                "• **Knowledge Engine:** LlamaIndex Vector RAG + Qwen 2.5 3B"
            )

            docstore_file = os.path.join(config.STORAGE_DIR, "docstore.json")
            storage_status = "Persisted Index Available" if os.path.exists(docstore_file) else "Index Not Created"
            st.caption(f"• **Index Status:** {storage_status}")
            st.caption(f"• **CPU Threads:** {config.OLLAMA_NUM_THREADS}")
            st.caption(f"• **Top-K Retrieval:** {config.RAG_SIMILARITY_TOP_K}")
            st.caption(f"• **Chunk Size / Overlap:** {config.RAG_CHUNK_SIZE} / {config.RAG_CHUNK_OVERLAP}")
