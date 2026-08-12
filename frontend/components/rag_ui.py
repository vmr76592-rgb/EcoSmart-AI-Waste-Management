"""
Agentic AI & RAG Knowledge Assistant Component for Streamlit UI.
Provides multi-persona conversational guidance backed by vectorized municipal
solid waste regulations, hazardous SOPs, and circular economy benchmarks.
"""

import streamlit as st
from backend.rag_engine import rag_service


def render_rag_assistant():
    st.markdown("### 🤖 Agentic AI & RAG Eco-Advisor")
    st.markdown("Vector-grounded conversational agent providing domain-specific guidance on waste regulations, hazardous containment SOPs, and fleet operations.")

    # Persona Selector & Configuration
    top_col1, top_col2 = st.columns([1.5, 2.5], gap="medium")
    with top_col1:
        agent_role = st.selectbox(
            "Select Agent Persona:",
            ["Eco-Consultant", "Fleet-Dispatcher", "Hazard-Auditor"],
            index=0,
            help="Adapts reasoning directives and specialized knowledge focus"
        )
    role_descriptions = {
        "Eco-Consultant": "🌱 Municipal Sorting, Polymer Codes, Composting Kinetics & Circular Economy",
        "Fleet-Dispatcher": "🚛 Logistics Briefings, Bin Fill Telemetry & Fleet Carbon Analytics",
        "Hazard-Auditor": "⚠️ Hazardous SOPs, Chemical Spill Containment & Regulatory MSDS Audits"
    }
    active_desc = role_descriptions.get(agent_role, "")

    with top_col2:
        st.markdown(f"""
        <div style="background: rgba(30, 41, 59, 0.6); border-radius: 8px; padding: 0.6rem 1rem; border: 1px solid rgba(255,255,255,0.06);">
            <small style="color: #94a3b8;"><b>Active Role Directive:</b></small><br>
            <span style="font-size: 0.85rem; color: #38bdf8;">{active_desc}</span>
        </div>
        """, unsafe_allow_html=True)

    # Initialize chat history in session state
    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = [
            {
                "role": "assistant",
                "content": "Hello! I am your **Smart Waste Management & RAG AI Copilot**. How can I assist you with municipal sorting protocols, hazardous waste safety, or fleet route optimization today?",
                "citations": [],
                "actions": []
            }
        ]

    # Quick Preset Questions Bar
    st.markdown("##### 💡 Suggested Questions")
    q1, q2, q3, q4 = st.columns(4)
    preset_query = None
    with q1:
        if st.button("🔋 Lithium Battery Safety", use_container_width=True):
            preset_query = "How to safely dispose of damaged Lithium-Ion batteries and prevent thermal runaway?"
    with q2:
        if st.button("♻️ Polymer Resin Codes", use_container_width=True):
            preset_query = "Explain plastic polymer recycling codes (PET, HDPE, PP) and EPR mandates."
    with q3:
        if st.button("🌱 Food Waste Composting", use_container_width=True):
            preset_query = "What are the municipal standards and carbon benefits for organic food waste composting?"
    with q4:
        if st.button("🚛 Fleet Route Efficiency", use_container_width=True):
            preset_query = "How does IoT dynamic routing reduce diesel consumption and truck emissions?"

    # Display Chat History
    st.markdown("---")
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.rag_messages:
            with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "👤"):
                st.markdown(msg["content"])
                
                # Render citations if available
                if msg.get("citations"):
                    st.markdown("###### 📚 Retrieved Regulatory Citations:")
                    for cit in msg["citations"]:
                        st.markdown(f"""
                        <div class="citation-card">
                            <div class="citation-title">📄 [{cit['id']}] {cit['title']} &middot; <i>{cit['category']}</i> (Relevance: {cit['relevance_score'] * 100:.0f}%)</div>
                            <div style="color: #cbd5e1; font-size: 0.85rem;">{cit['snippet']}</div>
                        </div>
                        """, unsafe_allow_html=True)

                # Render action checklist if available
                if msg.get("actions"):
                    st.markdown("###### ✅ Recommended Action Checklist:")
                    for act in msg["actions"]:
                        st.markdown(f"- [ ] {act}")

    # Chat Input Box
    user_input = st.chat_input("Ask a waste management, hazardous protocol, or fleet logistics question...")
    query_to_send = preset_query if preset_query else user_input

    if query_to_send:
        # Add user message
        st.session_state.rag_messages.append({"role": "user", "content": query_to_send})
        
        with st.chat_message("user", avatar="👤"):
            st.markdown(query_to_send)

        # Generate Agentic RAG response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner(f"{agent_role} is searching knowledge base and formulating grounded response..."):
                response = rag_service.run_agentic_reasoning(
                    message=query_to_send,
                    role=agent_role,
                    conversation_history=st.session_state.rag_messages
                )

                st.markdown(response.reply)

                if response.citations:
                    st.markdown("###### 📚 Retrieved Regulatory Citations:")
                    for cit in response.citations:
                        st.markdown(f"""
                        <div class="citation-card">
                            <div class="citation-title">📄 [{cit.id}] {cit.title} &middot; <i>{cit.category}</i> (Relevance: {cit.relevance_score * 100:.0f}%)</div>
                            <div style="color: #cbd5e1; font-size: 0.85rem;">{cit.snippet}</div>
                        </div>
                        """, unsafe_allow_html=True)

                if response.recommended_actions:
                    st.markdown("###### ✅ Recommended Action Checklist:")
                    for act in response.recommended_actions:
                        st.markdown(f"- [ ] {act}")

                # Save to session state
                st.session_state.rag_messages.append({
                    "role": "assistant",
                    "content": response.reply,
                    "citations": [c.model_dump() for c in response.citations],
                    "actions": response.recommended_actions
                })
