import os
import shutil
import streamlit as st
import database
import nlp_engine

FAISS_DB_PATH = "faiss_index"

def render_intake_tab(llm, embeddings):
    st.header("Process New Tickets via PDF")
    
    uploaded_file = st.file_uploader("Upload a complaint document (PDF)", type=["pdf"])

    input_text = ""
    if uploaded_file is not None:
        with st.spinner("Extracting text from PDF..."):
            input_text = nlp_engine.extract_text_from_pdf(uploaded_file)
            
            # Guardrail: Check if the PDF was just a scanned image with no readable text
            if len(input_text.strip()) < 10:
                st.error("Could not extract text. Please ensure the PDF is text-based and not a scanned image.")
            else:
                st.toast(f"PDF loaded! Extracted {len(input_text)} characters.")
                with st.expander("Preview Extracted Text"):
                    st.write(input_text[:1000] + "..." if len(input_text) > 1000 else input_text)

    if st.button("Process & Log to Database"):
        if input_text and len(input_text.strip()) >= 10:
            with st.spinner("Extracting entities and updating persistent memory..."):
                extracted_data = nlp_engine.extract_structured_complaint(input_text, llm)
                database.log_to_database(extracted_data)
                st.session_state.vector_store = nlp_engine.update_faiss_vector_store(
                    input_text, embeddings, st.session_state.vector_store
                )
                
                # UX Update: Using a toast notification instead of a permanent success box
                st.toast("Successfully logged to database and merged into vector memory!")
                st.json(extracted_data)
        else:
            st.error("Please upload a valid text-based PDF document before processing.")


def render_chat_tab(llm):
    # UX Update: Added a clear chat button aligned to the right
    col1, col2 = st.columns([4, 1])
    with col1:
        st.header("Ask the RAG Assistant")
        st.caption("Queries vector store across ALL processed documents")
    with col2:
        if st.button("🧹 Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

    # Render previous chat history and context
    for msg in st.session_state.chat_history:
        st.chat_message(msg["role"]).write(msg["content"])
        if msg["role"] == "assistant" and "context" in msg and msg["context"]:
            with st.chat_message("assistant"):
                with st.expander("🔍 View Retrieved Context"):
                    st.write(msg["context"])

    if query := st.chat_input("Ask about customer complaints..."):
        st.chat_message("user").write(query)

        if st.session_state.vector_store:
            # Unpack both variables from the updated NLP engine
            response, context = nlp_engine.query_rag_assistant(
                query, st.session_state.vector_store, st.session_state.chat_history, llm
            )
            
            with st.chat_message("assistant"):
                st.write(response)
                # Display transparency expander
                with st.expander("🔍 View Retrieved Context"):
                    st.write(context)
        else:
            response = "No vector memory found. Please upload and process a PDF in the 'Data Intake' tab first."
            context = ""
            st.chat_message("assistant").write(response)

        # Save to memory
        st.session_state.chat_history.append({"role": "user", "content": query})
        st.session_state.chat_history.append({"role": "assistant", "content": response, "context": context})


def render_dashboard_tab():
    st.header("Daily Aggregation & Analytics Dashboard")
    
    # UX Update: Cloud Hosting Disclaimer
    st.info("Note: This is a demo environment. Database records reset periodically due to free-tier cloud hosting.")

    df = database.get_all_complaints()

    if not df.empty:
        st.sidebar.header("Dashboard Filters")

        all_categories = list(df["category"].dropna().unique())
        all_sentiments = list(df["sentiment"].dropna().unique())

        selected_category = st.sidebar.multiselect(
            "Filter by Category",
            options=all_categories,
            default=all_categories,
        )
        selected_sentiment = st.sidebar.multiselect(
            "Filter by Sentiment",
            options=all_sentiments,
            default=all_sentiments,
        )

        cat_filter = selected_category if selected_category else all_categories
        sent_filter = selected_sentiment if selected_sentiment else all_sentiments

        filtered_df = df[
            (df["category"].isin(cat_filter)) & (df["sentiment"].isin(sent_filter))
        ]

        # KPI Metrics Cards
        kpi1, kpi2, kpi3 = st.columns(3)
        kpi1.metric("Total Tickets Logged", len(filtered_df))

        top_cat = filtered_df["category"].mode()[0] if not filtered_df.empty else "N/A"
        kpi2.metric("Top Complaint Category", top_cat)

        neg_rate = (filtered_df["sentiment"] == "Negative").mean() * 100 if not filtered_df.empty else 0
        kpi3.metric("Negative Sentiment Rate", f"{neg_rate:.1f}%")

        st.markdown("---")

        # Bar Charts
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("Tickets by Category")
            if not filtered_df.empty:
                st.bar_chart(filtered_df["category"].value_counts())
            else:
                st.info("No records match.")

        with col2:
            st.subheader("Tickets by Product")
            if not filtered_df.empty:
                st.bar_chart(filtered_df["product_type"].value_counts())
            else:
                st.info("No records match.")

        with col3:
            st.subheader("Tickets by Sentiment")
            if not filtered_df.empty:
                st.bar_chart(filtered_df["sentiment"].value_counts())
            else:
                st.info("No records match.")

        # Raw Data View & Controls
        st.subheader("Raw Database Logs")
        st.dataframe(filtered_df, use_container_width=True)

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            csv_data = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Filtered Data as CSV",
                data=csv_data,
                file_name="complaints_export.csv",
                mime="text/csv",
            )

        with btn_col2:
            if st.button("⚠️ Clear All System Data"):
                database.clear_database_records()

                if os.path.exists(FAISS_DB_PATH):
                    shutil.rmtree(FAISS_DB_PATH)

                st.session_state.vector_store = None
                st.session_state.chat_history = []

                st.toast("Database and Vector Store successfully reset!")
                st.rerun()

    else:
        st.info("Database is currently empty. Process a PDF in the 'Data Intake' tab to see analytics.")