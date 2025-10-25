import os
import streamlit as st
from openai import OpenAI
from sentence_transformers import SentenceTransformer, util
from bert_score import score
import textstat
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import torch

st.set_page_config(page_title="Text Humanizer + EVAL", page_icon="✍️", layout="centered")

st.title(" Text Humanizer + Evaluator")
st.markdown("Transform AI-generated text into human-like content and evaluate its quality")

with st.sidebar:
    st.header(" Configuration")
    api_key = st.text_input("Nebius API Key", type="password", help="Enter your Nebius AI API key")
    st.markdown("---")
    st.markdown("### About")
    st.markdown("This app humanizes AI-generated text and evaluates how natural and semantically accurate it is.")

# Input text
input_text = st.text_area(
    "Enter text to humanize:",
    height=200,
    placeholder="Paste your AI-generated text here...",
)

# Humanize button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    humanize_btn = st.button("Humanize Text", use_container_width=True, type="primary")

# Session state for storing humanized text
if "humanized_text" not in st.session_state:
    st.session_state.humanized_text = ""

# Process the text
if humanize_btn:
    if not api_key:
        st.error(" Please enter your Nebius API key in the sidebar")
    elif not input_text.strip():
        st.warning(" Please enter some text to humanize")
    else:
        with st.spinner("Humanizing your text..."):
            try:
                client = OpenAI(
                    base_url="https://api.studio.nebius.com/v1/",
                    api_key=api_key
                )
                
                system_prompt = """You are a professional writer tasked with rewriting content to make it completely undetectable by AI detection tools.
Keep the meaning same but write like a human, using contractions, variable sentence lengths, natural rhythm, and mild imperfections."""
                
                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Rewrite naturally:\n\n{input_text}"}
                    ],
                    temperature=0.9,
                    max_tokens=2000,
                    top_p=0.95,
                    frequency_penalty=0.3,
                    presence_penalty=0.3
                )
                
                humanized_text = response.choices[0].message.content.strip()
                st.session_state.humanized_text = humanized_text
                
                st.success(" Text humanized successfully!")
                st.markdown("### Humanized Output:")
                st.markdown("---")
                st.write(humanized_text)
                st.markdown("---")
                st.code(humanized_text, language=None)
                
            except Exception as e:
                st.error(f" Error: {str(e)}")
                st.info(" Please check your API key and try again")

# Evaluation Section
if st.session_state.humanized_text:
    st.markdown("##  Evaluate Text Performance")
    st.markdown("Compare the original and humanized text for quality and naturalness")

    if st.button(" Evaluate Performance", use_container_width=True):
        with st.spinner(" Calculating metrics..."):
            original = input_text.strip()
            humanized = st.session_state.humanized_text.strip()

            # ---- Semantic Similarity ----
            model = SentenceTransformer('all-MiniLM-L6-v2')
            emb1 = model.encode(original, convert_to_tensor=True)
            emb2 = model.encode(humanized, convert_to_tensor=True)
            cosine_sim = util.pytorch_cos_sim(emb1, emb2).item()

            P, R, F1 = score([humanized], [original], lang='en', verbose=False)
            bert_f1 = F1.mean().item()

            # ---- Readability Metrics ----
            flesch = textstat.flesch_reading_ease(humanized)
            grade = textstat.flesch_kincaid_grade(humanized)
            fog = textstat.gunning_fog(humanized)

            # ---- Perplexity (Fluency) ----
            model_id = "gpt2"
            model_ppl = GPT2LMHeadModel.from_pretrained(model_id)
            tokenizer = GPT2TokenizerFast.from_pretrained(model_id)

            encodings = tokenizer(humanized, return_tensors='pt')
            max_length = model_ppl.config.n_positions
            stride = 512

            nlls = []
            for i in range(0, encodings.input_ids.size(1), stride):
                begin_loc = max(i + stride - max_length, 0)
                end_loc = min(i + stride, encodings.input_ids.size(1))
                trg_len = end_loc - i
                input_ids = encodings.input_ids[:, begin_loc:end_loc]
                target_ids = input_ids.clone()
                with torch.no_grad():
                    outputs = model_ppl(input_ids, labels=target_ids)
                    neg_log_likelihood = outputs.loss * trg_len
                nlls.append(neg_log_likelihood)

            ppl = torch.exp(torch.stack(nlls).sum() / end_loc).item()

            # ---- Display Results ----
            st.markdown("###  Semantic Similarity")
            c1, c2 = st.columns(2)
            c1.metric("Cosine Similarity", f"{cosine_sim:.3f}", "≥ 0.85 ideal")
            c2.metric("BERTScore (F1)", f"{bert_f1:.3f}", "≥ 0.90 ideal")

            st.markdown("###  Readability")
            c3, c4, c5 = st.columns(3)
            c3.metric("Flesch Reading Ease", f"{flesch:.1f}", "≥ 60 is good")
            c4.metric("Grade Level", f"{grade:.1f}", "8–12 ideal")
            c5.metric("Gunning Fog", f"{fog:.1f}", "≤ 12 is simple")

            st.markdown("###  Fluency")
            st.metric("Perplexity (GPT-2)", f"{ppl:.2f}", "20-50 human-like")

            st.markdown("---")
            st.info("""
**Interpretation:**
-  Higher similarity means meaning preserved.
-  Flesch ≥ 60 → easy to read.
-  Perplexity 20–50 → natural human fluency.
-  Lower Grade/Fog → simpler, more human text.
""")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; font-size: 0.9em;'>"
    "Get your API key from Nebius AI Studio — Evaluator powered by open metrics</div>",
    unsafe_allow_html=True
)