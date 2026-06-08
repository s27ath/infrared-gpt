import streamlit as st
from rag import answer
from guard import is_infrared

st.set_page_config(page_title="Infrared-GPT", page_icon="🔥", layout="wide")
st.title("Infrared-GPT (Private, On-Device)")

q = st.text_input("Ask an infrared / thermography question:")
fast = st.toggle("⚡ Fast mode (short answers)", value=True)

if st.button("Ask") and q.strip():
    with st.spinner("Thinking..."):
        max_new = 192 if fast else 512
        out, cites, hits = answer(q, max_tokens=max_new)
    if not is_infrared(hits):
        st.warning("I only answer infrared/thermography questions. Please rephrase within the IR domain.")
    else:
        st.markdown(out)
        st.markdown("### Citations")
        for c in cites:
            st.write("•", c)

st.caption("Private RAG: all sources are local. No external calls.")
