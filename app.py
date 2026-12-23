import streamlit as st
from src.chatbot import Chatbot

st.set_page_config(page_title="Chatbot Immobilier", page_icon="🏡")
st.title("🏡 Chatbot Immobilier")
st.caption("Locations, achats, annonces et critères de recherche — modèle BiLSTM + Streamlit")


@st.cache_resource
def get_bot():
    return Chatbot()


bot = get_bot()
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Bonjour ! Que recherchez-vous : une location ou un achat ?"}]
    st.session_state.state = {}

with st.sidebar:
    st.header("Exemples")
    for ex in ["Je cherche un appartement à louer à Tétouan", "Je veux acheter une villa à Marrakech 2000000 dh",
               "Quels documents pour louer ?", "Détails annonce 12", "Quel est le prix moyen à Tanger ?"]:
        st.code(ex, language=None)
    show_debug = st.checkbox("Afficher intention détectée", value=True)
    if st.button("Nouvelle conversation"):
        st.session_state.clear(); st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Écrivez votre message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    reply, st.session_state.state, info = bot.respond(prompt, st.session_state.state)
    with st.chat_message("assistant"):
        st.markdown(reply)
        if show_debug:
            st.caption(f"🔎 intent: `{info['intent']}` · confiance: {info['confidence']} · entités: {info['entities']}")
    st.session_state.messages.append({"role": "assistant", "content": reply})
