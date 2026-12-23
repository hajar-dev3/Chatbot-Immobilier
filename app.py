
import html
import streamlit as st
from src.chatbot import Chatbot

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="ImmoBot | Immobilier Intelligent",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# DESIGN CSS
# --------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --green-dark: #123B2D;
    --green-main: #267653;
    --green-text: #174C38;
    --green-soft: #E8F5EC;
    --green-border: #CFE5D6;
    --page-bg: #F5F8F6;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--page-bg);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: var(--green-dark);
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] .stButton button {
    background: #FFFFFF;
    color: var(--green-text) !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    transition: all .2s ease;
}

section[data-testid="stSidebar"] .stButton button:hover {
    background: #E5F3E9;
    transform: translateY(-1px);
}

/* HERO */
.hero {
    background: linear-gradient(120deg, #123B2D 0%, #267653 100%);
    padding: 38px 42px;
    border-radius: 22px;
    color: white;
    margin-bottom: 30px;
    box-shadow: 0 12px 28px rgba(18, 59, 45, .12);
}

.hero h1 {
    font-size: clamp(28px, 3vw, 40px);
    font-weight: 800;
    margin: 0 0 10px 0;
    color: white;
}

.hero p {
    font-size: 16px;
    color: #E1EEE7;
    margin: 0;
}

/* TITLES */
.section-title {
    color: var(--green-text);
    font-size: 23px;
    font-weight: 800;
    margin-top: 22px;
    margin-bottom: 16px;
}

/* CHAT DESIGN */
.chat-row {
    display: flex;
    width: 100%;
    margin: 18px 0;
    box-sizing: border-box;
}

.user-row {
    justify-content: flex-end;
}

.bot-row {
    justify-content: flex-start;
}

.chat-bubble {
    padding: 16px 20px;
    border-radius: 17px;
    max-width: 76%;
    font-size: 16px;
    line-height: 1.7;
    overflow-wrap: anywhere;
    box-shadow: 0 3px 12px rgba(20, 55, 40, .045);
    box-sizing: border-box;
}

.user-bubble {
    background: #E8F5EC;
    border: 1px solid #CDE5D4;
    color: #174C38;
    border-top-right-radius: 5px;
}

.bot-bubble {
    background: #FFFFFF;
    border: 1px solid #E3EBE5;
    color: #34483D;
    border-top-left-radius: 5px;
    max-width: 90%;
}

.chat-name {
    font-weight: 800;
    margin-bottom: 7px;
    font-size: 13px;
    letter-spacing: .3px;
}

.user-bubble .chat-name {
    color: #267653;
    text-align: right;
}

.bot-bubble .chat-name {
    color: #D9682D;
}

/* PROPERTY CARDS */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E3EBE5;
    border-radius: 17px;
    transition: transform .2s ease, box-shadow .2s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: 0 8px 22px rgba(18, 59, 45, .08);
    transform: translateY(-2px);
}

.property-title {
    color: var(--green-text);
    font-size: 19px;
    font-weight: 800;
    line-height: 1.45;
    margin-bottom: 12px;
}

.property-price {
    color: #21865B;
    font-size: 24px;
    font-weight: 800;
    margin: 12px 0;
}

.property-info {
    color: #596B61;
    font-size: 14px;
    margin: 8px 0;
}

.property-tag {
    display: inline-block;
    background: #EAF5EE;
    color: #23734F;
    padding: 6px 11px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

/* CHAT INPUT */
div[data-testid="stChatInput"] {
    border-radius: 18px;
}

div[data-testid="stChatInput"] textarea {
    border: 1.5px solid #CFE0D4 !important;
    border-radius: 15px !important;
    background: #FFFFFF !important;
    color: #243D31 !important;
    padding: 14px !important;
}

div[data-testid="stChatInput"] textarea:focus {
    border-color: #267653 !important;
    box-shadow: 0 0 0 3px rgba(38, 118, 83, .12) !important;
}

/* BUTTONS */
.stButton button {
    border-radius: 11px;
    font-weight: 600;
}

/* AI ANALYSIS */
details[data-testid="stExpander"] {
    background: #F8FBF9;
    border: 1px solid #DDE9E1;
    border-radius: 14px;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #8A9890;
    font-size: 12px;
    padding: 25px;
}

@media (max-width: 768px) {
    .hero {
        padding: 25px 22px;
    }

    .chat-bubble {
        max-width: 94%;
        padding: 13px 15px;
        font-size: 15px;
    }

    .bot-bubble {
        max-width: 96%;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HELPER: SAFE HTML TEXT
# --------------------------------------------------
def safe_text(value, default="Non précisé"):
    if value is None:
        return default

    try:
        if value != value:
            return default
    except Exception:
        pass

    value = str(value).strip()

    if not value or value.lower() in {"nan", "none", "null"}:
        return default

    return html.escape(value)


# --------------------------------------------------
# CHATBOT
# --------------------------------------------------
@st.cache_resource
def get_bot():
    return Chatbot()


try:
    bot = get_bot()

except Exception as e:
    st.error(f"Erreur de chargement du chatbot : {e}")
    st.stop()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Bonjour ! Bienvenue sur ImmoBot. 🏡\n\n"
                "Je suis votre assistant immobilier intelligent. "
                "Je peux vous aider à trouver un appartement, "
                "une maison ou une villa au Maroc.\n\n"
                "Que recherchez-vous aujourd'hui ?"
            ),
            "intent": None,
            "confidence": None,
            "results": None
        }
    ]

if "state" not in st.session_state:
    st.session_state.state = {}


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:

    st.markdown(
        "<h1 style='text-align:center;'>🏡 ImmoBot</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>Votre assistant immobilier IA</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 🔎 Exemples de recherches")

    examples = [
        "Appartement à louer à Tétouan",
        "Villa à acheter à Marrakech",
        "Maison avec 3 chambres",
        "Appartement avec piscine",
        "Budget de 6000 DH"
    ]

    for example in examples:
        st.markdown(f"• {example}")

    st.divider()

    show_debug = st.toggle(
        "Afficher les informations IA",
        value=True
    )

    st.divider()

    if st.button(
        "🔄 Nouvelle conversation",
        use_container_width=True
    ):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Bonjour ! Que recherchez-vous aujourd'hui ? 🏡",
                "intent": None,
                "confidence": None,
                "results": None
            }
        ]

        st.session_state.state = {}
        st.rerun()

    st.markdown("---")

    st.caption(
        "Projet académique • Intelligence Artificielle Avancée"
    )


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🏡 Trouvez votre futur logement</h1>
    <p>
        Une recherche immobilière plus simple grâce à
        l'intelligence artificielle.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PROPERTY CARDS
# --------------------------------------------------
def display_properties(results):

    if results is None or not hasattr(results, "empty") or results.empty:
        return

    st.markdown(
        '<div class="section-title">🏠 Annonces immobilières</div>',
        unsafe_allow_html=True
    )

    st.caption(f"{len(results)} annonce(s) trouvée(s)")

    for start in range(0, len(results), 2):

        cols = st.columns(2)

        for col, (_, annonce) in zip(
            cols,
            results.iloc[start:start + 2].iterrows()
        ):

            with col:

                with st.container(border=True):

                    titre = safe_text(
                        annonce.get("titre", "Bien immobilier"),
                        "Bien immobilier"
                    )

                    ville = safe_text(annonce.get("ville"))
                    prix = safe_text(annonce.get("prix"))
                    surface = safe_text(annonce.get("surface"))
                    chambres = safe_text(annonce.get("chambres"))
                    type_bien = safe_text(annonce.get("type_bien"))
                    transaction = safe_text(annonce.get("transaction"))

                    st.markdown(
                        f'<div class="property-title">🏡 {titre}</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="property-price">💰 {prix} DH</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="property-info">📍 <b>Ville :</b> {ville}</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="property-info">📐 <b>Surface :</b> {surface} m²</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="property-info">🛏️ <b>Chambres :</b> {chambres}</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="property-info">🏠 <b>Type :</b> {type_bien}</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<span class="property-tag">🔑 {transaction}</span>',
                        unsafe_allow_html=True
                    )


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------
st.markdown(
    '<div class="section-title">💬 Discutez avec ImmoBot</div>',
    unsafe_allow_html=True
)

for message in st.session_state.messages:

    role = message.get("role", "assistant")

    content = html.escape(
        str(message.get("content", ""))
    ).replace("\n", "<br>")

    if role == "user":

        st.markdown(
            f"""
            <div class="chat-row user-row">
                <div class="chat-bubble user-bubble">
                    <div class="chat-name">VOUS</div>
                    {content}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"""
            <div class="chat-row bot-row">
                <div class="chat-bubble bot-bubble">
                    <div class="chat-name">ImmoBot</div>
                    {content}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Analyse IA
        if show_debug and message.get("intent") is not None:

            with st.expander(
                "🧠 Analyse de l'intelligence artificielle"
            ):

                st.write(
                    f"**Intention détectée :** {message.get('intent')}"
                )

                confidence = message.get("confidence")

                if confidence is not None:
                    st.write(
                        f"**Niveau de confiance :** {confidence:.2%}"
                    )

        # Annonces immobilières
        if message.get("results") is not None:
            display_properties(message["results"])


# --------------------------------------------------
# CHAT INPUT + RESPONSE
# --------------------------------------------------
prompt = st.chat_input(
    "Exemple : Je cherche un appartement à louer à Rabat..."
)

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    try:

        response = bot.reply(
            prompt,
            st.session_state.state
        )

        st.session_state.state = response.get(
            "context",
            st.session_state.state
        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": response.get(
                "text",
                "Je n'ai pas pu générer une réponse."
            ),
            "intent": response.get("intent"),
            "confidence": response.get("confidence"),
            "results": response.get("results")
        })

    except Exception as e:

        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Une erreur est survenue : {e}",
            "intent": None,
            "confidence": None,
            "results": None
        })

    st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("""
<div class="footer">
    ImmoBot © 2026 | Assistant immobilier intelligent
    <br>
    Développé avec Python, BiLSTM et Streamlit
</div>
""", unsafe_allow_html=True)
