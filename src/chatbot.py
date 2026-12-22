
"""Chatbot : classification d'intention (BiLSTM) + extraction d'entites + recherche dans les annonces."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import clean_text, texts_to_padded, load_tokenizer


ROOT = Path(__file__).resolve().parent.parent

VILLES = [
    "Tétouan", "Tanger", "Casablanca", "Rabat",
    "Marrakech", "Fès", "Meknès", "Agadir", "Martil"
]

TYPES = [
    "appartement", "villa", "studio",
    "maison", "riad", "terrain"
]

REPONSES = {
    "salutation": "Bonjour ! 👋 Je suis votre assistant immobilier. Je peux vous aider à trouver une location ou un bien à acheter.",
    "au_revoir": "Au revoir et bonne recherche ! 🏡",
    "remerciement": "Avec plaisir ! N'hésitez pas si vous avez d'autres questions.",
    "aide": "Je peux chercher des locations ou des biens à vendre, détailler une annonce, et répondre sur les documents, frais, financement et visites.",
    "criteres_recherche": "Critères disponibles : transaction, ville, type de bien, budget maximum et nombre de chambres.",
    "documents_location": "Pour louer : copie de CIN, justificatif de revenus et généralement une caution et une avance.",
    "financement": "Pour un achat, prévoyez les frais de notaire, d'enregistrement et éventuellement les frais d'agence. Les montants sont indicatifs.",
    "visite": "Pour visiter un bien, indiquez-moi le numéro de l'annonce et vos disponibilités.",
    "contact_agence": "📞 Contactez votre agence immobilière pour obtenir les horaires et coordonnées."
}


class Chatbot:

    def __init__(self, threshold=0.55):

        import keras

        self.model = keras.models.load_model(
            ROOT / "models" / "chatbot_model.keras"
        )

        self.word_index, self.max_len = load_tokenizer(
            ROOT / "models" / "tokenizer.pkl"
        )

        self.labels = json.loads(
            (ROOT / "models" / "labels.json").read_text(encoding="utf-8")
        )

        # Chargement du nouveau dataset immobilier
        self.annonces = pd.read_csv(
            ROOT / "data" / "immobilier_dataset.csv",
            encoding="utf-8-sig"
        )

        # Adaptation des colonnes
        self.annonces["id"] = (
            self.annonces["reference"]
            .astype(str)
            .str.extract(r"(\d+)$")[0]
            .astype(int)
        )

        self.annonces["surface"] = self.annonces["surface_m2"]

        # Conversion des données numériques
        for col in ["prix", "chambres", "surface", "salles_de_bain"]:
            self.annonces[col] = pd.to_numeric(
                self.annonces[col], errors="coerce"
            )

        # Nettoyage des textes
        for col in ["ville", "type", "transaction"]:
            self.annonces[col] = (
                self.annonces[col].fillna("").astype(str).str.strip().str.lower()
            )

        self.threshold = threshold

        print(f"Dataset immobilier chargée : {len(self.annonces)} annonces")

    # --------------------------------------------------
    # NLU : compréhension du langage
    # --------------------------------------------------

    def predict_intent(self, text):

        x = texts_to_padded(
            [clean_text(text)],
            self.word_index,
            self.max_len
        )

        p = self.model.predict(x, verbose=0)[0]

        i = int(np.argmax(p))

        return self.labels[i], float(p[i])

    # --------------------------------------------------
    # Extraction des entités
    # --------------------------------------------------

    @staticmethod
    def extract_entities(text):

        t = text.lower()
        norm = clean_text(text)

        ent = {}

        for ville in VILLES:
            if clean_text(ville) in norm:
                ent["ville"] = ville

        for typ in TYPES:
            if typ in norm:
                ent["type"] = typ

        m = re.search(r"(\d+)\s*(?:chambres?|ch\b|pieces?)", t)

        if m:
            ent["chambres"] = int(m.group(1))

        t2 = re.sub(r"(?<=\d)\s(?=\d{3})", "", t)

        for m in re.finditer(
            r"(\d+(?:[.,]\d+)?)\s*(millions?|k)?\s*(dh|mad|dirhams?)?",
            t2
        ):

            val = float(m.group(1).replace(",", "."))
            unit = m.group(2) or ""

            if unit.startswith("million"):
                val *= 1_000_000

            elif unit == "k":
                val *= 1_000

            if m.group(3) or unit or val >= 500:
                ent["budget"] = int(val)

        return ent

    # --------------------------------------------------
    # Recherche dans les annonces
    # --------------------------------------------------

    def search(self, s, n=3):

        df = self.annonces.copy()

        # Achat correspond à vente dans le dataset
        transaction = s.get("transaction")

        if transaction == "achat":
            transaction = "vente"

        df = df[df["transaction"] == transaction]

        for col in ["ville", "type"]:

            if s.get(col):
                valeur = str(s[col]).strip().lower()
                df = df[df[col] == valeur]

        if s.get("budget"):
            df = df[df["prix"] <= s["budget"]]

        if s.get("chambres"):
            df = df[df["chambres"] >= s["chambres"]]

        return df.sort_values("prix").head(n)

    # --------------------------------------------------
    # Formatage des annonces
    # --------------------------------------------------

    @staticmethod
    def fmt(r):

        unite = "dh/mois" if r.transaction == "location" else "dh"

        prix = f"{r.prix:,.0f}".replace(",", " ")

        chambres = (
            str(int(r.chambres))
            if pd.notna(r.chambres) else "Non précisé"
        )

        surface = (
            f"{r.surface:g}"
            if pd.notna(r.surface) else "Non précisée"
        )

        return (
            f"**#{r.id} – {r.titre}**\n"
            f"💰 {prix} {unite} · "
            f"🛏️ {chambres} ch. · "
            f"📐 {surface} m²"
        )

    # --------------------------------------------------
    # Réponse à une recherche
    # --------------------------------------------------

    def _reply_search(self, s):

        res = self.search(s)

        crit = ", ".join(
            f"{k}: {v}"
            for k, v in s.items()
            if k != "transaction" and v
        )

        if res.empty:
            return (
                f"Aucune annonce ne correspond ({crit or 'aucun critère'}). "
                "Essayez d'élargir votre budget ou de changer la ville."
            )

        out = (
            f"J'ai trouvé {len(res)} annonce(s) correspondant "
            f"à votre recherche ({crit or 'sans filtre'}) :\n\n"
        )

        out += "\n\n".join(
            self.fmt(r) for r in res.itertuples()
        )

        return (
            out
            + "\n\nVous pouvez demander « détails annonce 12 » "
            "ou affiner votre recherche."
        )

    # --------------------------------------------------
    # Dialogue
    # --------------------------------------------------

    def respond(self, text, state=None):

        state = dict(state or {})

        intent, conf = self.predict_intent(text)

        ent = self.extract_entities(text)

        info = {
            "intent": intent,
            "confidence": round(conf, 3),
            "entities": ent
        }

        if conf < self.threshold and ent and state.get("transaction"):
            intent = "recherche_" + state["transaction"]

        # Recherche location ou achat
        if intent in ("recherche_location", "recherche_achat"):

            norm = clean_text(text)

            if re.search(r"\b(louer|location|loyer|locations)\b", norm):
                kw = "location"

            elif re.search(
                r"\b(acheter|achat|vendre|vente|acquerir|investir)\b",
                norm
            ):
                kw = "achat"

            else:
                kw = None

            new_tr = (
                kw
                or state.get("transaction")
                or ("location" if intent == "recherche_location" else "achat")
            )

            if state.get("transaction") != new_tr or (kw and "type" in ent):
                state = {"transaction": new_tr}

            state.update(ent)

            if not state.get("ville"):
                return (
                    "Dans quelle ville cherchez-vous ? "
                    "(ex : Tétouan, Tanger, Casablanca...)",
                    state,
                    info
                )

            return self._reply_search(state), state, info

        # Détails d'une annonce
        if intent == "details_annonce":

            nums = re.findall(r"\d+", text)

            row = (
                self.annonces[self.annonces["id"] == int(nums[-1])]
                if nums else pd.DataFrame()
            )

            if row.empty:
                return (
                    "Je n'ai pas trouvé cette annonce. "
                    "Donnez-moi un numéro valide.",
                    state,
                    info
                )

            r = row.iloc[0]

            quartier = (
                r["quartier"]
                if pd.notna(r["quartier"]) else "Non précisé"
            )

            description = (
                r["description"]
                if pd.notna(r["description"]) else ""
            )

            return (
                f"**{r['titre']}**\n\n"
                f"- Référence : {r['reference']}\n"
                f"- Transaction : {r['transaction']}\n"
                f"- Prix : {r['prix']} DH\n"
                f"- Surface : {r['surface']} m²\n"
                f"- Chambres : {r['chambres']}\n"
                f"- Quartier : {quartier}\n\n"
                f"{description}"
            ), state, info

        # Informations sur les prix
        if intent == "info_prix":

            df = self.annonces.copy()

            if ent.get("ville"):
                df = df[
                    df["ville"] == ent["ville"].lower()
                ]

            if ent.get("type"):
                df = df[
                    df["type"] == ent["type"].lower()
                ]

            if df.empty:
                return (
                    "Je n'ai pas assez de données pour cette demande.",
                    state,
                    info
                )

            loc = df[df["transaction"] == "location"]
            ach = df[df["transaction"] == "vente"]

            txt = f"Estimation sur {len(df)} annonces"

            if ent.get("ville"):
                txt += f" à {ent['ville']}"

            txt += " :\n"

            if len(loc):
                moyenne = int(loc["prix"].mean())
                txt += (
                    f"- Loyer moyen : "
                    f"**{moyenne:,} DH/mois**\n".replace(",", " ")
                )

            if len(ach):
                moyenne = int(ach["prix"].mean())
                txt += (
                    f"- Prix d'achat moyen : "
                    f"**{moyenne:,} DH**\n".replace(",", " ")
                )

            return txt, state, info

        # Intent non reconnu
        if conf < self.threshold:

            return (
                "Je n'ai pas bien compris 🤔. "
                "Essayez par exemple : "
                "« Je cherche un appartement à louer à Tétouan ».",
                state,
                info
            )

        return REPONSES.get(intent, REPONSES["aide"]), state, info
