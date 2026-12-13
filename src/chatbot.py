"""Chatbot : classification d'intention (BiLSTM) + extraction d'entites + recherche dans les annonces."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from src.preprocessing import clean_text, texts_to_padded, load_tokenizer

ROOT = Path(__file__).resolve().parent.parent
VILLES = ["Tétouan", "Tanger", "Casablanca", "Rabat", "Marrakech", "Fès", "Meknès", "Agadir"]
TYPES = ["appartement", "villa", "studio", "maison", "riad"]

REPONSES = {
    "salutation": "Bonjour ! 👋 Je suis votre assistant immobilier. Je peux vous aider à trouver une location ou un bien à acheter.",
    "au_revoir": "Au revoir et bonne recherche ! 🏡",
    "remerciement": "Avec plaisir ! N'hésitez pas si vous avez d'autres questions.",
    "aide": "Je peux : chercher des locations ou des biens à vendre (ville, type, budget, chambres), détailler une annonce "
            "(ex : « détails annonce 12 »), et répondre sur les documents, frais, financement et visites.",
    "criteres_recherche": "Critères disponibles : **transaction** (location/achat), **ville**, **type de bien** (appartement, villa, studio, maison, riad), "
                          "**budget maximum**, **nombre de chambres**. Exemple : « Je cherche un appartement de 2 chambres à louer à Tétouan, 4000 dh ».",
    "documents_location": "Pour louer : copie de CIN, justificatif de revenus (attestation de travail / bulletins de paie), "
                          "et en général 2 mois de caution + 1 mois d'avance. Un garant peut être demandé.",
    "financement": "Pour un achat, prévoyez environ 4 % de frais d'enregistrement/conservation + honoraires du notaire, et ~2,5 % de frais d'agence. "
                   "Un crédit bancaire exige souvent un apport de 20 %. (Informations indicatives.)",
    "visite": "Pour visiter un bien, indiquez-moi le numéro de l'annonce et vos disponibilités, et contactez l'agence pour fixer le rendez-vous.",
    "contact_agence": "📞 Agence : +212 5XX-XXXXXX · ✉️ contact@agence-immo.ma · Lun-Sam 9h-18h. (À personnaliser.)",
}


class Chatbot:
    def __init__(self, threshold=0.55):
        import keras
        self.model = keras.models.load_model(ROOT / "models" / "chatbot_model.keras")
        self.word_index, self.max_len = load_tokenizer(ROOT / "models" / "tokenizer.pkl")
        self.labels = json.loads((ROOT / "models" / "labels.json").read_text())
        self.annonces = pd.read_csv(ROOT / "data" / "annonces.csv")
        self.threshold = threshold

    # ------------------------------------------------------------ NLU
    def predict_intent(self, text):
        x = texts_to_padded([clean_text(text)], self.word_index, self.max_len)
        p = self.model.predict(x, verbose=0)[0]
        i = int(np.argmax(p))
        return self.labels[i], float(p[i])

    @staticmethod
    def extract_entities(text):
        t = text.lower()
        norm = clean_text(text)
        ent = {}
        for v in VILLES:
            if clean_text(v) in norm:
                ent["ville"] = v
        for ty in TYPES:
            if ty in norm:
                ent["type"] = ty
        m = re.search(r"(\d+)\s*(?:chambres?|ch\b|pieces?)", t)
        if m:
            ent["chambres"] = int(m.group(1))
        t2 = re.sub(r"(?<=\d)\s(?=\d{3})", "", t)  # "800 000" -> "800000"
        for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*(millions?|k)?\s*(dh|mad|dirhams?)?", t2):
            val = float(m.group(1).replace(",", "."))
            unit = m.group(2) or ""
            if unit.startswith("million"):
                val *= 1_000_000
            elif unit == "k":
                val *= 1_000
            if m.group(3) or unit or val >= 500:
                ent["budget"] = int(val)
        return ent

    # ------------------------------------------------------------ recherche
    def search(self, s, n=3):
        df = self.annonces
        df = df[df.transaction == s["transaction"]]
        for col in ("ville", "type"):
            if s.get(col):
                df = df[df[col] == s[col]]
        if s.get("budget"):
            df = df[df.prix <= s["budget"]]
        if s.get("chambres"):
            df = df[df.chambres >= s["chambres"]]
        return df.sort_values("prix").head(n)

    @staticmethod
    def fmt(r):
        unite = "dh/mois" if r.transaction == "location" else "dh"
        return (f"**#{r.id} – {r.titre}**  \n💰 {r.prix:,} {unite} · 🛏️ {r.chambres} ch. · 📐 {r.surface} m²".replace(",", " "))

    def _reply_search(self, s):
        res = self.search(s)
        crit = ", ".join(f"{k}: {v}" for k, v in s.items() if k != "transaction" and v)
        if res.empty:
            return f"Aucune annonce ne correspond ({crit or 'aucun critère'}). Essayez d'élargir votre budget ou la ville."
        out = f"J'ai trouvé {len(res)} annonce(s) correspondant à votre recherche ({crit or 'sans filtre'}) :\n\n"
        out += "\n\n".join(self.fmt(r) for r in res.itertuples())
        return out + "\n\nVous pouvez demander « détails annonce <numéro> » ou affiner (budget, chambres...)."

    # ------------------------------------------------------------ dialogue
    def respond(self, text, state=None):
        state = dict(state or {})
        intent, conf = self.predict_intent(text)
        ent = self.extract_entities(text)
        info = {"intent": intent, "confidence": round(conf, 3), "entities": ent}

        # Suivi de recherche (ex : "a Tanger", "budget 3000") quand le modele n'est pas sur de lui
        if conf < self.threshold and ent and state.get("transaction"):
            intent = "recherche_" + state["transaction"]

        if intent in ("recherche_location", "recherche_achat"):
            norm = clean_text(text)
            if re.search(r"\b(louer|location|loyer|locations)\b", norm):
                kw = "location"
            elif re.search(r"\b(acheter|achat|vendre|vente|acquerir|investir)\b", norm):
                kw = "achat"
            else:
                kw = None
            new_tr = kw or state.get("transaction") or ("location" if intent == "recherche_location" else "achat")
            if state.get("transaction") != new_tr or (kw and "type" in ent):
                state = {"transaction": new_tr}          # nouvelle recherche
            state.update(ent)
            if not state.get("ville"):
                return "Dans quelle ville cherchez-vous ? (ex : Tétouan, Tanger, Casablanca...)", state, info
            return self._reply_search(state), state, info

        if intent == "details_annonce":
            nums = re.findall(r"\d+", text)
            row = self.annonces[self.annonces.id == int(nums[-1])] if nums else pd.DataFrame()
            if row.empty:
                return "Je n'ai pas trouvé cette annonce. Donnez-moi un numéro valide (1 à 400).", state, info
            r = row.iloc[0]
            return (f"**{r.titre}**\n\n- Transaction : {r.transaction}\n- Prix : {r.prix} dh\n- Surface : {r.surface} m²\n"
                    f"- Chambres : {r.chambres}\n- Quartier : {r.quartier}\n\n{r.description}"), state, info

        if intent == "info_prix":
            df = self.annonces
            if ent.get("ville"):
                df = df[df.ville == ent["ville"]]
            if ent.get("type"):
                df = df[df.type == ent["type"]]
            loc, ach = df[df.transaction == "location"], df[df.transaction == "achat"]
            if df.empty:
                return "Je n'ai pas assez de données pour cette demande.", state, info
            txt = f"Estimation sur {len(df)} annonces"
            if ent.get("ville"):
                txt += f" à {ent['ville']}"
            txt += " :\n"
            if len(loc):
                txt += f"- Loyer moyen : **{int(loc.prix.mean()):,} dh/mois**\n".replace(",", " ")
            if len(ach):
                txt += f"- Prix d'achat moyen : **{int(ach.prix.mean()):,} dh**\n".replace(",", " ")
            return txt, state, info

        if conf < self.threshold:
            return "Je n'ai pas bien compris 🤔. Essayez par exemple : « Je cherche un appartement à louer à Tétouan ».", state, info
        return REPONSES.get(intent, REPONSES["aide"]), state, info
