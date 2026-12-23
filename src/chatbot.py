"""Conversation : intention (BiLSTM) + critères + recherche + réponse."""
import re
from src.model_loader import IntentClassifier
from src.search_engine import SearchEngine, norm

HELP = ("Indiquez une ville, un type de bien, louer ou acheter, un budget, une surface, "
        "des chambres ou des équipements. Exemple : « appartement à louer à Tanger "
        "à moins de 6000 DH ». Écrivez « nouvelle recherche » pour repartir de zéro.")
ORDINALS = {"premier": 0, "premiere": 0, "deuxieme": 1, "second": 1, "seconde": 1,
            "troisieme": 2, "quatrieme": 3, "cinquieme": 4}
NAMES = {"ville": "ville", "quartier": "quartier", "type": "type", "transaction": "transaction",
         "prix_min": "prix min (MAD)", "prix_max": "prix max (MAD)",
         "surface_min": "surface min (m²)", "surface_max": "surface max (m²)",
         "chambres": "chambres", "salles_de_bain": "salles de bain", "equipements": "équipements"}


def describe(c):
    def fmt(v):
        if isinstance(v, list):
            return ", ".join(v)
        return f"{v:,.0f}".replace(",", " ") if isinstance(v, (int, float)) else v
    return " ; ".join(f"{NAMES[k]} : {fmt(v)}" for k, v in c.items() if k in NAMES)


class Chatbot:
    def __init__(self, classifier=None, engine=None):
        self.classifier = classifier or IntentClassifier()
        self.engine = engine or SearchEngine()

    def reply(self, message, context=None, limit=5):
        """Retourne un dictionnaire : text, results, intent, confidence, context."""
        context = dict(context or {})
        intent, conf = self.classifier.predict(message)

        def out(text, results=None):
            return {"text": text, "results": results, "intent": intent,
                    "confidence": conf, "context": context}

        t = norm(message).strip()
        if "nouvelle recherche" in t:
            context.clear()
            return out("Recherche réinitialisée. Que cherchez-vous ?")

        ref = re.search(r"ma[\s\-]?(\d{5})", message, re.I)
        if ref:
            found = self.engine.by_reference("MA-" + ref[1])
            return out("Voici l'annonce demandée.", found) if len(found) else out("Référence introuvable.")
        for word, i in ORDINALS.items():
            if re.search(rf"\b{word}\b", t):
                refs = context.get("refs", [])
                if i < len(refs):
                    return out("Voici le détail de cette annonce.", self.engine.by_reference(refs[i]))
                return out("Je n'ai pas cette annonce dans la dernière liste.")

        crit = self.engine.extract(message)
        follow_up = re.match(r"(et|avec|plutot|seulement|aussi|meme)\b", t)
        if not follow_up and intent in ("hors_sujet", "details_annonce", "inconnu") and not set(crit) - {"ville", "quartier"}:
            return out("Je réponds uniquement aux questions immobilières. " + HELP)
        if follow_up and context.get("criteria"):
            crit = {**context["criteria"], **crit}
        if "transaction" not in crit and intent in ("recherche_location", "recherche_vente"):
            crit["transaction"] = intent.split("_")[1]
        if not crit:
            if intent == "salutation":
                return out("Bonjour ! Je suis ImmoBot. " + HELP)
            if intent == "aide":
                return out(HELP)
            if intent in ("inconnu", "hors_sujet"):
                return out("Je n'ai pas bien compris. " + HELP)
            return out("Pouvez-vous préciser au moins un critère ? " + HELP)

        context["criteria"] = crit
        results = self.engine.search(crit)
        context["refs"] = results.reference.head(limit).tolist()
        summary = describe(crit) or "tri par prix"
        if results.empty:
            return out(f"Aucune annonce trouvée ({summary}). Essayez d'élargir un critère.")
        return out(f"{len(results)} annonce(s) trouvée(s) ({summary}). "
                   f"En voici {min(limit, len(results))}.", results.head(limit))
      