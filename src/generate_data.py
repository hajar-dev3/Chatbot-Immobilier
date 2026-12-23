"""Genere un dataset d'intentions (data/dataset.csv) et un catalogue d'annonces (data/annonces.csv).

Dataset synthetique de depart : a remplacer / enrichir avec un dataset Hugging Face
(ex: dataset d'intents FR) et a documenter dans le rapport.
"""
import random
from pathlib import Path
import pandas as pd

random.seed(42)
DATA = Path(__file__).resolve().parent.parent / "data"

VILLES = {
    "Tétouan": ["Martil", "Centre", "Wilaya", "Mhannech"],
    "Tanger": ["Malabata", "Centre", "Iberia", "Achakar"],
    "Casablanca": ["Maarif", "Ain Diab", "Oasis", "Gauthier"],
    "Rabat": ["Agdal", "Hassan", "Souissi", "Hay Riad"],
    "Marrakech": ["Gueliz", "Hivernage", "Palmeraie", "Medina"],
    "Fès": ["Ville Nouvelle", "Medina", "Atlas", "Narjiss"],
    "Meknès": ["Hamria", "Marjane", "Centre", "Wislane"],
    "Agadir": ["Founty", "Talborjt", "Centre", "Sonaba"],
}
TYPES = ["appartement", "villa", "studio", "maison", "riad"]

# ---------------------------------------------------------------- annonces
def make_annonces(n=400):
    rows = []
    for i in range(1, n + 1):
        ville = random.choice(list(VILLES))
        typ = random.choice(TYPES)
        transaction = random.choice(["location", "achat"])
        surface = {"studio": random.randint(25, 45), "appartement": random.randint(50, 140),
                   "maison": random.randint(80, 200), "villa": random.randint(150, 450),
                   "riad": random.randint(100, 300)}[typ]
        chambres = 1 if typ == "studio" else max(1, min(6, surface // 35 + random.randint(0, 1)))
        m2 = random.randint(8000, 22000) if ville in ("Casablanca", "Rabat", "Marrakech") else random.randint(5000, 13000)
        prix = int(round(surface * m2, -4)) if transaction == "achat" else int(round(surface * m2 / 220, -2))
        quartier = random.choice(VILLES[ville])
        rows.append(dict(id=i, titre=f"{typ.capitalize()} {surface} m² à {ville} - {quartier}",
                         transaction=transaction, type=typ, ville=ville, quartier=quartier,
                         surface=surface, chambres=chambres, prix=prix,
                         description=f"Beau {typ} de {surface} m² avec {chambres} chambre(s) au quartier {quartier}."))
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- intentions
T = {
 "salutation": ["bonjour", "salut", "bonsoir", "salam", "coucou", "hello", "hey", "bonjour je voudrais de l'aide",
                "salut chatbot", "salam alaykoum", "bonjour est-ce que quelqu'un peut m'aider"],
 "au_revoir": ["au revoir", "a bientot", "bye", "a la prochaine", "merci et au revoir", "ciao", "bonne journee",
               "je dois partir a bientot", "salam a bientot"],
 "remerciement": ["merci", "merci beaucoup", "super merci", "thanks", "parfait merci", "c'est gentil merci",
                  "merci pour votre aide", "shukran", "genial merci", "tres utile merci"],
 "aide": ["que peux-tu faire", "aide moi", "comment ca marche", "tu peux m'aider", "que sais-tu faire",
          "quelles sont tes fonctionnalites", "comment utiliser ce chatbot", "j'ai besoin d'aide", "explique moi ton role"],
 "recherche_location": [
   "je cherche un {type} a louer a {ville}", "location {type} {ville}", "je veux louer un {type} a {ville}",
   "je cherche une location a {ville} budget {loyer} dh", "{type} a louer {ville} moins de {loyer} dh par mois",
   "je cherche un {type} de {ch} chambres en location a {ville}", "y a-t-il des {type}s a louer a {ville}",
   "je voudrais louer un {type} pas cher", "besoin d'une location de {ch} chambres", "je veux une location",
   "montre moi les locations disponibles a {ville}", "{type} en location {ch} chambres {ville} {loyer} dh",
   "cherche location {type} budget {loyer} mad", "je souhaite louer un logement a {ville}", "location pas chere a {ville}",
 ],
 "recherche_achat": [
   "je veux acheter un {type} a {ville}", "achat {type} {ville}", "je cherche un {type} a vendre a {ville}",
   "je cherche a acheter un {type} avec un budget de {prix} dh", "{type} a vendre {ville} maximum {prix} dh",
   "je veux acheter un {type} de {ch} chambres a {ville}", "quels {type}s sont en vente a {ville}",
   "je souhaite acquérir un {type}", "montre moi les biens a vendre a {ville}", "vente {type} {ville} {prix} dh",
   "je veux investir dans l'immobilier a {ville}", "achat {type} {ch} chambres budget {prix} mad", "je veux acheter un logement",
 ],
 "info_prix": [
   "quel est le prix moyen d'un {type} a {ville}", "combien coute un {type} a {ville}", "prix du metre carre a {ville}",
   "quel est le prix du m2 a {ville}", "combien coute la location d'un {type} a {ville}", "les prix sont-ils eleves a {ville}",
   "prix moyen des loyers a {ville}", "est-ce que l'immobilier est cher a {ville}", "quel est le loyer moyen a {ville}",
 ],
 "criteres_recherche": [
   "quels criteres puis-je utiliser pour la recherche", "comment filtrer les annonces", "quelles sont les options de recherche",
   "puis-je chercher par budget", "comment affiner ma recherche", "quels filtres sont disponibles",
   "sur quels criteres puis-je rechercher un logement", "est-ce que je peux filtrer par nombre de chambres",
   "peut-on chercher par quartier", "quels sont les criteres de recherche",
 ],
 "details_annonce": [
   "donne moi plus de details sur l'annonce {id}", "details annonce numero {id}", "montre l'annonce {id}",
   "je veux voir l'annonce {id}", "informations sur l'annonce {id}", "parle moi de l'annonce numero {id}",
   "annonce {id} details", "peux-tu me decrire l'annonce {id}",
 ],
 "documents_location": [
   "quels documents faut-il pour louer", "dossier de location", "combien de mois de caution", "quels papiers pour louer un appartement",
   "que faut-il fournir pour une location", "documents necessaires pour louer", "comment constituer un dossier de location",
   "faut-il un garant pour louer", "combien de mois de depot de garantie",
 ],
 "financement": [
   "comment obtenir un credit immobilier", "quels sont les frais de notaire", "frais d'agence immobiliere", "comment financer mon achat",
   "quelles sont les conditions du pret immobilier", "combien de frais en plus du prix d'achat", "puis-je avoir un credit pour acheter",
   "quel apport faut-il pour acheter", "taux du credit immobilier", "frais d'enregistrement achat immobilier",
 ],
 "visite": [
   "je veux visiter un bien", "comment prendre rendez-vous pour une visite", "peut-on visiter ce weekend", "organiser une visite",
   "je voudrais visiter l'appartement", "puis-je voir le logement sur place", "reserver une visite", "quand puis-je visiter",
 ],
 "contact_agence": [
   "comment contacter l'agence", "numero de telephone de l'agence", "horaires de l'agence", "ou se trouve votre agence",
   "adresse de l'agence", "je veux parler a un agent", "email de l'agence", "comment joindre un conseiller",
 ],
}

def fill(tpl):
    ville = random.choice(list(VILLES))
    return tpl.format(
        type=random.choice(TYPES), ville=ville, ch=random.randint(1, 5), id=random.randint(1, 400),
        loyer=random.choice([2000, 3000, "3 500", 4000, 5000, 6000, 8000]),
        prix=random.choice(["500000", "800 000", "1000000", "1500000", "2000000", "800k", "1.5 million"]),
    )

PRE = ["", "", "svp ", "s'il vous plait ", "dis moi ", "bonjour ", "salut ", "excusez moi ", "j'aimerais savoir "]
SUF = ["", "", " svp", " s'il vous plait", " merci", " ?"]


def make_dataset(per_template=14):
    rows = set()
    for intent, tpls in T.items():
        for tpl in tpls:
            if "{" in tpl:
                for _ in range(per_template):
                    rows.add((fill(tpl).lower(), intent))
            else:
                rows.add((tpl.lower(), intent))
                if intent not in ("salutation", "au_revoir", "remerciement"):
                    for _ in range(10):
                        rows.add(((random.choice(PRE) + tpl + random.choice(SUF)).lower(), intent))
                else:
                    for suf in ("", " !", " svp", " tout le monde", " chatbot"):
                        rows.add((tpl.lower() + suf, intent))
    df = pd.DataFrame(sorted(rows), columns=["text", "intent"]).sample(frac=1, random_state=42)
    return df.reset_index(drop=True)

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    ds = make_dataset(); an = make_annonces()
    ds.to_csv(DATA / "dataset.csv", index=False); an.to_csv(DATA / "annonces.csv", index=False)
    print(ds.intent.value_counts()); print(len(ds), "phrases |", len(an), "annonces")
