
"""Extraction des critères (règles) et recherche dans les annonces réelles."""

import re
import unicodedata
from pathlib import Path

import pandas as pd


CSV = Path(__file__).resolve().parents[1] / "data" / "immobilier_dataset.csv"

TYPES = {
    "appartement": r"appart\w*",
    "studio": r"studios?",
    "villa": r"villas?",
    "maison": r"maisons?|riads?",
    "terrain": r"terrains?",
}

EQUIP = {
    "parking": r"parking|garage",
    "piscine": r"piscine",
    "terrasse": r"terrasse",
    "ascenseur": r"ascenseur",
    "balcon": r"balcon",
    "climatisation": r"clim\w*",
    "jardin": r"jardin",
    "meuble": r"meubles?|meublee?s?",
    "securite": r"securite|securisee?|gardien\w*",
    "vue_mer": r"vue (sur )?(la )?mer",
}

WORDS = {
    "un": 1,
    "une": 1,
    "deux": 2,
    "trois": 3,
    "quatre": 4,
    "cinq": 5,
}

NUM = r"(\d+|un|une|deux|trois|quatre|cinq)"
AT_LEAST = r"(au moins|minimum|plus de|a partir de)"


def norm(text):
    t = unicodedata.normalize("NFKD", str(text).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[’'\-]", " ", t)


class SearchEngine:

    def __init__(self, path=CSV):
        df = pd.read_csv(path)

        df = df.drop_duplicates(
            ["titre", "description", "prix", "ville", "surface_m2"]
        )

        for c in ("quartier", "equipements", "url"):
            df[c] = df[c].fillna("")

        self.df = df[
            (df.prix > 0) & (df.surface_m2 > 0)
        ].reset_index(drop=True)

        self.villes = {
            norm(v): v for v in self.df.ville.unique()
        }

        self.quartiers = {
            norm(q): q
            for q in self.df.quartier.unique()
            if len(q) >= 4 and q != "Autre secteur"
        }

    def extract(self, message):
        t = norm(message)
        t = re.sub(r"\bma \d+\b", " ", t)
        t = re.sub(r"(?<=\d)[ .](?=\d{3}\b)", "", t)

        c = {}

        # Extraction de la ville et du quartier
        for key, table in (
            ("ville", self.villes),
            ("quartier", self.quartiers),
        ):
            found = [
                v for k, v in table.items()
                if re.search(rf"\b{re.escape(k)}\b", t)
            ]

            if found:
                c[key] = max(found, key=len)

        # Extraction du type de bien
        for name, pat in TYPES.items():
            if re.search(rf"\b({pat})\b", t):
                c["type"] = name
                break

        # Extraction de la transaction
        if re.search(
            r"\b(louer|loue|location|locations|loyer|locataire)\b", t
        ):
            c["transaction"] = "location"

        elif re.search(
            r"\b(achat|achete\w*|acquerir|acquisition|vente|ventes|vendre|proprietaire)\b",
            t,
        ):
            c["transaction"] = "vente"

        # Extraction des équipements
        eq = [
            name
            for name, pat in EQUIP.items()
            if re.search(rf"\b({pat})\b", t)
        ]

        if eq:
            c["equipements"] = eq

        # Surface
        m = re.search(
            r"(\d+)\s*(m2\b|metres?( carres?)?\b)", t
        )

        if m:
            v = int(m[1])
            before = t[:m.start()]

            if re.search(
                r"(moins de|maximum|max|pas plus de)\s*$", before
            ):
                c["surface_max"] = v

            elif "environ" in before:
                c["surface_min"] = v * 0.85
                c["surface_max"] = v * 1.15

            else:
                c["surface_min"] = v

            t = t.replace(m[0], " ")

        # Chambres et salles de bain
        for key, pat in (
            ("chambres", r"chambres?"),
            ("salles_de_bain", r"(salles? de bains?|sdb)"),
        ):
            m = re.search(rf"\b{NUM}\s*{pat}", t)

            if m:
                c[key] = WORDS.get(m[1]) or int(m[1])

                around = t[
                    max(0, m.start() - 20):m.end() + 10
                ]

                c[key + "_min"] = bool(
                    re.search(AT_LEAST, around)
                )

                t = t.replace(m[0], " ")

        # Prix
        m = re.search(
            r"(\d+(?:[.,]\d+)?)\s*(millions?|mille|k\b)?\s*(dh\w*|mad|dirhams?)?",
            t,
        )

        if m:
            unit = m[2] or ""
            v = float(m[1].replace(",", "."))

            if unit.startswith("million"):
                v *= 1_000_000
            elif unit:
                v *= 1000 if unit in ("mille", "k") else 1

            before = t[:m.start()]

            money = (
                bool(unit)
                or bool(m[3])
                or v >= 1000
                or bool(
                    re.search(
                        r"budget|prix|moins de|max|depasser",
                        before,
                    )
                )
            )

            if money:
                low = (
                    bool(re.search(AT_LEAST + r"\s*$", before))
                    and "pas plus" not in before
                )

                c["prix_min" if low else "prix_max"] = v

        # Tri des résultats
        if re.search(r"plus chers?\b", t):
            c["tri"] = "desc"

        elif re.search(r"moins chers?\b|pas cher|abordable", t):
            c["tri"] = "asc"

        return c

    def search(self, c):
        d = self.df.copy()

        # Filtres simples
        for key in ("ville", "quartier", "type", "transaction"):
            if key in c:
                d = d.loc[d[key] == c[key]]

        # Prix et surface
        for key, col in (
            ("prix", "prix"),
            ("surface", "surface_m2"),
        ):
            if key + "_min" in c:
                d = d.loc[d[col] >= c[key + "_min"]]

            if key + "_max" in c:
                d = d.loc[d[col] <= c[key + "_max"]]

        # Chambres et salles de bain
        for col in ("chambres", "salles_de_bain"):
            if col in c:
                if c.get(col + "_min"):
                    d = d.loc[d[col] >= c[col]]
                else:
                    d = d.loc[d[col] == c[col]]

        # Équipements : correction du problème des résultats vides
        for e in c.get("equipements", []):
            mask = (
                d["equipements"]
                .fillna("")
                .str.split("|")
                .apply(lambda items: e in items)
            )

            d = d.loc[mask.astype(bool)]

        # Tri : fonctionne même si aucun résultat n'est trouvé
        return d.sort_values(
            "prix",
            ascending=c.get("tri") != "desc",
        )

    def by_reference(self, ref):
        return self.df[
            self.df.reference == ref.upper()
        ]
