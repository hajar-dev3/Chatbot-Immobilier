# 🏡 Chatbot Immobilier (BiLSTM + Streamlit)

Chatbot d'information immobilière : annonces, locations, achats et critères de recherche.

## Principe
1. **NLU (Deep Learning)** : un modèle **BiLSTM** (Keras) classe chaque message en une *intention*
   (recherche_location, recherche_achat, info_prix, documents_location, financement, visite, ...).
2. **Extraction d'entités** : ville, type de bien, budget, nombre de chambres (regex + dictionnaires).
3. **Recherche** dans `data/annonces.csv` selon les critères, avec mémoire de la conversation (slots).

## Structure
```
app.py                  # interface Streamlit
data/dataset.csv        # phrases + intention (entraînement)
data/annonces.csv       # catalogue d'annonces
data/processed_dataset.csv
models/                 # chatbot_model.keras, tokenizer.pkl, labels.json, metrics.json
notebooks/              # exploration, preprocessing, training
src/                    # preprocessing, model, evaluation, train, chatbot, generate_data
```

## Lancer
```bash
pip install -r requirements.txt
python -m src.generate_data   # (optionnel) regenere les donnees
python -m src.train           # entraine + evalue + sauvegarde le modele
streamlit run app.py
```

## Déploiement
Pousser sur GitHub (avec `models/`) puis déployer sur **Streamlit Community Cloud** (fichier principal : `app.py`).

## À faire (TODO)
- Remplacer/enrichir `dataset.csv` par un dataset Hugging Face réel et citer la source.
- Remplacer `annonces.csv` par de vraies annonces (scraping / dataset Kaggle).
- Ajouter des phrases en darija/anglais, tester un Transformer et comparer avec le BiLSTM.
- Rapport PDF, PowerPoint, lien GitHub, lien Streamlit.
