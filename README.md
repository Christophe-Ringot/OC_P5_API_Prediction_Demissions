---
title: OC P5 Deploy
emoji: 🚀
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8000
pinned: false
---

# API de prédiction des démissions : déployer un modèle de machine learning

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.120-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-2.12-E92063?logo=pydantic&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-14-4169E1?logo=postgresql&logoColor=white)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-2.0-D71F00?logo=sqlalchemy&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-137_tests-0A9EDC?logo=pytest&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI%2FCD-2088FF?logo=githubactions&logoColor=white)
![Sphinx](https://img.shields.io/badge/Sphinx-documentation-000000?logo=sphinx&logoColor=white)

API REST qui **met à disposition un modèle prédisant le risque de démission d'un
employé**. Le projet fait passer un modèle du notebook à un service utilisable :
API documentée, base PostgreSQL qui garde la trace des prédictions, conteneurs
Docker, tests automatisés et déploiement continu.

> Projet 5 de la formation **AI Engineer** d'OpenClassrooms.
> Le scénario (entreprise Futurisys) est pédagogique. Le modèle est un Random
> Forest issu du projet 4 :
> [analyse de l'attrition](https://github.com/Christophe-Ringot/OC_P4_Analyse_Attrition).

## Sommaire

- [Contexte](#contexte)
- [Ce que fait l'API](#ce-que-fait-lapi)
- [Architecture](#architecture)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Tests](#tests)
- [CI/CD et déploiement](#cicd-et-déploiement)
- [Sécurité](#sécurité)
- [Limites](#limites)
- [Pistes d'amélioration](#pistes-damélioration)

## Contexte

Futurisys veut rendre ses modèles de machine learning opérationnels et accessibles
par une API. La mission consiste à livrer un POC complet, dans les règles de l'art
de l'ingénierie logicielle :

| Attendu                          | Réponse apportée                                              |
| -------------------------------- | ------------------------------------------------------------- |
| API exposant le modèle           | FastAPI, entrées validées par Pydantic, documentation Swagger |
| Base de données et traçabilité   | PostgreSQL et SQLAlchemy, chaque prédiction est enregistrée   |
| Tests unitaires et fonctionnels  | 137 tests Pytest, couverture minimale de 75 % exigée          |
| Intégration et déploiement continus | GitHub Actions, puis Hugging Face Spaces                   |
| Documentation                    | Swagger, ReDoc et documentation technique Sphinx              |

## Ce que fait l'API

| Méthode  | Route               | Rôle                                                          |
| -------- | ------------------- | ------------------------------------------------------------- |
| `POST`   | `/predict_one`      | prédire le risque d'un employé décrit dans la requête         |
| `POST`   | `/predict`          | prédire le risque de tous les employés présents en base       |
| `GET`    | `/predictions`      | lister les prédictions enregistrées (`skip`, `limit`)         |
| `GET`    | `/predictions/{id}` | consulter une prédiction                                      |
| `DELETE` | `/predictions/{id}` | supprimer une prédiction                                      |
| `GET`    | `/health`           | vérifier que le modèle est chargé                             |
| `GET`    | `/`                 | redirection vers la documentation Swagger                     |

Chaque prédiction renvoie la décision, la probabilité de départ et un niveau de
risque : `HIGH` au-dessus de 0,50, `LOW` sinon.

## Architecture

```mermaid
flowchart LR
    C[Client] -->|JSON| A[API FastAPI<br/>validation Pydantic]
    A --> P[Préparation<br/>des variables]
    P --> M[Pipeline scikit-learn<br/>Random Forest]
    M --> A
    A -->|prédictions| D[(PostgreSQL<br/>ou SQLite)]
    D -->|données employés| P
    G[GitHub Actions] -->|tests, puis déploiement| H[Hugging Face Spaces<br/>Docker]
```

- **Un seul fichier pour le modèle** : prétraitement et Random Forest sont réunis
  dans un pipeline scikit-learn, stocké avec Git LFS. Les variables dérivées sont
  recalculées par l'API comme à l'entraînement.
- **Deux bases possibles, choisies automatiquement** : PostgreSQL si elle est
  configurée, SQLite sinon et sur Hugging Face Spaces.
- **Base prête au démarrage** : les tables sont créées et les trois fichiers CSV
  (1 470 employés) chargés à chaque lancement.

### Modèle de données

![Schéma de la base de données](assets/img/diagramme.png)

Les trois tables `extrait_*` contiennent les données RH d'origine. La table
`predictions` garde l'employé, la décision, les probabilités et la date.

## Structure du projet

```
.
├── app/
│   ├── main.py                 # API : routes, schéma d'entrée, chargement du modèle
│   ├── database.py             # connexion PostgreSQL ou SQLite
│   ├── models.py               # table des prédictions (SQLAlchemy)
│   ├── init_db.py              # création des tables et chargement des CSV
│   ├── model/
│   │   └── full_pipeline.joblib    # modèle entraîné (Git LFS)
│   └── utils/
│       └── preprocessing.py    # préparation des données, variables dérivées
├── data/                       # fichiers CSV et script de création de la base
├── tests/                      # tests unitaires et fonctionnels
├── docs/source/                # documentation technique Sphinx
├── assets/img/                 # schéma de la base de données
├── .github/workflows/ci.yml    # tests et déploiement
├── docker-compose.yml          # PostgreSQL, API et pgAdmin
├── Dockerfile                  # image de l'API
└── requirements.txt            # dépendances figées
```

## Installation

> Projet réalisé en novembre 2025, présenté tel quel. La démonstration hébergée sur
> Hugging Face Spaces n'est plus en ligne : l'API se lance en local.

### Prérequis

| Outil                                                             | Version | Utilité                           |
| ----------------------------------------------------------------- | ------- | --------------------------------- |
| [Git](https://git-scm.com/) et [Git LFS](https://git-lfs.com/)    | récent  | récupérer le code et le modèle    |
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | récent  | lancer l'API avec PostgreSQL      |
| [Python](https://www.python.org/downloads/)                       | 3.12    | seulement pour l'option sans Docker |

### 1. Cloner le dépôt

```bash
git lfs install
git clone https://github.com/Christophe-Ringot/OC_P5_API_Prediction_Demissions.git
cd OC_P5_API_Prediction_Demissions
```

### 2. Option A : avec Docker et PostgreSQL

Créer un fichier `.env` à la racine, avec ses propres valeurs :

```env
POSTGRES_USER=turnover_user
POSTGRES_PASSWORD=mot_de_passe_a_choisir
DB_HOST=localhost
DB_PORT=5432
DB_NAME=turnover_db
PGADMIN_DEFAULT_EMAIL=admin@example.com
PGADMIN_DEFAULT_PASSWORD=mot_de_passe_a_choisir
```

Puis démarrer les trois services :

```bash
docker compose up -d --build
```

| Service    | Adresse                      |
| ---------- | ---------------------------- |
| API        | <http://localhost:8000/docs> |
| pgAdmin    | <http://localhost:8080>      |
| PostgreSQL | `localhost:5432`             |

### 2. Option B : sans Docker, avec SQLite

Sans fichier `.env`, l'API crée une base SQLite locale.

Windows (PowerShell) :

```powershell
py -3.12 -m venv env
env\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Linux / macOS :

```bash
python3.12 -m venv env
source env/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Utilisation

Le plus simple est de tester les routes depuis Swagger
(<http://localhost:8000/docs>). Exemple en ligne de commande :

```bash
curl -X POST http://localhost:8000/predict_one \
  -H "Content-Type: application/json" \
  -d '{
    "employee_id": 123,
    "age": 28,
    "genre": "F",
    "statut_marital": "Célibataire",
    "departement": "Consulting",
    "poste": "Consultant",
    "domaine_etude": "Infra & Cloud",
    "frequence_deplacement": "Frequent",
    "revenu_mensuel": 2800,
    "annees_experience_totale": 3,
    "annees_dans_l_entreprise": 1,
    "heure_supplementaires": 1
  }'
```

Format de la réponse (valeurs données à titre d'illustration) :

```json
{
  "success": true,
  "prediction_id": 42,
  "prediction": {
    "will_leave": true,
    "probability": 0.612,
    "risk_level": "HIGH"
  }
}
```

Les champs absents prennent une valeur par défaut. Pour les champs textuels, mieux
vaut **toujours les renseigner avec les libellés français des données** : les valeurs
par défaut sont en anglais et le modèle ne les connaît pas.

| Code  | Signification                                        |
| ----- | ---------------------------------------------------- |
| `200` | requête traitée                                      |
| `404` | prédiction introuvable ou aucune donnée à traiter    |
| `422` | données d'entrée invalides (Pydantic)                |
| `500` | erreur pendant le traitement                         |
| `503` | modèle non chargé                                    |

### Documentation technique

Les sources Sphinx détaillent l'installation, les routes, les schémas et les
erreurs. Pour générer la version HTML :

```bash
pip install sphinx sphinx-rtd-theme
sphinx-build -b html docs/source docs/build
```

Ouvrir ensuite `docs/build/index.html`.

## Tests

Les tests utilisent PostgreSQL : le fichier `.env` doit être présent et la base
démarrée (`docker compose up -d db`).

```bash
python data/create_db.py
pytest tests/ -v --cov=app --cov-report=html --cov-fail-under=75
```

Ils couvrent les routes, la validation des entrées, la préparation des données, la
base et les scénarios d'erreur. Le rapport de couverture est écrit dans
`htmlcov/index.html`.

Attention : les tests suppriment la table `predictions` de la base configurée. Ne
pas les lancer sur une base à conserver.

## CI/CD et déploiement

À chaque push sur `main`, le workflow
[`ci.yml`](.github/workflows/ci.yml) enchaîne deux étapes :

1. **Tests** : démarrage d'un PostgreSQL temporaire, création de la base, exécution
   des tests et publication du rapport de couverture. Moins de 75 % de couverture
   fait échouer l'étape.
2. **Déploiement** : seulement si les tests passent, envoi du code vers Hugging Face
   Spaces, qui construit l'image Docker. L'API y utilise SQLite.

Secrets à définir dans GitHub (Settings > Secrets and variables > Actions) :
`POSTGRES_USER`, `POSTGRES_PASSWORD`, `DB_HOST`, `DB_PORT`, `DB_NAME` et `HF_TOKEN`.

Le développement s'est fait sur des branches dédiées : `Feature/Api`,
`Feature/Database`, `Feature/Docker` et `Feature/test`.

## Sécurité

- **En place** : identifiants hors du code (`.env` ignoré par git, secrets GitHub),
  validation des types en entrée, requêtes passant par l'ORM pour les prédictions.
- **À ajouter avant toute mise en production** : l'API n'a **pas
  d'authentification**. Il faudrait au minimum une clé d'API ou OAuth2, une limite
  de débit, HTTPS et des messages d'erreur moins détaillés.

## Limites

- **POC** : les données RH sont rechargées à chaque démarrage et l'API ne permet pas
  de les modifier.
- **Traçabilité partielle** : le résultat de chaque prédiction est enregistré, mais
  pas les données envoyées à `/predict_one`.
- **Validation des entrées limitée aux types** : un âge négatif ou un poste inconnu
  sont acceptés.
- **Tests peu exigeants sur le modèle** : beaucoup acceptent aussi une réponse `503`,
  et la CI ne télécharge pas le fichier du modèle (Git LFS) pour l'étape de test.
- **Usage sensible** : le modèle exploite l'âge, le genre et la situation familiale.
  Un usage réel demanderait une analyse des biais, un cadre RGPD et une décision
  toujours humaine.

## Pistes d'amélioration

- Ajouter l'authentification et la limite de débit.
- Contraindre les entrées : bornes numériques et listes de valeurs autorisées.
- Enregistrer les données d'entrée et la version du modèle avec chaque prédiction.
- Tester le vrai modèle dans la CI, avec des cas de référence.
- Suivre la dérive des données et les performances dans le temps.

## Auteur

**Christophe Ringot** : [GitHub](https://github.com/Christophe-Ringot) ·
[Hugging Face](https://huggingface.co/christophe-ringot)
