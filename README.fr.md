# Serveur Piiranha - Service de détection et masquage de PII

![Logo PII-Ranha](logo.png)

Un service basé sur FastAPI pour détecter et masquer les informations personnelles (PII) dans du texte en utilisant le modèle PII-Ranha.

## Fonctionnalités

- Détection de PII : Vérifie si un texte contient des informations personnelles
- Masquage de PII : Masque les PII détectées avec un marquage agrégé ou détaillé
- Analyse de PII : Donne la position et le type des PII de plusieurs textes
- Vérification de santé : Vérifie l'état du service
- Découpage en tokens : Gère les longs textes en les divisant en segments de 256 tokens

## Images Docker

```bash
  docker run -p 8000:8000 ghcr.io/burgonet-eu/piiserver
```

Cette image n'utilise que le processeur. Avec un GPU NVIDIA, utilisez celle qui contient ses bibliothèques, plus lourde de 4 Go :

```bash
  docker run --gpus all -p 8000:8000 ghcr.io/burgonet-eu/piiserver:latest-gpu
```

Pour les construire : `docker build .`, ou `docker build --build-arg TORCH=gpu .`

## Limites

La détection est statistique et **laisse passer des PII**. Lors d'un petit essai avec des phrases courtes en anglais et en français, le modèle par défaut n'a masqué que 7 noms complets sur 40. Ne comptez pas sur elle seule pour empêcher la sortie de données personnelles.

Les adresses e-mail sont aussi reconnues par leur format, quoi que trouve le modèle. Cela comprend ce qui y ressemble, comme `git@github.com`.

## Exemples

```bash
% curl -X POST "http://localhost:8000/check-pii" -i  \
-H "Content-Type: application/json" \
-d '{"text":"Votre texte ici, je m'appelle Jean-Claude Dusse"}'
HTTP/1.1 400 Bad Request
date: Thu, 16 Jan 2025 11:40:49 GMT
server: uvicorn
content-length: 34
content-type: application/json

{"detail":"PII detected in input"}
```
```bash
% curl -X POST "http://localhost:8001/check-pii" -i \
-H "Content-Type: application/json" \
-d '{"text":"Votre texte ici, Lorem ipsum dolor sit amet, consectetur adipiscing elit"}'
HTTP/1.1 200 OK
date: Thu, 16 Jan 2025 11:40:07 GMT
server: uvicorn
content-length: 43
content-type: application/json

{"status":"OK","message":"No PII detected"}
```

## Points d'accès API

### Analyser
`POST /analyze`
- Corps de la requête : `{"texts": ["premier texte", "second texte"], "labels": ["GIVENNAME", "EMAIL"]}` (`labels` est optionnel, voir [ci-dessous](#filtrer-par-type))
- Retourne : les PII de chaque texte, dans le même ordre

```bash
% curl -X POST "http://localhost:8000/analyze" \
-H "Content-Type: application/json" \
-d '{"texts":["Été 👋 jean.dupont@gmail.com", "Lorem ipsum"]}'
{"results":[{"spans":[{"start":6,"end":27,"label":"EMAIL"}]},{"spans":[]}]}
```

Les positions sont triées, ne se chevauchent pas et excluent les espaces autour des PII. Des PII consécutives du même type sont regroupées si elles ne sont séparées que par des espaces, mais pas par des retours à la ligne.

Un mot n'est jamais coupé : la sélection est étendue à toutes les lettres, chiffres et diacritiques adjacents, jusqu'à la PII suivante. Les écritures sans espaces (chinois, japonais, thaï, lao, khmer, birman, tibétain) font exception : une phrase entière pourrait être prise, la sélection n'est donc pas étendue sur leurs lettres. `/mask-pii` suit les mêmes règles, mais `[redacted]` couvre aussi des PII consécutives de types ou de lignes différents.

**`start` (inclus) et `end` (exclu) comptent des points de code Unicode**, comme les indices d'une chaîne Python : ni des octets UTF-8 (Rust, Go), ni des unités UTF-16 (JavaScript, Java). En Rust, convertissez-les avec `text.char_indices()`, ou utilisez `text.chars().skip(start).take(end - start)` ; ne découpez pas avec `&text[start..end]`.

### Types de PII
`GET /labels`
- Retourne : les types de PII reconnus, `{"labels": ["ACCOUNTNUM", "BUILDINGNUM", "CITY", ...]}`

### Filtrer par type
`/analyze`, `/check-pii`, `/check-pii-base64` et `/mask-pii` acceptent une liste optionnelle `labels` dans le corps de la requête, pour ignorer les autres types de PII. Par exemple, pour bloquer les numéros de carte bancaire mais laisser passer les villes :

```bash
curl -X POST "http://localhost:8000/check-pii" -H "Content-Type: application/json" \
-d '{"text":"I live in Paris", "labels":["CREDITCARDNUMBER"]}'
```

Un type inconnu, ou une liste vide, est refusé avec une erreur 422. De même pour un texte contenant un surrogate isolé, comme `"\ud800"`, sur tous les points d'accès.

### Vérifier PII
`POST /check-pii`
- Corps de la requête : `{"text": "votre texte ici"}`
- Retourne : 200 si aucun PII détecté, 400 si PII détecté

### Vérifier les PII (base64)
`POST /check-pii-base64`
- Identique à `/check-pii`, avec le texte encodé en base64 (422 s'il est invalide)

### Masquer PII
`POST /mask-pii`
- Corps de la requête : `{"text": "votre texte ici"}`
- Paramètre optionnel : `aggregate_redaction=true|false` (par défaut : true)
- Retourne : Texte original et texte masqué

### Vérification de santé
`GET /health`
- Retourne : État du service

## Exécution du service

Nécessite [uv](https://docs.astral.sh/uv/).

```bash
uv run app.py
```

Sous Linux, cette commande installe les bibliothèques NVIDIA. Pour s'en passer : `uv run --no-default-groups --group cpu app.py`.

Le service sera disponible à l'adresse `http://localhost:8000`. Le modèle (1,1 Go) est téléchargé au premier démarrage.

Il se configure par variables d'environnement :

| Variable | Défaut | Description |
|---|---|---|
| `HOST`, `PORT` | `0.0.0.0`, `8000` | Adresse d'écoute |
| `PII_MODEL` | `iiiorg/piiranha-v1-detect-personal-information` | Modèle Hugging Face, ou répertoire local |
| `PII_MODEL_REVISION` | figée pour le modèle par défaut | Révision du modèle |
| `MAX_BODY_SIZE` | `10000000` | Taille maximale d'une requête, en octets. Au-delà, la réponse est une erreur 413 |

La valeur par défaut de `MAX_BODY_SIZE` accepte des documents de plusieurs centaines de pages. Le temps de traitement est proportionnel à la longueur du texte : réduisez la limite si de longues requêtes bloquent trop longtemps les autres.

Les exemples de [Burgonet Gateway](https://github.com/burgonet-eu/gateway) attendent le service sur le port 8001 : `PORT=8001 uv run app.py`.

## Test avec curl

Vérifier la présence de PII :
```bash
curl -X POST "http://localhost:8000/check-pii" -H "Content-Type: application/json" -d '{"text":"Votre texte ici"}'
```

Masquer les PII :
```bash
curl -X POST "http://localhost:8000/mask-pii" -H "Content-Type: application/json" -d '{"text":"Votre texte ici"}'
```

## Développement

```bash
uv run pytest -m "not model"   # sans le modèle
uv run pytest
uv run ruff check && uv run ruff format --check
```

Le service utilise le modèle [PII-Ranha](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information) de Hugging Face. Ce modèle est sous licence CC BY-NC-ND 4.0, qui exclut l'usage commercial.

## Auteur & Support Entreprise

**Auteur** : Sébastien Campion

Sébastien Campion - sebastien.campion@foss4.eu

**Note** : Ce projet est en développement actif. Merci de signaler tout problème ou demande de fonctionnalité via le système de suivi des issues.

## Licence

Ce projet est sous licence GNU Affero General Public License v3.0 - voir le fichier [LICENSE](LICENSE) pour plus de détails.
