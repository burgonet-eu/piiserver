# Piiserver - Service de détection et masquage de PII

![Logo PII-Ranha](logo.png)

Un service basé sur FastAPI pour détecter et masquer les informations personnelles (PII) dans du texte, dans les 24 langues officielles de l'Union européenne.

> [Burgonet Gateway](https://github.com/burgonet-eu/gateway) n'a plus besoin de ce service : depuis sa version 0.10, elle détecte elle-même les PII, avec le même modèle. Elle peut toujours l'utiliser, [avec un GPU ou un autre modèle](https://burgonet-eu.github.io/gateway/pii-protection/#another-service).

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

Cette image, pour x86 et ARM, n'utilise que le processeur, avec une version compressée du modèle. Avec un GPU NVIDIA, utilisez celle qui contient PyTorch et les bibliothèques NVIDIA, plus lourde de plusieurs Go et réservée à x86 :

```bash
  docker run --gpus all -p 8000:8000 ghcr.io/burgonet-eu/piiserver:latest-gpu
```

Pour les construire : `docker build .`, ou `docker build --build-arg TORCH=gpu .`

## Limites

La détection est statistique et **laisse passer des PII**. Lors d'un petit essai avec des phrases courtes en anglais et en français, le modèle par défaut a masqué 34 noms complets sur 40, ou 35 avec PyTorch. Les dates de naissance sont souvent prises pour des dates ordinaires, qui ne sont pas détectées par défaut. Ne comptez pas sur elle seule pour empêcher la sortie de données personnelles.

Les adresses e-mail et les numéros de carte de paiement sont aussi reconnus par leur format, quoi que trouve le modèle. Cela comprend ce qui y ressemble, comme `git@github.com`.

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
% curl -X POST "http://localhost:8000/check-pii" -i \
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
- Corps de la requête : `{"texts": ["premier texte", "second texte"], "labels": ["NAME", "EMAIL"]}` (`labels` est optionnel, voir [ci-dessous](#filtrer-par-type))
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
- Retourne : les types de PII détectés, `{"labels": ["ACCOUNTNUM", "ADDRESS", "CITY", ...]}`

Par défaut :

| Type | Contenu |
|---|---|
| `NAME` | Noms de personnes |
| `EMAIL` | Adresses e-mail |
| `TELEPHONENUM` | Numéros de téléphone |
| `ADDRESS` | Adresses postales |
| `CITY` | Villes, pays et autres lieux, hors d'une adresse |
| `DATEOFBIRTH` | Dates de naissance |
| `IDCARDNUM` | Numéros de pièces d'identité, de sécurité sociale, de permis... |
| `ACCOUNTNUM` | Comptes bancaires |
| `CREDITCARDNUMBER` | Cartes de paiement et leurs codes de sécurité |
| `PASSWORD` | Mots de passe, clés et autres secrets |
| `USERNAME` | Noms d'utilisateur et comptes clients |

Le modèle connaît aussi ces types, fréquents dans les textes ordinaires ou qui n'identifient pas une personne à eux seuls : `BIOMETRICDATA`, `CRIMINALOFFENCEDATA`, `DATETIME`, `DEVICEIDENTIFIER`, `DOCUMENTREFERENCE`, `ETHNICORIGIN`, `FINANCIALAMOUNT`, `GEOLOCATION`, `HEALTHDATA`, `IDENTIFYINGLINK`, `IPADDRESS`, `ORGANIZATIONIDENTIFIER`, `ORGANIZATIONNAME`, `PERSONATTRIBUTE`, `PERSONROLEORTITLE`, `POLITICALOPINION`, `PROPERNAME`, `RELIGIONORBELIEF`, `SEXUALORIENTATION`, `TRADEUNIONMEMBERSHIP`, `URL`, `VEHICLEIDENTIFIER`. Pour en détecter certains, donnez dans `PII_LABELS` la liste complète des types à détecter :

```bash
PII_LABELS="NAME,EMAIL,HEALTHDATA" uv run app.py
```

### Filtrer par type
`/analyze`, `/check-pii`, `/check-pii-base64` et `/mask-pii` acceptent une liste optionnelle `labels` dans le corps de la requête, pour ignorer les autres types de PII. Par exemple, pour bloquer les numéros de carte bancaire mais laisser passer les villes :

```bash
curl -X POST "http://localhost:8000/check-pii" -H "Content-Type: application/json" \
-d '{"text":"I live in Paris", "labels":["CREDITCARDNUMBER"]}'
```

Les noms des versions précédentes sont acceptés ici : `GIVENNAME` et `SURNAME` désignent `NAME`, `STREET`, `BUILDINGNUM` et `ZIPCODE` désignent `ADDRESS`, et `SOCIALNUM`, `TAXNUM` et `DRIVERLICENSENUM` désignent `IDCARDNUM`.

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

Cette commande utilise [ONNX Runtime](https://onnxruntime.ai/) et la version compressée du modèle par défaut, sur le processeur. Pour un GPU NVIDIA, ou pour un autre modèle, utilisez PyTorch : `uv run --group gpu app.py`. Sous Linux, cela installe les bibliothèques NVIDIA, qui prennent plusieurs Go. Les deux trouvent presque les mêmes PII, mais pas exactement.

Le service sera disponible à l'adresse `http://localhost:8000`. Le modèle est téléchargé au premier démarrage : 0,3 Go, ou 1,2 Go pour PyTorch.

Il se configure par variables d'environnement :

| Variable | Défaut | Description |
|---|---|---|
| `HOST`, `PORT` | `0.0.0.0`, `8000` | Adresse d'écoute |
| `PII_MODEL` | `bardsai/eu-pii-anonimization-multilang-v3` | Modèle Hugging Face, ou répertoire local. Les autres que celui par défaut nécessitent PyTorch |
| `PII_MODEL_REVISION` | figée pour le modèle par défaut | Révision du modèle |
| `PII_LABELS` | [voir plus haut](#types-de-pii) | Types de PII à détecter, séparés par des virgules |
| `PII_CACHE_SECONDS` | `3600` | Durée pendant laquelle un [résultat est gardé](#cache) après sa dernière utilisation, `0` pour ne rien garder |
| `MAX_BODY_SIZE` | `10000000` | Taille maximale d'une requête, en octets. Au-delà, la réponse est une erreur 413 |

La valeur par défaut de `MAX_BODY_SIZE` accepte des documents de plusieurs centaines de pages. Le temps de traitement est proportionnel à la longueur du texte : réduisez la limite si de longues requêtes bloquent trop longtemps les autres.

Les exemples de [Burgonet Gateway](https://github.com/burgonet-eu/gateway) attendent le service sur le port 8001 : `PORT=8001 uv run app.py`.

### Cache

Un assistant renvoie toute la conversation à chaque message. `/analyze` et `/mask-pii` retiennent donc le résultat des textes déjà analysés, et n'analysent que les nouveaux.

Seuls la position et le type des PII sont gardés, en mémoire, avec une empreinte du texte dont la clé est aléatoire et change à chaque démarrage : ni les textes, ni les PII. La taille est limitée, et les résultats qui n'ont pas servi depuis le plus longtemps sont oubliés en premier.

Une personne qui envoie exactement le même texte qu'une autre obtient une réponse plus rapide, et pourrait en déduire qu'il a déjà été analysé. Si cela compte pour vous, utilisez `PII_CACHE_SECONDS=0`.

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

Le service utilise le modèle [EU PII Anonimization v3](https://huggingface.co/bardsai/eu-pii-anonimization-multilang-v3) de bards.ai, sur Hugging Face, sous licence Apache 2.0. Le précédent fonctionne toujours, mais sa licence (CC BY-NC-ND 4.0) exclut l'usage commercial : `PII_MODEL=iiiorg/piiranha-v1-detect-personal-information uv run --group gpu app.py`.

## Auteur & Support Entreprise

**Auteur** : Sébastien Campion

Sébastien Campion - sebastien.campion@foss4.eu

**Note** : Ce projet est en développement actif. Merci de signaler tout problème ou demande de fonctionnalité via le système de suivi des issues.

## Licence

Ce projet est sous licence GNU Affero General Public License v3.0 - voir le fichier [LICENSE](LICENSE) pour plus de détails.
