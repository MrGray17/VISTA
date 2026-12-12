# VISTA — Rapport technique provisoire

## Contexte et objectifs
VISTA (Violence Identification through Spatio-Temporal Analysis) vise à signaler des interactions potentiellement violentes dans des vidéos, avec vérification humaine. La devise est « Beyond watching. Understanding. ». Aucune identification individuelle n'est prévue.

## Conception
Le monolithe modulaire associe React, FastAPI, PostgreSQL et un worker séparé. Les vidéos sont découpées en fenêtres; les scores sont regroupés selon un seuil, une durée minimale et un écart maximal. Ces règles sont indépendantes de l'architecture d'apprentissage.

## Apprentissage
MobileNet–LSTM extrait des caractéristiques spatiales puis modélise leur évolution. C3D applique des convolutions sur les dimensions spatiales et temporelle. La variante compacte limite les besoins de mémoire sur la T500 de 4 Go. Les scripts utilisent des partitions distinctes et sélectionnent le meilleur checkpoint sur la perte de validation.

## Données et comparaison expérimentale
Hockey Fights a été audité : 997 vidéos uniques valides après déduplication exacte, réparties en 691 vidéos d'apprentissage, 145 de validation et 161 de test. Les identifiants des matchs sources manquent; une fuite entre scènes apparentées reste possible.

Les deux premières expériences CPU utilisent quatre images à 64 × 64 par vidéo, sans poids préentraînés. Le checkpoint est sélectionné sur la perte de validation et le seuil sur le F1 de validation avant le test.

| Architecture | Seuil | Exactitude test | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|
| MobileNet–LSTM | 0,46 | 52,17 % | 52,17 % | 100 % | 68,57 % |
| C3D compacte | 0,57 | 93,79 % | 94,05 % | 94,05 % | 94,05 % |

Le CNN–LSTM classe tous les exemples test comme violents : son rappel élevé ne représente pas une réussite opérationnelle; sa spécificité est nulle. C3D présente une matrice de confusion [[72, 5], [5, 79]]. Ces premières mesures sur du hockey ne démontrent pas une généralisation aux caméras de surveillance. Les résultats complets et les limites sont dans hockey-baseline-results.md.

RWF-2000 a été téléchargé et extrait intégralement. Les 13 volumes passent les contrôles MD5 et l'extraction passe les contrôles CRC. L'archive présente 11 paires de doublons exacts, dont six traversent les partitions officielles. La préparation retire 12 vidéos du développement, regroupe les sources liées par des doublons et réserve les 400 vidéos de la partition officielle `val` au test final. Le manifeste nettoyé contient 1 289 vidéos d'apprentissage, 299 de validation interne et 400 de test. Le décodage intégral des 1 988 vidéos retenues ne relève aucune erreur.

Le protocole RWF est fixé dans [rwf-experiment-protocol.md](rwf-experiment-protocol.md). Les deux modèles utilisent huit images à 64 × 64 pixels, sans préentraînement, avec un budget maximal de 12 époques et arrêt anticipé. Les identifiants sources sont déduits des noms des fichiers : ils réduisent les fuites mais ne prouvent pas une indépendance entre toutes les scènes ou caméras. Les étiquettes par vidéo ne permettent pas de mesurer la précision de localisation temporelle des incidents.

Les checkpoints et les deux seuils ont été figés avant toute prédiction finale sur les 400 vidéos de test. CNN-LSTM s'arrête après huit époques, avec sélection de l'époque 4; C3D termine douze époques, avec sélection de l'époque 11. Les mesures réelles sont :

| Architecture RWF | Seuil | Exactitude test | Précision | Rappel | F1 | Faux positifs |
|---|---:|---:|---:|---:|---:|---:|
| CNN-LSTM | 0,27 | 52,50 % | 51,28 % | 100 % | 0,678 | 95 % |
| C3D compacte | 0,41 | 74,00 % | 66,44 % | 97 % | 0,789 | 49 % |

Le CNN-LSTM échoue comme détecteur opérationnel : il signale 190 des 200 vidéos non violentes. C3D présente une meilleure estimation ponctuelle, mais signale encore 98 vidéos non violentes et manque six vidéos violentes. Aucun de ces résultats ne justifie un déploiement de surveillance autonome. Les intervalles d'exactitude à 95 %, obtenus par bootstrap de 180 groupes sources, sont de 44,7 à 59,9 % pour CNN-LSTM et de 69,2 à 78,9 % pour C3D. Ils ne mesurent pas la variabilité entre entraînements. Le [rapport RWF](rwf-baseline-results.md) conserve les matrices, les mesures de ressources, les limites et la commande de vérification de provenance. Aucun ajustement des seuils n'a suivi le test.

## Amélioration par transfert d'apprentissage

Une nouvelle expérience conserve les anciens résultats test et utilise uniquement
la validation interne pour sélectionner les nouveaux candidats. Les deux modèles
emploient des caractéristiques préentraînées gelées : MobileNet ImageNet à 224
pixels, suivi d'un LSTM, et R3D-18 Kinetics à 112 pixels et 16 images, suivi d'une
tête binaire. R3D-18 est une architecture distincte du petit C3D initial.

| Candidat | Exactitude de validation | Exactitude équilibrée | Rappel | F1 | Faux positifs |
|---|---:|---:|---:|---:|---:|
| MobileNet-LSTM préentraîné | 76,25 % | 76,28 % | 75,16 % | 0,764 | 22,60 % |
| R3D-18 préentraîné | 82,61 % | 82,54 % | 85,62 % | 0,834 | 20,55 % |

Sur ces mêmes 299 vidéos, les exactitudes équilibrées des anciens modèles étaient
de 51,76 % pour CNN-LSTM et de 70,50 % pour C3D. Les nouveaux seuils maximisent
l'exactitude équilibrée de validation, afin de tenir compte de la spécificité.
Les matrices sont respectivement `[[113, 33], [38, 115]]` et
`[[116, 30], [22, 131]]`. Les meilleurs checkpoints proviennent des époques 3
et 21. L'audit confirme l'identité exacte de tous les paramètres gelés avec les
poids officiels et l'accord entre l'inférence vidéo complète et les caractéristiques
mises en cache. Les deux modèles passent également l'intégration API/worker.

**Ces chiffres sont des mesures de validation utilisées pour la sélection, pas
de nouveaux résultats sur un test indépendant.** Les anciens scores test restent
inchangés. Les candidats ne sont pas validés pour un déploiement autonome. Le
[rapport détaillé](transfer-results.md) décrit les essais, leurs limites et les
preuves locales.

## Investigations et limites

Une investigation antérieure du CNN–LSTM sur Hockey a recalibré les statistiques de 34 couches BatchNorm sur les seules vidéos d'apprentissage, sans modifier les poids appris. Le candidat atteint une exactitude de validation de 86,21 % et un F1 de 0,881 au seuil 0,34. Ces chiffres concernent uniquement la validation Hockey; aucun nouveau résultat test n'est revendiqué. Les résultats test initiaux restent inchangés. La démarche et les limites sont détaillées dans cnn-lstm-investigation.md.
Les résultats réellement exécutés sont consignés dans [PROJECT_STATUS.md](../PROJECT_STATUS.md). Les tenseurs générés servent uniquement aux tests de calcul des gradients et de sauvegarde. Les résultats synthétiques du mode de démonstration restent explicitement signalés. Les checkpoints réellement entraînés sont intégrés par un registre contrôlant leur empreinte SHA-256; ils n'utilisent aucun remplacement synthétique automatique. L'authentification publique et les contrôles visuels complets restent à finaliser. Le déploiement actuel reste local.
