# Vista — déroulé de soutenance

Ouvrir **http://127.0.0.1:8082**. La démonstration principale utilise RWF-2000 et les candidats `rwf-transfer-validation-v1`. Les vidéos `demo-rwf2000-transfer-*` sont déjà préparées avec leurs analyses. Aucun téléchargement n'est nécessaire.

## Démonstration en six minutes

1. **Vue générale — 30 secondes.** Présenter le besoin : transformer une vidéo en séquences à vérifier par un humain. Montrer la bibliothèque réelle et l'activité du traitement.
2. **Experiments — 90 secondes.** Ouvrir R3D–18, expliquer les convolutions 3D et le transfert depuis Kinetics. Montrer la courbe réelle, la matrice de confusion et les preuves JSON. Dire « 82,61 % de classifications correctes sur la validation interne », pas « sur le test ». Le rappel est de 85,62 % et le taux de faux positifs de 20,55 % : expliquer les deux types d'erreurs.
3. **Méthode — 45 secondes.** Expliquer les six paires de copies exactes entre partitions officielles et la correction : 1 289 vidéos d'entraînement, 299 de validation, 400 de test. Les groupes de sources et empreintes rendent le protocole contrôlable, sans prouver l'indépendance de toutes les scènes.
4. **Compare video — 60 secondes.** Comparer MobileNet–LSTM et R3D–18 sur le même fichier de démonstration. Montrer les scores, les intervalles et les temps réellement mesurés. Deux exemples ne constituent pas un benchmark.
5. **Vérification humaine — 60 secondes.** Ouvrir un intervalle, lire l'extrait, puis confirmer ou rejeter avec une note. Montrer l'historique horodaté. Les noms de vérificateurs sont déclaratifs dans cette installation locale.
6. **Rapport — 45 secondes.** Ouvrir l'export d'une analyse terminée, puis « Print / save as PDF ». Montrer modèle, configuration, intervalles et décisions. Terminer par les limites et la prochaine expérience utile.

## Les arguments à défendre

- **Démarche expérimentale :** les résultats initiaux insuffisants restent visibles. Le transfert améliore la balanced accuracy de validation de 70,50 % pour le C3D initial à 82,54 % pour R3D–18, sur la même partition. Ce sont des architectures et préentraînements différents, pas un effet isolé d'un seul hyperparamètre.
- **Analyse des échecs :** les essais de régularisation v2 n'ont pas passé le critère de promotion fixé à l'avance. Le modèle linéaire réduit les fausses alertes mais manque davantage de violences. Voir [les résultats](regularization-results.md).
- **Produit complet :** chargement, normalisation vidéo, file asynchrone, versions de modèles, scores temporels, extraits, décisions humaines et rapport traçable.
- **Maîtrise des ressources :** calcul CPU, représentations gelées mises en cache, arrêt anticipé et expériences de taille adaptée au portable.

## Réponses aux questions probables

**Pourquoi pas annoncer une précision finale de 90 % ?** Parce que les mesures disponibles ne le justifient pas. L'AUC de validation de 0,906 n'est pas une accuracy de 90,6 %.

**Les modèles améliorés ont-ils été évalués sur les vidéos réservées ?** Oui : après gel des checkpoints et seuils, les 400 vidéos RWF donnent 74,5 % pour MobileNet–LSTM et 79 % pour R3D–18. C'est une réutilisation exploratoire du test déjà vu pour les anciens modèles, pas une confirmation indépendante. Présenter cette section séparément de la validation. Voir [le rapport](transfer-test-results.md).

**Le système localise-t-il précisément la violence ?** Il propose des intervalles à partir de fenêtres vidéo. Les annotations sont au niveau vidéo ; aucune précision de localisation temporelle n'a été établie.

**Est-il prêt pour une installation réelle ?** C'est un prototype local pour vidéos enregistrées. Il reste à valider sur des scènes indépendantes, calibrer les scores et mesurer la capacité sur le matériel cible. L'exposition publique nécessite une authentification et des contrôles d'accès.

**Que faire ensuite ?** Figer le modèle et le seuil avant une évaluation sur de nouvelles scènes indépendantes. Un affinage partiel du backbone peut être étudié dans un protocole séparé, sans transformer l'ancien test en jeu de réglage.

## Préparation locale

Si les conteneurs sont arrêtés, depuis Git Bash à la racine :

```bash
docker compose -f docker-compose.yml -f docker-compose.ml.yml -f docker-compose.teacher.yml up -d --no-build
```

Vérifier la page System, les deux vidéos de démonstration et un rapport avant le passage. La vérification dans Edge en mode headless couvre les huit pages, les deux thèmes et les vues ordinateur/mobile, avec lecture vidéo réelle et fermeture du dialogue de revue. Voir [les contrôles et leurs limites](browser-verification.md). Répéter aussi la présentation à voix haute.

## Validation externe suppl?mentaire

SCFD a ?t? ?valu? apr?s gel des mod?les et seuils : 229 clips retenus sur 300,
avec 71 exclusions conservatrices pour sc?nes potentiellement communes. R3D?18
obtient 78,60 % de classifications correctes, un rappel de 92,38 % et 33,06 % de
faux positifs. Pr?senter les trois chiffres et les limites du filtrage ; ne pas
annoncer une ind?pendance totale des sc?nes ou du pr?entra?nement. Voir
[le rapport externe](scfd-external-results.md).

Sur le miroir Movies, l'audit trouve 201 fichiers et trois copies exactes ; les
198 clips uniques donnent 73,74 % pour R3D?18 contre 53,03 % pour MobileNet?LSTM.
Le rappel R3D est de 86,87 %, avec 39,39 % de faux positifs. Pr?senter ce r?sultat
comme un changement de domaine, avec des sources et codecs confondus avec les
classes, et non comme une validation CCTV. Voir [le rapport Movies](movies-external-results.md).

## Échec de généralisation sur AIRTLab

Présenter aussi le test AIRTLab : 120 vidéos cam2 choisies avant les scores,
60 par classe, seulement 345,5 Mo. Les deux modèles obtiennent **51,67 %**,
proche de la référence à 50 %. R3D–18 détecte 52 scènes violentes sur 60,
mais déclenche 50 fausses alertes sur 60 scènes non violentes. Le CNN–LSTM
manque 46 scènes violentes. Ce résultat interdit de présenter le système comme
prêt pour la vidéosurveillance.

Expliquer les différences : scènes jouées, même salle, petit groupe d'acteurs,
gestes amicaux difficiles et armes simulées. Ces facteurs sont des limites,
pas une explication causale démontrée. Les seuils restent figés ; aucune donnée
de ce test ne sert à entraîner ou sélectionner un nouveau modèle.
Voir [le rapport complet](airtlab-external-results.md) et montrer la carte
AIRTLab dans Experiments, avec ses preuves JSON téléchargeables.
