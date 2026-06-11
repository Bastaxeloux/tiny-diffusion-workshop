# Images du workshop

`example_shape.png` est une forme libre utilisée pour tester le pipeline
image-vers-points.

## Dinosaure

Le dinosaure est fourni directement sous forme de coordonnées :

```text
data/datasaurus_dino.tsv
```

Il s'agit des lignes `dino` du fichier officiel
`DatasaurusDozen-Long.tsv`, distribué par le projet MIT
[datasauRus](https://github.com/jumpingrivers/datasauRus). Les coordonnées
sont normalisées automatiquement au chargement. Aucune image à détourer
n'est nécessaire.

## Logo CNRS

Le script de préparation accepte le logo placé à la racine ou dans `img/`
sous l'un des noms suivants :

```text
CNRS-logo.png
img/CNRS-logo.png
img/cnrs_logo.png
```

Il le copie ensuite vers le chemin utilisé par le projet :

```text
data/cnrs_logo.png
```

Préférez :

- un PNG à fort contraste ;
- un fond blanc ;
- un logo sombre ;
- aucune information confidentielle.

Convertissez-le avec :

```bash
python -m tiny_diffusion.image_to_points \
  data/cnrs_logo.png data/cnrs_points.npy \
  --foreground light \
  --threshold 220 \
  --preview outputs/cnrs_points.png
```

Le mode `light` conserve uniquement les pixels clairs et opaques. Avec le
logo fourni, le nuage de points représente donc les lettres blanches `CNRS`,
pas l'ovale bleu ni le fond transparent.
