---
id: realtime
title: Transmettre les paramètres audio
description: Utiliser le lecteur SPSC borné sans allocation dans le callback audio.
section: Intégration
parent: cpu
order: 10
kind: guide
sourceRevision: 1
---

## Préparer sur le worker {#handoff}


```cpp
cynac::LockFreeAcousticReader reader(128);
// Contrôle : conserver reader jusqu’à l’arrêt des deux threads.
// Worker : ordre de sources stable ; session déjà entraînée/chargée.
auto status = session.publish(queries, reader, 42);
if (!status) {
    // Réessayer à une mise à jour ultérieure et garder les paramètres précédents.
}
```


Construisez le lecteur hors du thread audio. Sa capacité est fixe et les
buffers sont alloués à la construction. `session.publish()` peut allouer car
il effectue l’inférence neuronale ; le thread audio ne l’appelle jamais.

## Lire sur le thread audio {#read}


```cpp
// Callback audio : output est préalloué et a la taille exacte du lot publié.
uint64_t generation = 0;
if (reader.read(output, generation)) {
    // Appliquer ce lot à votre module avec l’ordre des sources et generation.
}
// Sur false : output et generation sont inchangés. Conserver les anciennes valeurs.
```


Le span de sortie doit avoir exactement le nombre de sources publiées.
`read()` fait un seul essai, réserve atomiquement un tampon et copie un lot
complet. Il ne contient ni boucle de réessai, ni mutex, ni allocation. En cas de
contention ou de taille incorrecte, il renvoie false sans modifier sortie ou génération.

Le lecteur accepte **un seul producteur et un seul consommateur**. Ne le
détruisez pas tant que l’un des threads peut l’utiliser. Le producteur peut
renvoyer false lorsque le tampon alternatif est occupé. Le consommateur peut
recevoir un lot complet plus ancien ; la génération le rattache aux identités
et positions de sources connues par votre moteur.

## Portée de la garantie {#guarantee}

Il s’agit d’une boîte de transfert de paramètres préparés, pas d’une inférence
neuronale pour de nouvelles positions. L’API CPU/CompositeEncoding de CyNNL
v0.2 alloue des vecteurs temporaires même après échauffement de la session.
Une requête neuronale audio sans allocation nécessiterait une API workspace
fourni par l’appelant dans CyNNL ; elle n’est pas disponible ici.

Le travail de copie est borné et proportionnel au nombre de sources, mais le
système ou le processeur peut interrompre le callback. Mesurez votre délai audio
de bout en bout. Continuez à lisser les coefficients DSP : ancienneté du lot,
mouvement des sources et nouveaux poids peuvent faire varier les paramètres.
