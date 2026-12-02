---
id: vulkan
title: Session Vulkan
description: Enregistrer requêtes, entraînement et transfert EMA sur votre périphérique.
section: Intégration
parent: overview
order: 40
kind: guide
sourceRevision: 1
---

## Périphérique et durée de vie {#lifetime}

Incluez `cynac/vk/session.hpp` et liez `cynac::vk`. Créez un
`cynnl::vk::VkContext` depuis votre instance Vulkan 1.3+, périphérique physique,
périphérique et famille de queue compute, puis créez `VkNacSession` avec ce contexte.

CyNAC ne crée ni ne détruit votre périphérique ou votre queue. Le contexte et le
périphérique doivent survivre à la session ; toutes les soumissions qui les
référencent doivent être achevées avant destruction. Utilisez un seul thread
d’enregistrement par session et sérialisez ses soumissions : inférence et
entraînement partagent des buffers de travail.

Respectez les exigences de features/extensions activées de CyNNL. La découverte
des capacités interroge le support physique ; elle ne retrouve pas les features
activées lors de la création du périphérique. CyNAC choisit le backend GPU FP16
portable de CyNNL et active l’inférence fusionnée encoding+MLP avec des capacités
train/infer maximales séparées.

## Enregistrer le travail {#record}

1. Initialisez les poids GPU avec `upload(queue, commandPool, cpuSession)`.
   Ce transfert synchrone s’effectue sur un worker.
2. Fournissez des slices de buffers contenant des entrées `NacQuery` compactes.
3. Pour apprendre, enregistrez `recordSimulate()` ou `recordTrace()`, puis
   `recordResolve()` et `recordTrain()`.
4. Enregistrez `recordInfer()` pour produire les `NacAcousticParams` physiques.
5. Soumettez et synchronisez via votre moteur. Contrôlez chaque Status renvoyé.

Contexte, bornes, preset et configuration d’entraînement/EMA doivent correspondre
au modèle CPU téléversé. Plusieurs threads d’enregistrement ne doivent pas utiliser
la session simultanément.

## ABI des buffers {#buffers}

| Entrée | Octets | Contenu |
| --- | ---: | --- |
| NacQuery | 24 | XYZ source, XYZ auditeur |
| NacAcousticParams | 64 | Sortie physique de 16 floats, pas les valeurs neuronales encodées |
| NacRaySample | 36 | Énergie×4, XYZ arrivée, délai float, direct uint32 |
| NacTriangle | 68 | Trois sommets XYZ, absorption×4, transmission×4 |

Les slices demandent l’usage storage-buffer, une plage suffisante et l’alignement
d’offset storage du périphérique. Utilisez des régions entrée/sortie distinctes.
Le readback demande aussi les usages de transfert adaptés. Les passes acoustiques
insèrent leurs dépendances compute internes. Les écritures host/transfer/graphics
externes, transferts de propriété entre queues et visibilité CPU des sorties
restent à la charge de votre moteur.

`recordResolve()` lit des rayons consécutifs par requête. Pour
`recordTrace()`, le nombre de sorties par requête vaut
`paths*(maxBounces+1)`. Passez cette valeur dans `raysPerQuery` lors de la
résolution des trajets géométriques.

## Transférer EMA au worker CPU {#ema}

Enregistrez `recordEmaReadback(cmd)` après l’entraînement. L’appel copie les
poids EMA FP32 MLP/encoding via les accesseurs BufferSlice en lecture seule de
CyNNL v0.2 vers un tampon de staging unique. Il ne soumet rien et n’attend pas.
Soumettez le command buffer avec une fence possédée par l’appelant.

Quand **la fence de cette soumission** est signalée, appelez
`consumeEmaReadback(fence, cpuSession)` sur un worker. Une fence non signalée
provoque immédiatement une erreur. Ne la réinitialisez pas avant consommation.
La session CPU peut ensuite inférer et [publier les paramètres](doc:realtime#handoff).

Seuls les poids d’inférence sont importés. Les poids maîtres et l’historique de
l’optimiseur CPU ne sont pas synchronisés pour reprendre l’entraînement CPU.
Ce transfert ne constitue pas un transfert complet d’état d’entraînement.

## Recycler les descripteurs {#descriptors}

Le pool acoustique accepte 4096 enregistrements de passes. Appelez
`recycleDescriptors(signaledFence)` uniquement lorsque **tous** les command
buffers utilisant ces sets sont terminés. Respectez également les exigences de
durée de vie des descripteurs CyNNL. Une fence signalée sans rapport avec ces
travaux ne prouve pas leur achèvement.
