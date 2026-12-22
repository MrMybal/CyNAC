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

Activez ce que renvoie `cynnl::vk::queryDeviceRequirements()` à la création du
périphérique, puis passez la chaîne de features et les extensions réellement
activées à `ExternalVkContext::enabledFeatureChain` / `enabledExtensionNames` :
CyNNL désactive alors les backends non activés. `VK_KHR_push_descriptor` supprime
toute gestion de descripteurs. CyNAC choisit le backend GPU FP16
portable de CyNNL et active l’inférence fusionnée encoding+MLP avec des capacités
train/infer maximales séparées.

## Enregistrer le travail {#record}

1. Initialisez les poids GPU avec `upload(queue, commandPool, cpuSession)`.
   Ce transfert synchrone s’effectue sur un worker.
2. Fournissez des slices de buffers contenant des entrées `NacQuery` compactes.
3. Pour apprendre, enregistrez `recordSimulate()` ou `recordTrace()`, puis
   `recordResolve()` et `recordTrain()`.
4. Enregistrez `recordInfer()` pour produire les `NacAcousticParams` physiques.
5. Soumettez et synchronisez via votre moteur. Contrôlez chaque Status renvoyé :
   un appel invalide n’enregistre rien.

Chaque appel record commence par une barrière d’entrée depuis toutes les écritures
précédentes, comme dans CyNNL 0.3 et 0.4 : des appels CyNAC/CyNNL successifs n’ont pas
besoin de barrière entre eux. Ajoutez votre propre barrière avant qu’une de vos
passes suivantes (transfert, relecture hôte, graphique) lise les sorties.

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
| NacBvhNode | 32 | Min XYZ, premier/gauche uint32, max XYZ, nombre de triangles uint32 |

Les slices demandent l’usage storage-buffer, une plage suffisante et l’alignement
d’offset storage du périphérique. Utilisez des régions entrée/sortie distinctes.
Le readback demande aussi les usages de transfert adaptés. Les passes acoustiques
insèrent leurs dépendances compute internes. Les écritures host/transfer/graphics
externes, transferts de propriété entre queues et visibilité CPU des sorties
restent à la charge de votre moteur.

`recordResolve()` lit des rayons consécutifs par requête ; il exécute un
groupe de 64 threads par requête et conserve l’ordre de sommation du CPU. Pour
`recordTrace()`, le nombre de sorties par requête vaut
`paths*(maxBounces+1)`. Passez cette valeur dans `raysPerQuery` lors de la
résolution des trajets géométriques. Une seconde passe, enregistrée par le même
appel, écrit la [queue de réverbération](doc:targets#tail) du traceur CPU.

Pour une scène avec BVH, envoyez `NacAcousticScene::writeGpu()` (triangles
dans l’ordre du BVH, puis les nœuds) dans un seul storage buffer et passez
`scene.layout()` à `recordTrace()`. Le parcours GPU est celui du CPU : les
résultats correspondent à `traceAcousticRays(query, scene, ...)` aux
tolérances flottantes près. La surcharge qui prend un nombre de triangles
utilise la boucle exhaustive et reste limitée à 65536 triangles, car un long
dispatch peut déclencher un délai d’expiration du pilote (TDR).

## Transférer EMA au worker CPU {#ema}

Enregistrez `recordEmaReadback(cmd)` après l’entraînement. L’appel enregistre
`recordWeightsReadback` de CyNNL (poids EMA, ou poids maîtres si EMA est désactivé)
vers un tampon de staging unique, suivi d’une barrière vers l’hôte. Il ne soumet
rien et n’attend pas.
Soumettez le command buffer avec une fence possédée par l’appelant.

Quand **la fence de cette soumission** est signalée, appelez
`consumeEmaReadback(fence, cpuSession)` sur un worker. Une fence non signalée
renvoie immédiatement `StatusCode::OutOfRange` ; un périphérique perdu renvoie
`StatusCode::DeviceError`. Ne la réinitialisez pas avant consommation.
La session CPU peut ensuite inférer et [publier les paramètres](doc:realtime#handoff).
L’appel appartient au [côté entraînement](doc:cpu#concurrent) de cette session : un
autre worker peut continuer à inférer, et reçoit les nouveaux poids à son lot suivant.

Seuls les poids d’inférence sont importés. Les poids maîtres et l’historique de
l’optimiseur CPU ne sont pas synchronisés pour reprendre l’entraînement CPU.
Ce transfert ne constitue pas un transfert complet d’état d’entraînement.

## Frames en vol {#descriptors}

Avec `VK_KHR_push_descriptor` activé, il n’y a rien à recycler. Sinon, CyNAC et
CyNNL utilisent des arènes de descripteurs par frame. Passez
`VkNacSessionOptions{.maxFramesInFlight = N}` à `create()` et appelez
`beginFrame(slot)` une fois par frame, après la fin de la frame qui utilisait
`slot`. Avec la valeur par défaut `0`, les sets sont recyclés implicitement :
sûr seulement tant que moins d’environ 12 000 passes acoustiques sont en vol.
