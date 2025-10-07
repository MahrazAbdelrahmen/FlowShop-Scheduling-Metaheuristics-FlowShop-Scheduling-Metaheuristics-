#!/usr/bin/env python
# coding: utf-8

# In[1]:


from Utils import FlowShopInstance, FlowShopScheduler, Util
import numpy as np
import math


# # <span style="color:#00A86B; font-size:1.7em;"> Heuristiques d'Ordonnancement Flow Shop </span>
# <div style="background-color:#16213E; padding:18px; border-radius:8px; color: #ECF0F1; font-size:1.1em;">
#
# 📌 <b>Description :</b>
# Ce notebook contient des implémentations de divers algorithmes heuristiques pour résoudre le problème d'ordonnancement Flow Shop (FSP).
# Le FSP consiste à ordonnancer un ensemble de tâches devant être traitées sur un ensemble de machines dans le même ordre,
# tout en minimisant le <b>makespan</b> (temps total d'achèvement).
#
# ---
#
# ## 📋 Table des Matières
#
# ### 🔹 1. [Fonctions Utilitaires](#fonctions-utilitaires)
#
# ### 🔹 2. [Algorithmes de Base](#algorithmes-de-base)
#    - ✅ [Algorithme de Johnson](#algorithme-de-johnson)
#    - ✅ [Heuristique de Palmer](#heuristique-de-palmer)
#    - ✅ [Heuristique NEH](#heuristique-neh)
#
# ### 🔹 3. [Algorithmes Avancés](#algorithmes-avances)
#    - 🚀 [Algorithme CDS](#algorithme-cds)
#    - 🚀 [Algorithme de Chen](#algorithme-de-chen)
#    - 🚀 [Algorithme PPE](#algorithme-ppe)
#    - 🚀 [Algorithme de Dannenbring](#algorithme-de-dannenbring)
#
# ### 🔹 4. [Algorithmes Statistiques](#algorithmes-statistiques)
#    - 📊 [Algorithme PRSKE](#algorithme-prske)
#    - 📊 [Heuristique SVD](#heuristique-svd)
#    - 📊 [Heuristique Eigenvectorielle](#heuristique-eigenvectorielle)
#
# ### 🔹 5. [Variantes NEH](#variantes-neh)
#    - 🔬 [NEH avec Rupture de Symétrie](#neh-avec-rupture-de-symetrie)
#    - 🔬 [NEH avec Critères RAES](#neh-avec-criteres-raes)
#    - 🔬 [Heuristique NEH de Variance](#heuristique-neh-de-variance)
#    - 🔬 [NEH KK1 et KK2](#neh-kk1-et-kk2)
#    - 🔬 [NEH avec la Règle de Rajendran](#neh-avec-la-regle-de-rajendran)
#    - 🔬 [NEH avec la Règle de Dong](#neh-avec-la-regle-de-dong)
#    - 🔬 [NEH avec la Règle Trapézoïdale](#neh-avec-la-regle-trapezoidale)
#    - 🔬 [NEH avec Standardisation](#neh-avec-standardisation)
#    - 🔬 [NEH avec l'Indice de Palmer](#neh-avec-lindice-de-palmer)
#    - 🔬 [NEH avec la Mesure de Gupta](#neh-avec-la-mesure-de-gupta)
#    - 🔬 [NEH Ensemble](#neh-ensemble)
#
# ### 🔹 6. [Comparaison et Visualisation](#comparaison-et-visualisation)
#
# ### 🔹 7. [💡 Démo Interactive](#demo-interactive)
#
# </div>
#

# <a id="basic-heuristics"></a>
# ## <span style="color:#3498DB; font-size:1.7em;"> 🧮 Basic Heuristics </span>
# <div style="background-color:#E8F8FF; padding:10px; border-radius:3px; margin-bottom:10px; border: 1px solid #D3D3D3;">
#     <p>This section includes fundamental heuristic algorithms often used as building blocks or for comparison in flow shop scheduling.</p>
# </div>

# <a id="algorithme-de-johnson"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> Algorithme de Johnson </span>
# <div style="background-color:#ECFDF5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Description :</b>
# L'algorithme de Johnson est une méthode classique optimisée pour le problème de <b>flow shop à 2 machines</b>.
# Il vise à minimiser le <b>makespan</b> en ordonnant intelligemment les tâches en fonction de leurs temps de traitement.
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Étapes de l'algorithme :</b>
# </p>
# <ol style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li> Séparer les tâches en deux groupes :
#         <ul>
#             <li>Celles dont le temps de traitement sur <b>Machine 1</b> ≤ temps sur <b>Machine 2</b>.</li>
#             <li>Celles dont le temps de traitement sur <b>Machine 1</b> > temps sur <b>Machine 2</b>.</li>
#         </ul>
#     </li>
#     <li>🔹 Trier le premier groupe par <b>ordre croissant</b> de temps sur <b>Machine 1</b>.</li>
#     <li>🔹 Trier le deuxième groupe par <b>ordre décroissant</b> de temps sur <b>Machine 2</b>.</li>
#     <li>🔹 Concaténer les deux groupes pour obtenir l'<b>ordre optimal</b> des tâches.</li>
# </ol>
#
# </div>
#

# In[2]:


def johnson_2machine(jobs_matrix):
    """Johnson's rule for 2-machine flow shop."""
    if len(jobs_matrix[0]) != 2:
        raise ValueError("Johnson's algorithm requires exactly 2 machines.")
    left = []
    right = []
    for i, job in enumerate(jobs_matrix):
        if job[0] <= job[1]:
            left.append(i)
        else:
            right.append(i)
    left.sort(key=lambda i: jobs_matrix[i][0])
    right.sort(key=lambda i: jobs_matrix[i][1], reverse=True)
    return left + right


# <a id="palmers-heuristic"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> 📈 Heuristique de Palmer </span>
# <div style="background-color:#ECFDF5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Description :</b>
# L’heuristique de Palmer est une approche simple mais efficace pour le problème de <b>flow shop avec m machines</b>.
# Elle classe les tâches selon un <b>indice de pente</b>, favorisant celles dont les temps de traitement augmentent progressivement à travers les machines.
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Calcul de l’Indice de Pente :</b>
# </p>
# <p style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
# L’indice de pente pour chaque tâche \( i \) est donné par :
# </p>
#
# <div style="background-color:#DFF6FF; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
# \[
# \text{score}_i = \sum_{j=1}^{m} ((m - 2j + 1) \times p_{ij})
# \]
# </div>
#
# <p style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
# où :
# <ul>
#     <li>\( m \) est le nombre de machines.</li>
#     <li>\( p_{ij} \) est le temps de traitement de la tâche \( i \) sur la machine \( j \).</li>
# </ul>
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Étapes de l’algorithme :</b>
# </p>
# <ol style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li>🔹 Calculer l’<b>indice de pente</b> pour chaque tâche.</li>
#     <li>🔹 Trier les tâches par <b>ordre décroissant</b> de leur indice.</li>
#     <li>🔹 L’ordre trié représente la <b>séquence optimale</b> des tâches.</li>
# </ol>
#
# </div>
#

# In[3]:


def palmer_heuristic(jobs_matrix):
    """
    Palmer's heuristic:
    Compute a slope index for each job: score = sum_{j=1}^{m} ((m - 2*j + 1) * p_{ij})
    and then sort jobs in descending order of this score.
    """
    m = len(jobs_matrix[0])
    scores = []
    for i, job in enumerate(jobs_matrix):
        score = sum((m - 2 * (j + 1) + 1) * p for j, p in enumerate(job))
        scores.append((i, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [i for (i, _) in scores]


# <a id="neh-heuristic"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> Heuristique NEH (Nawaz, Enscore, Ham) </span>
# <div style="background-color:#ECFDF5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Description :</b>
# L’heuristique NEH est l’une des approches constructives les plus performantes pour le problème du <b>flow shop</b>.
# Elle construit progressivement la séquence optimale en insérant les tâches de manière itérative à la position minimisant le <b>makespan</b>.
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Étapes de l’algorithme :</b>
# </p>
# <ol style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li>📊 Calculer le <b>temps total de traitement</b> de chaque tâche sur toutes les machines.</li>
#     <li>🔹 Trier les tâches par <b>ordre décroissant</b> de leur temps total.</li>
#     <li>📝 Initialiser une <b>séquence vide</b>.</li>
#     <li>🔄 <b>Itérativement, pour chaque tâche</b> dans la liste triée :
#         <ul>
#             <li>📌 Considérer <b>toutes les positions possibles</b> d’insertion dans la séquence actuelle.</li>
#             <li>⏳ Calculer le <b>makespan</b> pour chaque position.</li>
#             <li>✅ Insérer la tâche à la position <b>minimisant le makespan</b>.</li>
#         </ul>
#     </li>
#     <li>🏁 La séquence finale représente l’<b>ordre optimal</b> des tâches selon NEH.</li>
# </ol>
#
# </div>
#

# In[4]:


def neh_heuristic(jobs_matrix):
    """NEH heuristic."""
    n = len(jobs_matrix)
    total_times = [(i, sum(job)) for i, job in enumerate(jobs_matrix)]
    total_times.sort(key=lambda x: x[1], reverse=True)
    sequence = []
    for idx, _ in total_times:
        best_seq = None
        best_makespan = math.inf
        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, _ = FlowShopScheduler.compute_makespan(candidate, jobs_matrix)
            if mspan < best_makespan:
                best_makespan = mspan
                best_seq = candidate
        sequence = best_seq
    return sequence


# <a id="heuristiques-avancees"></a>
# <span style="color:#3498DB; font-size:1.7em;"> 🚀 Heuristiques Avancées </span>
# <div style="background-color:#E8F8FF; padding:10px; border-radius:3px; margin-bottom:10px; border: 1px solid #D3D3D3;"> <p>Cette section présente des heuristiques plus sophistiquées qui s'appuient sur des concepts de base afin de trouver potentiellement de meilleures solutions, en particulier pour les problèmes de flow shop de grande taille et plus complexes.</p> </div>

# <a id="algorithme-cds"></a>
# ### <span style="color:#16A085; font-size:1.6em;"> Algorithme CDS (Campbell, Dudek, Smith) </span>
# <div style="background-color:#E8F6F3; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #16A085; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Description :</b>
# Développé en 1970, l'algorithme <b>CDS</b> (Campbell, Dudek et Smith) est une extension de l'<b>algorithme de Johnson</b>, permettant de traiter des <i>problèmes de flow shop</i> avec plus de deux machines.
# Il convertit un problème à <i>m machines</i> en plusieurs sous-problèmes à <i>2 machines</i>, chacun étant résolu avec l'algorithme de Johnson.
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Étapes de l'algorithme :</b>
# </p>
#
# <ol style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li>Pour chaque <b>k</b> allant de <b>1</b> à <b>m-1</b> (où <b>m</b> est le nombre de machines) :
#         <ul>
#             <li>Construire un <b>sous-problème à 2 machines</b> où :
#                 <ul>
#                     <li>Le temps de traitement sur la <b>machine 1</b> pour la tâche <b>i</b> est la <i>somme des temps de traitement</i> de cette tâche sur les <b>k premières machines</b> du problème original.</li>
#                     <li>Le temps de traitement sur la <b>machine 2</b> pour la tâche <b>i</b> est la <i>somme des temps de traitement</i> sur les machines allant de <b>k+1</b> à <b>m</b> du problème original.</li>
#                 </ul>
#             </li>
#             <li>Appliquer l'<b>algorithme de Johnson</b> pour résoudre ce sous-problème et obtenir une séquence de tâches.</li>
#             <li>Calculer le <b>makespan</b> (durée totale d'exécution) de cette séquence dans le problème original à <b>m machines</b>.</li>
#         </ul>
#     </li>
#     <li>Sélectionner la <b>séquence optimale</b> qui minimise le <b>makespan</b> parmi toutes les séquences générées.</li>
#     <li>Retourner la <b>meilleure séquence trouvée</b>.</li>
# </ol>
#
# </div>
#

# In[5]:


def CDS(jobs_matrix):
    m_machines = len(jobs_matrix[0])

    best_time = float("inf")
    best_sequence = None

    for k in range(0, m_machines - 1):
        # Create k subproblem matrix / problem
        # The subproblem matrix is created by taking two consecutive machines of the original problem
        subproblem_matrix = []
        for job in jobs_matrix:
            machine1_time = sum(job[: k + 1])
            machine2_time = sum(job[k + 1 :])
            subproblem_matrix.append([machine1_time, machine2_time])

        # Solve subproblem using Johnson's algorithm
        subproblem_sequence = johnson_2machine(subproblem_matrix)

        # Calculate makespan of the subproblem
        makespan_k, _ = FlowShopScheduler.compute_makespan(
            subproblem_sequence, jobs_matrix
        )

        # If better than previous best sequence, update
        if makespan_k < best_time:
            best_time = makespan_k
            best_sequence = subproblem_sequence.copy()

    return best_sequence


# <a id="algorithme-chen"></a>
# ### <span style="color:#229954; font-size:1.6em;"> Algorithme de Chen </span>
# <div style="background-color:#E8F8F5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #229954; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#145A32; font-size:1.1em;">
# 📌 <b>Description :</b>
# L'algorithme de Chen est une <i>heuristique</i> qui tente d’optimiser l’ordonnancement en identifiant une tâche <b>critique</b> et en structurant la séquence autour d’elle.
# Il se base sur la tâche avec le plus grand <i>temps total de traitement</i>, et divise les autres en deux groupes stratégiques.
# </p>
#
# ---
#
# <p style="color:#145A32; font-size:1.1em;">
# 📌 <b>Étapes de l'algorithme :</b>
# </p>
# <ol style="color:#145A32; font-size:1.05em; padding-left:20px;">
#     <li>🕒 Calculer la <b>somme des temps de traitement</b> pour chaque tâche sur toutes les machines.</li>
#     <li>🔍 Identifier la tâche avec le <b>temps total maximum</b>, appelée <b><i>C</i></b> (tâche critique).</li>
#     <li>✂️ Retirer la tâche <b><i>C</i></b> de l’ensemble des tâches.</li>
#     <li>📂 Diviser les tâches restantes en deux ensembles, <b>S<sub>a</sub></b> et <b>S<sub>b</sub></b> :
#         <ul>
#             <li><b>Ensemble S<sub>a</sub> :</b> Regroupe les tâches où le temps sur la première machine est <i>inférieur ou égal</i> à celui sur la dernière machine. Trier <b>S<sub>a</sub></b> en ordre <i>croissant</i> selon le temps sur la première machine.</li>
#             <li><b>Ensemble S<sub>b</sub> :</b> Regroupe les tâches où le temps sur la première machine est <i>supérieur</i> à celui sur la dernière machine. Trier <b>S<sub>b</sub></b> en ordre <i>décroissant</i> selon le temps sur la dernière machine.</li>
#         </ul>
#     </li>
#     <li>🛠️ Construire la <b>séquence finale</b> en concaténant <b>S<sub>a</sub></b>, suivi de <b><i>C</i></b>, puis <b>S<sub>b</sub></b>.</li>
#     <li>✅ Retourner la <b>séquence ordonnée</b>.</li>
# </ol>
#
# </div>
#

# In[6]:


def Chen(jobs_matrix):
    """
    Chen algorithm for flow shop scheduling.
    """
    n_jobs = len(jobs_matrix)
    m_machines = len(jobs_matrix[0])

    # Calculate the sum of the processing times of the jobs
    sum_processing_times = [sum(jobs_matrix[j]) for j in range(n_jobs)]

    # Find the job with the maximum sum of processing times
    job_max_sum = max(sum_processing_times)
    job_c = sum_processing_times.index(job_max_sum)

    remaining_jobs = [i for i in range(n_jobs) if i != job_c]

    # Divide the rest of the jobs into two sets: S_a and S_b

    # Order ascending by the processing time on the first machine
    sorted_jobs_le = sorted(remaining_jobs, key=lambda i: jobs_matrix[i][0])

    # Create S_a
    S_a = [i for i in sorted_jobs_le if jobs_matrix[i][0] <= jobs_matrix[i][-1]]

    # Order descending by the processing time on the last machine
    sorted_jobs_gt = sorted(
        remaining_jobs, key=lambda i: jobs_matrix[i][-1], reverse=True
    )

    # Create S_b
    S_b = [i for i in sorted_jobs_gt if jobs_matrix[i][0] > jobs_matrix[i][-1]]

    best_sequence = S_a + [job_c] + S_b

    return best_sequence


# <a id="algorithme-de-dannenbring"></a>
# ### <span style="color:#239B56; font-size:1.6em;"> Algorithme de Dannenbring </span>
# <div style="background-color:#E8F8F5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #239B56; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#145A32; font-size:1.1em;">
# 📌 <b>Description :</b>
# L'algorithme de Dannenbring, introduit en 1977, est une heuristique efficace pour le problème du <b>flow shop</b>.
# Il construit une solution initiale en appliquant l’algorithme de <i>Johnson</i> à un problème à <b>deux machines imaginaires</b>.
# Ensuite, il tente d'améliorer cette solution en <b>permutant des tâches adjacentes</b> pour optimiser la séquence.
# </p>
#
# ---
#
# <p style="color:#145A32; font-size:1.1em;">
# 📌 <b>Étapes de l'algorithme :</b>
# </p>
#
# <ol style="color:#145A32; font-size:1.05em; padding-left:20px;">
#     <li>🛠 <b>Définition des machines imaginaires :</b>
#         <br>Pour chaque tâche <i>i</i>, les temps de traitement sur les machines imaginaires <b>Machine 1'</b> et <b>Machine 2'</b> sont calculés comme suit :
#         <div style="background-color:#D4EFDF; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #1D8348;">
#         \[
#         P'_{i1} = \sum_{j=0}^{m-1} (\text{machines} - j) \times p_{ij}
#         \]
#         \[
#         P'_{i2} = \sum_{j=0}^{m-1} (j + 1) \times p_{ij}
#         \]
#         </div>
#
#  où :
#         <ul>
#             <li>\( p_{ij} \) est le temps de traitement de la tâche <i>i</i> sur la machine <i>j</i>.</li>
#             <li>Les poids décroissants et croissants servent à structurer l’ordre de passage optimal.</li>
#         </ul>
#     </li>
#
# <li>📊 <b>Tri initial avec l’algorithme de Johnson :</b>
#         Appliquer l’algorithme de <i>Johnson</i> sur les deux machines imaginaires pour obtenir une <b>première séquence</b> de tâches.
#     </li>
#
# <li>🔄 <b>Optimisation par échanges adjacents :</b>
#         - Parcourir la séquence initiale.
#         - Pour chaque paire de tâches adjacentes, échanger leurs positions et calculer le <i>makespan</i>.
#         - Si le <i>makespan</i> s’améliore, conserver l’échange et mettre à jour la meilleure séquence trouvée.
#     </li>
#
#  <li>✅ <b>Arrêt de l’optimisation :</b>
#         Répéter l’étape précédente jusqu’à ce qu’aucun échange adjacent n'améliore le <i>makespan</i>.
#         La <b>dernière meilleure séquence</b> obtenue est la solution heuristique finale de <b>Dannenbring</b>.
#     </li>
# </ol>
#
# </div>
#

# In[7]:


def Dannenbring(jobs_matrix):
    """
    Dannenbring algorithm 1977

    The Dannenbring algorithm is a heuristic for the Flow Shop Scheduling Problem (FSP)
    that creates an initial solution by using johnson's algorithm on 2 imaginary machines.
    Then the algorithm improve the solution with the best possible single permutation of the adjacent jobs.
    """
    n_jobs = len(jobs_matrix)
    m_machines = len(jobs_matrix[0])

    # Creating the initial solution using Johnson's algorithm on 2 imaginary machines
    Pi1 = [0] * n_jobs
    Pi2 = [0] * n_jobs

    for j in range(n_jobs):
        Pi1[j] = sum(jobs_matrix[j][i] * (m_machines - i) for i in range(m_machines))
        Pi2[j] = sum(jobs_matrix[j][i] * (i + 1) for i in range(m_machines))

    # Create a 2-machine problem
    initial_problem = [[Pi1[j], Pi2[j]] for j in range(n_jobs)]

    # Apply Johnson's algorithm
    initial_solution = johnson_2machine(initial_problem)

    # Improve the solution with the best possible single permutation of the jobs
    best_time, _ = FlowShopScheduler.compute_makespan(initial_solution, jobs_matrix)
    best_sequence = initial_solution.copy()

    for i in range(0, n_jobs - 1):
        sequence = initial_solution.copy()
        sequence[i], sequence[i + 1] = sequence[i + 1], sequence[i]
        makespan, _ = FlowShopScheduler.compute_makespan(sequence, jobs_matrix)
        if makespan < best_time:
            best_time = makespan
            best_sequence = sequence.copy()

    return best_sequence


# <a id="algorithme-ppe"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> 🏭 Algorithme PPE (Park, Pegden, Enscore) </span>
# <div style="background-color:#E8F8F5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Description :</b>
# L'algorithme PPE, développé par <i>Park, Pegden et Enscore</i> en 1984, est une heuristique pour le problème de <b>flow shop</b>.
# Comme l'algorithme <i>CDS</i>, il tente d'étendre l'application de <b>l’algorithme de Johnson</b> aux problèmes avec plus de deux machines en créant des <b>machines imaginaires</b>.
# Cependant, PPE se distingue par une pondération des temps de traitement qui reflète mieux l’importance relative des machines dans la production.
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Étapes de l'algorithme :</b>
# </p>
#
# <ol style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li>🔹 Pour chaque partition possible <b>k</b> des machines (où <b>k</b> varie de 0 à <b>m-2</b>), définir deux <b>machines imaginaires</b> : Machine 1' et Machine 2'.</li>
#
# <li>📊 Pour chaque tâche <b>i</b>, calculer :
#         <ul style="color:#154360; font-size:1.05em; padding-left:40px;">
#             <li>⏳ Le temps de traitement sur <b>Machine 1'</b> comme la somme pondérée des temps de traitement de <b>i</b> sur les <b>k+1</b> premières machines.</li>
#             <li>⏳ Le temps de traitement sur <b>Machine 2'</b> comme la somme pondérée des temps de traitement sur les machines restantes, de <b>k+2</b> à <b>m</b>.</li>
#         </ul>
#     </li>
#
#    <li>
#     <div style="background-color:#D1F2EB; padding:10px; border-radius:5px; margin:10px 0; border-left:3px solid #16A085;">
#         <b>Formules :</b>
#         <br>
#         Pour la tâche <b>i</b> et la partition <b>k</b> :
#         <br>
#         \[
#         P’_{i1} = \sum_{j=0}^{k} (\text{machines} - (j + 1) + 1) \times \text{jobs\_matrix}[i][j]
#         \]
#         \[
#         P’_{i2} = \sum_{j=k+1}^{m-1} (\text{machines} - (j + 1) + 1) \times \text{jobs\_matrix}[i][j]
#         \]
#     </div>
# </li>
#
# <li>🛠 Appliquer <b>l’algorithme de Johnson</b> sur chaque sous-problème à deux machines (Machine 1' et Machine 2').</li>
#
# <li>📈 Calculer le <b>makespan</b> de chaque séquence obtenue avec les temps de traitement originaux.</li>
#
#  <li>✅ Sélectionner la séquence qui minimise le <b>makespan</b>. Cette séquence est la <b>solution PPE</b>.</li>
# </ol>
#
# </div>
#

# In[8]:


def PPE(jobs_matrix):
    """
    Park, Pegden, Enscore Algorithm 1984

    The PPE algorithm is a heuristic for the Flow Shop Scheduling Problem (FSP)
    that creates subproblems by creating two imaginary machines.
    The two imaginary machines are created by summing the processing times of the jobs on two partitions of the machines.
    The algorithm then chooses the best sequence among the sequences
    found by solving the subproblems using Johnson's algorithm.
    """
    n_jobs = len(jobs_matrix)
    m_machines = len(jobs_matrix[0])

    best_time = float("inf")
    best_sequence = None

    for k in range(0, m_machines - 1):
        Pi = [[0, 0] for _ in range(n_jobs)]

        for i in range(0, n_jobs):
            Pi[i][0] = sum(
                jobs_matrix[i][j] * (m_machines - (j + 1) + 1) for j in range(0, k + 1)
            )
            Pi[i][1] = sum(
                jobs_matrix[i][j] * (m_machines - (j + 1) + 1)
                for j in range(k + 1, m_machines)
            )

        # Solve using Johnson's algorithm
        subproblem_sequence = johnson_2machine(Pi)

        # Calculate makespan
        makespan_k, _ = FlowShopScheduler.compute_makespan(
            subproblem_sequence, jobs_matrix
        )

        if makespan_k < best_time:
            best_time = makespan_k
            best_sequence = subproblem_sequence.copy()

    return best_sequence


# In[ ]:


# In[9]:


def Gupta(jobs_matrix):
    """
    Gupta algorithm 1971 / 1976

    The Gupta algorithm is a heuristic for the Flow Shop Scheduling Problem (FSP)
    that uses the slope index to give priorities to jobs to proceed from one machine to another.
    The algorithm then sequences the jobs in ascending order of the slope index.
    """
    n_jobs = len(jobs_matrix)
    m_machines = len(jobs_matrix[0])
    f = [0] * n_jobs

    for i in range(n_jobs):
        if jobs_matrix[i][0] - jobs_matrix[i][m_machines - 1] >= 0:
            signe = 1
        else:
            signe = -1

        # Find the minimum time between the sums of every two consecutive machines
        t = float("inf")
        for j in range(1, m_machines):
            if jobs_matrix[i][j] + jobs_matrix[i][j - 1] < t:
                t = jobs_matrix[i][j] + jobs_matrix[i][j - 1]

        f[i] = signe / t

    # Sort the jobs by the slope index in ascending order and the sum of the processing times on the machines
    sorted_f = sorted(
        range(len(f)), key=lambda k: (f[k], sum(jobs_matrix[k])), reverse=False
    )
    best_sequence = sorted_f.copy()

    return best_sequence


# <a id="variantes-de-neh"></a>
# ## <span style="color:#3498DB; font-size:1.7em;"> Variantes de l'Heuristique NEH </span>
#
# <div style="background-color:#E8F8FF; padding:15px; border-radius:8px; margin-bottom:20px; border-left:5px solid #3498DB; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#     <p style="color:#154360; font-size:1.2em;">
#         Cette section explore diverses variantes de l'heuristique <b>NEH</b>, considérée comme l'une des méthodes les plus performantes pour le problème de <b>flow shop de permutation</b>.
#         Les améliorations apportées à NEH modifient la méthode de classement des tâches avant l’étape d’insertion séquentielle ou introduisent des critères supplémentaires pour le <i>bris d’égalité</i> lors du choix de la meilleure position d’insertion.
#         Ces ajustements visent à <b>optimiser encore davantage la qualité des solutions</b> dans divers contextes de problèmes.
#     </p>
# </div>
#

# <a id="algorithme-prske"></a>
# ### <span style="color:#229954; font-size:1.6em;"> 📊 Algorithme PRSKE </span>
# <div style="background-color:#E8F8F5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #229954; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Description :</b>
# L’algorithme PRSKE est une heuristique avancée pour le <b>Flow Shop</b> exploitant des mesures statistiques pour améliorer l’ordonnancement. Il s’appuie sur trois indicateurs :
# </p>
#
# <ul style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li><b>Moyenne</b> (<i>AVG</i>) : Temps moyen de traitement d’une tâche.</li>
#     <li><b>Écart-type</b> (<i>STD</i>) : Mesure de la dispersion des temps de traitement.</li>
#     <li><b>Asymétrie</b> (<i>SKE</i>) : Indicateur de la distribution des temps de traitement.</li>
# </ul>
#
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# 🔹 En combinant ces trois statistiques, l’algorithme établit un score de priorité permettant de trier les tâches efficacement.
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Calcul du Score de Priorité :</b>
# </p>
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# Le score de priorité pour chaque tâche <i>i</i> est calculé comme suit :
# </p>
#
# <div style="background-color:#D1F2EB; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #148F77;">
# \[
# \text{Priorité}_i = \text{AVG}_i + \text{STD}_i + \text{SKE}_i
# \]
# </div>
#
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# où :
# <ul>
#     <li>\(\text{AVG}_i = \frac{1}{m} \sum_{j=1}^{m} p_{ij} \)</li>
#     <li>\(\text{STD}_i = \sqrt{\frac{1}{m-1} \sum_{j=1}^{m} (p_{ij} - \text{AVG}_i)^2}\)</li>
#     <li>\(\text{SKE}_i = \frac{1}{m} \sum_{j=1}^{m} \left(\frac{p_{ij} - \text{AVG}_i}{\text{STD}_i}\right)^3\)</li>
# </ul>
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Étapes de l’algorithme :</b>
# </p>
# <ol style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li>📊 Calculer la <b>moyenne</b> (AVG), l’<b>écart-type</b> (STD) et l’<b>asymétrie</b> (SKE) des temps de traitement pour chaque tâche.</li>
#     <li>🔢 Déterminer le <b>score de priorité</b> de chaque tâche à l’aide de la formule ci-dessus.</li>
#     <li>📌 Trier les tâches <b>par ordre décroissant</b> de leur score.</li>
#     <li>✅ L’ordre final obtenu représente la <b>séquence heuristique PRSKE</b>.</li>
# </ol>
#
# ---
#
# <p style="color:#154360; font-size:1.05em;">
# <b>💡 Note :</b> Pour des calculs statistiques efficaces, il est recommandé d'utiliser des bibliothèques comme <b>NumPy</b> pour manipuler les matrices de temps de traitement.
# </p>
#
# </div>
#

# In[10]:


def PRSKE(jobs_matrix):
    """
    PRSKE algorithm

    The PRSKE algorithm is a heuristic for the Flow Shop Scheduling Problem (FSP)
    that uses the average, standard deviation, and skewness of the processing times of the jobs to give priorities to the jobs.
    The algorithm then sequences the jobs in descending order of the priority.
    """
    n_jobs = len(jobs_matrix)
    m_machines = len(jobs_matrix[0])

    # Convert to numpy array for easier statistical calculations
    jobs_array = np.array(jobs_matrix)

    # Calculate statistics
    AVG = np.mean(jobs_array, axis=1)
    STD = np.std(jobs_array, axis=1, ddof=1)
    SKE = np.mean((jobs_array - AVG[:, None]) ** 3, axis=1) / (
        np.std(jobs_array, axis=1, ddof=1) ** 3
    )

    # Calculate order priority
    order = AVG + STD + SKE

    # Sort jobs by priority in descending order
    best_sequence = sorted(range(n_jobs), key=lambda k: order[k], reverse=True)

    return best_sequence


# <a id="heuristique-svd"></a>
# ### <span style="color:#16A085; font-size:1.6em;"> 🔍 Heuristique SVD (Décomposition en Valeurs Singulières) </span>
# <div style="background-color:#E8F8F5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #16A085; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Description :</b>
# L’heuristique basée sur la <b>SVD</b> (Décomposition en Valeurs Singulières) applique une technique de factorisation matricielle pour analyser et ordonner les tâches dans un <b>problème de flow shop</b>.
# Elle permet d’extraire les <i>composantes principales</i> des temps de traitement et d’identifier les tendances dominantes.
# Le <b>premier vecteur singulier gauche</b> est utilisé comme indicateur de priorité pour organiser les tâches efficacement.
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Étapes de l’algorithme :</b>
# </p>
# <ol style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li>📏 <b>Standardiser la matrice des temps de traitement</b> :
#         Transformer la matrice <i>A</i> afin que chaque machine ait une <b>moyenne de zéro</b> et un <b>écart-type unitaire</b>.
#         Cela empêche certaines machines de dominer l’analyse.
#     </li>
#     <br>
#
#  <li>📊 <b>Appliquer la Décomposition en Valeurs Singulières (SVD)</b> :
#         Décomposer la matrice <i>A</i> en trois matrices :
#         <div style="background-color:#DFF6FF; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
#         \[
#         A = U \Sigma V^T
#         \]
#         </div>
#         où :
#         <ul>
#             <li><b>U</b> est la matrice des vecteurs singuliers gauches.</li>
#             <li><b>Σ</b> est la matrice diagonale des valeurs singulières.</li>
#             <li><b>V</b> est la matrice des vecteurs singuliers droits.</li>
#         </ul>
#     </li>
#     <br>
#
#  <li>🎯 <b>Calculer les scores de priorité</b> :
#         Le premier vecteur singulier gauche (première colonne de <i>U</i>) est utilisé comme <b>score de priorité</b> :
#         <div style="background-color:#DFF6FF; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
#         \[
#         \text{Score}_i = U_{i1}
#         \]
#         </div>
#     </li>
#     <br>
#
# <li>📋 <b>Ordonner les tâches</b> :
#         Trier les tâches par <b>ordre croissant</b> de leur score de priorité.
#     </li>
#     <br>
# <li>✅ <b>Obtenir la séquence finale</b> :
#         L’ordre obtenu représente la séquence heuristique optimale basée sur la <b>SVD</b>.
#     </li>
# </ol>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.05em;">
# ⚠️ <b>Note :</b> La <b>standardisation</b> avant la SVD est essentielle pour éviter que les machines ayant des temps de traitement plus élevés ne faussent l’analyse.
# </p>
#
# </div>
#

# In[11]:


def svd_heuristic(jobs_matrix):
    """
    SVD-based heuristic for flow shop scheduling.

    This heuristic uses Singular Value Decomposition to extract the principal
    components of job processing patterns across machines. It captures the
    underlying structure in the processing time matrix and uses this to create
    a priority index for scheduling.
    """
    jobs_array = FlowShopScheduler.standardize_matrix(jobs_matrix)

    # Perform SVD
    U, S, Vt = np.linalg.svd(jobs_array, full_matrices=False)

    # Get the left singular vectors (U) corresponding to the largest singular value
    # as a priority measure. This vector captures the most significant pattern across jobs.
    priority_scores = U[:, 0]

    # Tuples of (job_index, score)
    job_scores = [(i, score) for i, score in enumerate(priority_scores)]

    # Sort jobs based on their scores (ascending order for the first singular vector)
    job_scores.sort(key=lambda x: x[1])

    # Extract just the job indices
    sequence = [job_idx for job_idx, _ in job_scores]

    return sequence


# <a id="heuristique-deigenvecteur"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> Heuristique d'Eigenvecteur </span>
# <div style="background-color:#E8F8F5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Description :</b>
# L’heuristique basée sur l’<i>eigenvecteur</i> applique les concepts de l'<b>analyse spectrale</b> et de la <b>théorie des graphes</b> pour déterminer un ordonnancement optimal des tâches dans un flow shop.
# Elle repose sur la construction d'une <b>matrice de similarité</b> entre les tâches, dont le <b>vecteur propre principal</b> fournit un classement permettant de générer une séquence efficace.
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Étapes de l’algorithme :</b>
# </p>
#
# <ol style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li>📊 <b>Standardiser la matrice des temps de traitement :</b>
#         La matrice des temps est normalisée afin que chaque machine contribue équitablement à l'analyse.</li>
#
# <li>🔗 <b>Construire la matrice de similarité :</b>
#         Définir une matrice \( S \) où chaque élément \( S_{ij} \) mesure la similarité entre la tâche \( i \) et \( j \).
#         Cette similarité peut être calculée à l'aide du <b>coefficient de corrélation</b> entre les vecteurs de temps de traitement des tâches.</li>
#
#  <li>🧩 <b>Calculer le vecteur propre principal :</b>
#         Extraire les <b>valeurs propres</b> et les <b>vecteurs propres</b> de la matrice \( S \).
#         Identifier le <i>vecteur propre principal</i> \( v \), qui est associé à la plus grande valeur propre.</li>
#
#  <li>📈 <b>Calculer les scores de priorité :</b>
#         Chaque tâche \( i \) reçoit un <b>score de priorité</b> correspondant à la composante \( v_i \) du vecteur propre principal.</li>
#
#  <li>📌 <b>Ordonner les tâches :</b>
#         Trier les tâches par ordre <b>ascendant</b> de leur score de priorité.</li>
#
# <li>✅ <b>Générer la séquence finale :</b>
#         La séquence triée des tâches constitue l'ordonnancement heuristique optimal.</li>
# </ol>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Formulation mathématique :</b>
# </p>
#
# <div style="background-color:#D5F5E3; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #1E8449;">
# \[
# S_{ij} = \max(0, \text{corr}(p_i, p_j))
# \]
# \[
# S v = \lambda_{\max} v
# \]
# </div>
#
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# où :
# <ul>
#     <li>\( S_{ij} \) est la similarité entre les tâches \( i \) et \( j \).</li>
#     <li>\( \text{corr}(p_i, p_j) \) est le coefficient de corrélation entre les vecteurs de temps de traitement.</li>
#     <li>\( v \) est le vecteur propre principal associé à la plus grande valeur propre \( \lambda_{\max} \).</li>
# </ul>
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Note :</b>
# L'idée clé est que les tâches aux profils similaires doivent être ordonnées ensemble.
# L'analyse spectrale permet d'extraire cette structure sous-jacente en s’appuyant sur les relations for
# µ

# In[12]:


def eigenvector_heuristic(jobs_matrix):
    """
    Eigenvector-based heuristic for flow shop scheduling.

    This approach constructs a job similarity matrix based on processing time patterns,
    then finds the principal eigenvector to determine job ordering. It's inspired by
    spectral ordering techniques from graph theory.
    """
    jobs_array = FlowShopScheduler.standardize_matrix(jobs_matrix)
    n_jobs = jobs_array.shape[0]

    # Calculate job similarity matrix (correlation-based)
    similarity = np.zeros((n_jobs, n_jobs))
    for i in range(n_jobs):
        for j in range(n_jobs):
            # Correlation coefficient between processing time patterns
            corr = np.corrcoef(jobs_array[i], jobs_array[j])[0, 1]
            similarity[i, j] = max(0, corr)  # Use only positive correlations

    # Compute the leading eigenvector of the similarity matrix (for the biggest eigen value)
    eigenvalues, eigenvectors = np.linalg.eigh(similarity)
    leading_eigenvector = eigenvectors[:, -1]  # Eigenvector with largest eigenvalue

    # Tuples of (job_index, eigenvector value)
    job_scores = [(i, score) for i, score in enumerate(leading_eigenvector)]

    # Sort jobs based on their scores (descending order)
    job_scores.sort(key=lambda x: x[1], reverse=False)

    # Extract just the job indices
    sequence = [job_idx for job_idx, _ in job_scores]

    return sequence


# <a id="variantes-de-neh"></a>
# ## <span style="color:#3498DB; font-size:1.7em;"> Variantes de l'Heuristique NEH </span>
#
# <div style="background-color:#E8F8FF; padding:15px; border-radius:8px; margin-bottom:20px; border-left:5px solid #3498DB; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#     <p style="color:#154360; font-size:1.2em;">
#         Cette section explore diverses variantes de l'heuristique <b>NEH</b>, considérée comme l'une des méthodes les plus performantes pour le problème de <b>flow shop de permutation</b>.
#         Les améliorations apportées à NEH modifient la méthode de classement des tâches avant l’étape d’insertion séquentielle ou introduisent des critères supplémentaires pour le <i>bris d’égalité</i> lors du choix de la meilleure position d’insertion.
#         Ces ajustements visent à <b>optimiser encore davantage la qualité des solutions</b> dans divers contextes de problèmes.
#     </p>
# </div>
#

# In[ ]:


# In[13]:


def neh_tbsmm(jobs_matrix):
    """
    Improved NEH heuristic with tie breaking based on mean completion time (TBSMM).

    Parameters:
        jobs_matrix (list of lists): Processing times; jobs_matrix[i][j] is the time of job i on machine j.

    Returns:
        best_sequence (list): The resulting optimal job sequence (list of job indices).
    """
    n = len(jobs_matrix)
    m = len(jobs_matrix[0])

    # Step 1: Calculate total processing time for each job and sort in descending order
    total_times = [(i, sum(jobs_matrix[i])) for i in range(n)]
    sorted_jobs = [
        job for job, _ in sorted(total_times, key=lambda x: x[1], reverse=True)
    ]

    # Step 2: Initialize the partial sequence with the first two jobs
    # Try both orders [job1, job2] and [job2, job1]
    first, second = sorted_jobs[0], sorted_jobs[1]
    candidates = []
    for seq in ([first, second], [second, first]):
        ms, comp_mat = FlowShopScheduler.compute_makespan(seq, jobs_matrix)
        avg_ct = Util.mean_completion_time(comp_mat)
        candidates.append((seq, ms, avg_ct))

    # Choose the candidate with minimum makespan; if tie, use tie breaking (least mean completion time)
    min_ms = min(candidate[1] for candidate in candidates)
    best_candidates = [cand for cand in candidates if cand[1] == min_ms]
    if len(best_candidates) > 1:
        best_candidate = min(best_candidates, key=lambda x: x[2])
    else:
        best_candidate = best_candidates[0]

    current_sequence = best_candidate[0]

    # Step 3: Iteratively insert each remaining job into the current sequence
    for job in sorted_jobs[2:]:
        insertion_candidates = []
        # Try inserting 'job' at every possible position in current_sequence
        for pos in range(len(current_sequence) + 1):
            candidate_seq = current_sequence[:pos] + [job] + current_sequence[pos:]
            ms, comp_mat = FlowShopScheduler.compute_makespan(
                candidate_seq, jobs_matrix
            )
            avg_ct = Util.mean_completion_time(comp_mat)
            insertion_candidates.append((candidate_seq, ms, avg_ct))

        # Select the candidate(s) with the minimum makespan
        min_ms = min(candidate[1] for candidate in insertion_candidates)
        best_insertion = [cand for cand in insertion_candidates if cand[1] == min_ms]
        # If a tie occurs, choose the one with the smallest mean completion time
        if len(best_insertion) > 1:
            best_candidate = min(best_insertion, key=lambda x: x[2])
        else:
            best_candidate = best_insertion[0]

        current_sequence = best_candidate[0]

    return current_sequence


# <a id="neh-avec-criteres-raes"></a>
# ### <span style="color:#16A085; font-size:1.6em;"> 🏭 NEH avec Critères RAES </span>
# <div style="background-color:#E8F6F3; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #16A085; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Description :</b>
# Cette version améliorée de l’algorithme <b>NEH</b> intègre un critère secondaire basé sur le <b>temps d’inactivité</b> pour départager les séquences ayant le même makespan. Inspiré par Rajendran (RAES), ce critère vise à optimiser l’utilisation des machines en réduisant les périodes d’attente inutiles.
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Calcul du Temps d’Inactivité :</b>
# </p>
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# Si une tâche \( i+1 \) termine sur la machine \( j \) avant que la tâche \( i \) ne se termine sur la machine \( j+1 \), alors un <b>temps d’inactivité</b> est enregistré sur \( j+1 \) :
# </p>
#
# <div style="background-color:#D5F5E3; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #1ABC9C;">
# \[
# I_{j+1} = \max(0, C_{i+1, j} - C_{i, j+1})
# \]
# </div>
#
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# où :
# <ul>
#     <li>\( C_{i+1, j} \) est le temps de fin de la tâche \( i+1 \) sur la machine \( j \).</li>
#     <li>\( C_{i, j+1} \) est le temps de fin de la tâche \( i \) sur la machine \( j+1 \).</li>
# </ul>
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Étapes de l’algorithme :</b>
# </p>
# <ol style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li>🔹 Appliquer <b>l’heuristique NEH</b> standard.</li>
#     <li>📝 Identifier les séquences ayant le <b>même makespan minimal</b>.</li>
#     <li>📊 Pour ces séquences, calculer le <b>temps d’inactivité total</b> :</li>
# </ol>
#
# <div style="background-color:#D5F5E3; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #1ABC9C;">
# \[
# I_{\text{total}} = \sum_{j=1}^{m-1} \sum_{i=1}^{n-1} I_{j+1}
# \]
# </div>
#
# <ol start="4" style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li>✅ Sélectionner la séquence qui <b>minimise simultanément</b> le makespan et \( I_{\text{total}} \).</li>
# </ol>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Objectif de NEH-RAES :</b>
# </p>
# <p style="color:#154360; font-size:1.05em;">
# En réduisant les temps d’inactivité, cette approche vise à améliorer <b>l’efficacité globale</b> du flow shop. Cela peut se traduire par une production plus fluide et une <b>réduction des coûts opérationnels</b> sur le long terme.
# </p>
#
# </div>
#

# In[14]:


def neh_raes(jobs_matrix):
    """
    NEH with Rajendran's RAES criteria.
    Uses additional tie-breaking mechanism based on idle time.
    """
    m = len(jobs_matrix[0])
    total_times = [(i, sum(job)) for i, job in enumerate(jobs_matrix)]
    total_times.sort(key=lambda x: x[1], reverse=True)

    sequence = []
    for idx, _ in total_times:
        best_seq = None
        best_makespan = float("inf")
        best_idle_time = float("inf")

        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, comp_times = FlowShopScheduler.compute_makespan(
                candidate, jobs_matrix
            )

            # Calculate idle time as a secondary criterion
            idle_time = 0
            if len(candidate) > 1:
                # Calculate idle time from completion times
                for j in range(1, m):
                    for i in range(1, len(candidate)):
                        if comp_times[i - 1][j] < comp_times[i][j - 1]:
                            idle_time += comp_times[i][j - 1] - comp_times[i - 1][j]

            if mspan < best_makespan or (
                mspan == best_makespan and idle_time < best_idle_time
            ):
                best_makespan = mspan
                best_idle_time = idle_time
                best_seq = candidate

        sequence = best_seq

    return sequence


# <a id="heuristique-de-variance-neh"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> Heuristique de Variance NEH ("Ham") </span>
# <div style="background-color:#E8F8F5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Description :</b>
# Cette variante de <b>NEH</b>, parfois appelée <b>"Ham"</b>, ajuste le critère de priorité initial en classant les tâches selon la <b>variance</b> de leurs temps de traitement sur les machines.
# L'idée est que les tâches avec des temps de traitement **plus équilibrés** (faible variance) sont mieux positionnées pour **réduire le makespan** en évitant les goulots d’étranglement.
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Étape 1 : Calcul de la Variance du Temps de Traitement</b>
# </p>
# <p style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
# Pour chaque tâche \( i \), la <b>variance</b> \( V_i \) est définie comme :
# </p>
#
# <div style="background-color:#DFF6FF; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
# \[
# V_i = \frac{1}{m} \sum_{j=1}^{m} (p_{ij} - \bar{p}_i)^2
# \]
# </div>
#
# <p style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
# où :
# <ul>
#     <li>\( p_{ij} \) est le temps de traitement de la tâche \( i \) sur la machine \( j \).</li>
#     <li>\( \bar{p}_i \) est le <b>temps de traitement moyen</b> de la tâche \( i \) sur toutes les machines :</li>
# </ul>
# </p>
#
# <div style="background-color:#DFF6FF; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
# \[
# \bar{p}_i = \frac{1}{m} \sum_{j=1}^{m} p_{ij}
# \]
# </div>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Étape 2 : Classement des Tâches par Variance</b>
# </p>
# <ul style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li>🔹 Trier les tâches par <b>ordre croissant</b> de leur variance \( V_i \).</li>
#     <li>📊 Les tâches avec la <b>variance la plus faible</b> (temps plus équilibrés) sont classées en premier.</li>
# </ul>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Étape 3 : Insertion Séquentielle NEH</b>
# </p>
# <ol style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li>📌 Utiliser l’ordre des tâches basé sur la variance.</li>
#     <li>📈 Insérer les tâches une à une en cherchant la <b>meilleure position</b> qui minimise le makespan.</li>
#     <li>🔄 Répéter jusqu’à ce que toutes les tâches soient insérées.</li>
# </ol>
#
# </div>
#

# In[15]:


def neh_var_heuristic(jobs_matrix):
    """
    An invented variant labeled "Ham" (using processing–time variance as a ranking criterion).
    The idea: jobs with lower variance (more "balanced" processing) are scheduled earlier.
    (Inspired by NEH but with a twist.)
    """

    def var(job):
        mean = sum(job) / len(job)
        return sum((p - mean) ** 2 for p in job) / len(job)

    indices = list(range(len(jobs_matrix)))
    indices.sort(key=lambda i: var(jobs_matrix[i]))

    sequence = []
    for idx in indices:
        best_seq = None
        best_makespan = math.inf
        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, _ = FlowShopScheduler.compute_makespan(candidate, jobs_matrix)
            if mspan < best_makespan:
                best_makespan = mspan
                best_seq = candidate
        sequence = best_seq
    return sequence


# <a id="neh-kk1-et-kk2"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> NEH KK1 et KK2 (Kalczynski-Kamburowski) </span>
# <div style="background-color:#ECFDF5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Description :</b>
# Les variantes <b>NEH KK1</b> et <b>NEH KK2</b> sont des adaptations avancées de l’heuristique <b>NEH</b>, proposées par Kalczynski et Kamburowski.
# Elles utilisent différentes règles de priorité initiale qui prennent en compte :
# <ul>
#     <li>📌 L'importance des <b>première</b> et <b>dernière</b> machines.</li>
#     <li>📌 Le <b>temps total</b> des tâches sur les machines intermédiaires.</li>
# </ul>
# L'objectif est d’améliorer la séquence initiale pour obtenir un meilleur ordonnancement que le simple tri par <b>temps total</b> utilisé dans NEH standard.
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Règles de Priorité KK1 et KK2 :</b>
# </p>
#
# <div style="background-color:#DFF6FF; padding:12px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
# 📌 <b>NEH KK1 :</b> Cette règle donne plus de poids à la dernière machine.
# La priorité d'une tâche \( i \) est calculée par :
# \[
# \text{Priorité}_{i, KK1} = w_1 \times p_{i1} + w_2 \times \sum_{j=2}^{m-1} p_{ij} + w_3 \times p_{im}
# \]
# où :
# <ul>
#     <li>\( p_{ij} \) est le temps de traitement de la tâche \( i \) sur la machine \( j \).</li>
#     <li>Les poids sont définis par un paramètre \( \alpha = 0.4 \) :
#         \[
#         w_1 = \frac{\alpha}{2(1-\alpha)}, \quad
#         w_2 = \frac{1-3\alpha}{2(1-\alpha)}, \quad
#         w_3 = 1.0
#         \]
#     </li>
# </ul>
# </div>
#
# <div style="background-color:#DFF6FF; padding:12px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
# 📌 <b>NEH KK2 :</b> Cette variante met plus d'importance sur la <b>première machine</b>.
# La priorité est donnée par :
# \[
# \text{Priorité}_{i, KK2} = w'_1 \times p_{i1} + w'_2 \times \sum_{j=2}^{m-1} p_{ij} + w'_3 \times p_{im}
# \]
# où les poids sont :
# \[
# w'_1 = 1.0, \quad
# w'_2 = \frac{1-3\alpha}{2(1-\alpha)}, \quad
# w'_3 = \frac{\alpha}{2(1-\alpha)}
# \]
# </div>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Processus d’Ordonnancement NEH KK1 et KK2 :</b>
# </p>
#
# <ol style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li>📊 <b>Calculer les priorités KK1 ou KK2</b> : Pour chaque tâche, utiliser la formule adaptée.</li>
#     <li>🔹 <b>Classer les tâches</b> : Trier par ordre décroissant de priorité.</li>
#     <li>📝 <b>Insertion séquentielle NEH</b> : Insérer chaque tâche dans la séquence optimale en minimisant le <b>makespan</b>.</li>
# </ol>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Remarque :</b>
# Le choix entre KK1 et KK2 ainsi que le réglage de \( \alpha \) influencent les performances selon le <b>nombre de machines</b> et la <b>distribution des temps</b>.
# Expérimenter avec ces paramètres peut aider à optimiser l'ordonnancement.
# </p>
#
# </div>
#

# In[16]:


def neh_kk1(jobs_matrix):
    """
    NEH variant with different initial priority rule (Kalczynski-Kamburowski).
    Uses weighted processing times focusing on first and last machines.
    """
    n = len(jobs_matrix)
    m = len(jobs_matrix[0])

    # KK1 priority rule - weighted sum of processing times with emphasis on
    # the first and last machines
    alpha = 0.4  # Common parameter from literature
    w1 = alpha / (2 * (1 - alpha))
    w2 = (1 - 3 * alpha) / (2 * (1 - alpha))
    w3 = 1.0

    priorities = []
    for i, job in enumerate(jobs_matrix):
        if m == 1:
            priority = job[0]
        elif m == 2:
            priority = w1 * job[0] + w3 * job[1]
        else:
            priority = w1 * job[0] + w2 * sum(job[1:-1]) + w3 * job[-1]
        priorities.append((i, priority))

    # Sort jobs in descending order of priority
    priorities.sort(key=lambda x: x[1], reverse=True)

    sequence = []
    for idx, _ in priorities:
        best_seq = None
        best_makespan = float("inf")

        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, _ = FlowShopScheduler.compute_makespan(candidate, jobs_matrix)
            if mspan < best_makespan:
                best_makespan = mspan
                best_seq = candidate

        sequence = best_seq

    return sequence


def neh_kk2(jobs_matrix):
    """
    NEH variant with Kalczynski-Kamburowski alternative priority rule (KK2).
    Uses different weighted scheme focusing on first and last machines.
    """
    n = len(jobs_matrix)
    m = len(jobs_matrix[0])

    # KK2 priority rule with different weights
    alpha = 0.4  # Common parameter from literature
    w1 = 1.0
    w2 = (1 - 3 * alpha) / (2 * (1 - alpha))
    w3 = alpha / (2 * (1 - alpha))

    priorities = []
    for i, job in enumerate(jobs_matrix):
        if m == 1:
            priority = job[0]
        elif m == 2:
            priority = w1 * job[0] + w3 * job[1]
        else:
            priority = w1 * job[0] + w2 * sum(job[1:-1]) + w3 * job[-1]
        priorities.append((i, priority))

    # Sort jobs in descending order of priority
    priorities.sort(key=lambda x: x[1], reverse=True)

    sequence = []
    for idx, _ in priorities:
        best_seq = None
        best_makespan = float("inf")

        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, _ = FlowShopScheduler.compute_makespan(candidate, jobs_matrix)
            if mspan < best_makespan:
                best_makespan = mspan
                best_seq = candidate

        sequence = best_seq

    return sequence


# <a id="neh-avec-la-regle-de-rajendran"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> NEH avec la Règle de Rajendran </span>
# <div style="background-color:#E8F8F5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#145A32; font-size:1.1em;">
# 📌 <b>Description :</b>
# Cette variante de l’algorithme <b>NEH</b> utilise une <b>pondération progressive</b> pour établir l’ordre initial des tâches.
# Contrairement à la version standard qui classe selon le temps total de traitement, cette approche accorde plus de poids aux étapes **ultérieures du processus**.
# L’objectif est de réduire l'impact des retards sur les **machines finales**, qui influencent davantage le <b>makespan</b>.
# </p>
#
# ---
#
# <p style="color:#145A32; font-size:1.1em;">
# 📌 <b>Calcul de la Priorité de Rajendran :</b>
# </p>
# <p style="color:#145A32; font-size:1.05em; padding-left:20px;">
# Chaque tâche \( i \) se voit attribuer une priorité calculée comme suit :
# </p>
#
# <div style="background-color:#DFF6FF; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
# \[
# \text{Priorité}_{i, \text{Rajendran}} = \sum_{j=0}^{m-1} (j+1) \times p_{ij}
# \]
# </div>
#
# <p style="color:#145A32; font-size:1.05em; padding-left:20px;">
# où :
# <ul>
#     <li>\( m \) est le nombre de machines.</li>
#     <li>\( p_{ij} \) est le temps de traitement de la tâche \( i \) sur la machine \( j \).</li>
#     <li>Les <b>poids</b> sont proportionnels à l’<b>indice de la machine</b> (\( j+1 \)), ce qui favorise les étapes tardives du process.</li>
# </ul>
# </p>
#
# ---
#
# <p style="color:#145A32; font-size:1.1em;">
# 📌 <b>Processus d'Ordonnancement NEH avec Rajendran :</b>
# </p>
# <ol style="color:#145A32; font-size:1.05em; padding-left:20px;">
#     <li> <b>Calculer les priorités de Rajendran</b> : Évaluer la priorité de chaque tâche en utilisant la formule ci-dessus.</li>
#     <li><b>Classer les tâches</b> : Trier par **ordre décroissant** de priorité.</li>
#     <li> <b>Insertion séquentielle NEH</b> : Construire la séquence en insérant les tâches **une par une**, à la position minimisant le **makespan**.</li>
# </ol>
#
#
# </div>
#

# In[17]:


def neh_raj(jobs_matrix):
    """
    NEH variant with Rajendran's priority rule.
    Weighs jobs based on position of machines in the process.
    """
    n = len(jobs_matrix)
    m = len(jobs_matrix[0])

    priorities = []
    for i, job in enumerate(jobs_matrix):
        # Calculate weighted sum where weights increase with machine index
        priority = sum((j + 1) * job[j] for j in range(m))
        priorities.append((i, priority))

    # Sort jobs in descending order of priority
    priorities.sort(key=lambda x: x[1], reverse=True)

    sequence = []
    for idx, _ in priorities:
        best_seq = None
        best_makespan = float("inf")

        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, _ = FlowShopScheduler.compute_makespan(candidate, jobs_matrix)
            if mspan < best_makespan:
                best_makespan = mspan
                best_seq = candidate

        sequence = best_seq

    return sequence


# <a id="neh-avec-la-regle-de-dong"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> NEH avec la Règle de Dong </span>
# <div style="background-color:#ECFDF5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Description :</b>
# La variante <b>NEH avec la règle de Dong</b> modifie la manière dont les priorités initiales des tâches sont établies avant l’<b>insertion séquentielle NEH</b>.
# Elle pondère davantage les <b>machines du début du flow shop</b>, cherchant à équilibrer la <b>charge de travail</b> et éviter la **propagation des retards</b>.
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Règle de Priorité de Dong :</b>
# </p>
# <p style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
# Pour une tâche \( i \) dans un flow shop à \( m \) machines, la priorité de Dong est calculée comme suit :
# </p>
#
# <div style="background-color:#DFF6FF; padding:12px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
# \[
# \text{Priorité}_{i, \text{Dong}} = \left( \sum_{j=0}^{m-1} p_{ij} \right) + \frac{1}{m} \times \left( \sum_{j=0}^{m-1} (m-j) \times p_{ij} \right)
# \]
# </div>
#
# <p style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
# 🔹 Le <b>premier terme</b> représente le <b>temps de traitement total</b> de la tâche sur toutes les machines.
# 🔹 Le <b>deuxième terme</b> est une <b>somme pondérée</b>, où les poids <b>diminuent linéairement</b> avec l’index de la machine.
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Processus d’ordonnancement NEH avec la Règle de Dong :</b>
# </p>
# <ol style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li><b>Calculer la priorité de Dong</b> pour chaque tâche avec la formule ci-dessus.</li>
#     <li><b>Classer les tâches</b> en <b>ordre décroissant</b> de leur priorité.</li>
#     <li><b>Appliquer l’insertion NEH</b> :
#         <ul>
#             <li>Insérer chaque tâche <b>dans la séquence en construction</b>.</li>
#             <li>À chaque étape, tester toutes les positions possibles.</li>
#             <li>Choisir la position qui <b>minimise le makespan**.</li>
#         </ul>
#     </li>
# </ol>
#
#
# </div>
#

# In[18]:


def neh_dong(jobs_matrix):
    """
    NEH variant with Dong's priority rule.
    Uses weighted processing times based on job slack time between machines.
    """
    n = len(jobs_matrix)
    m = len(jobs_matrix[0])

    # Calculate slack times between machines
    priorities = []
    for i, job in enumerate(jobs_matrix):
        # Sum of processing times
        sum_p = sum(job)

        # Calculate decreasing weights based on position
        weighted_sum = 0
        for j in range(m):
            weight = m - j  # Higher weight for earlier machines
            weighted_sum += weight * job[j]

        # Final priority is combination of total time and weighted position
        priority = sum_p + weighted_sum / m
        priorities.append((i, priority))

    # Sort jobs in descending order of priority
    priorities.sort(key=lambda x: x[1], reverse=True)

    sequence = []
    for idx, _ in priorities:
        best_seq = None
        best_makespan = float("inf")

        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, _ = FlowShopScheduler.compute_makespan(candidate, jobs_matrix)
            if mspan < best_makespan:
                best_makespan = mspan
                best_seq = candidate

        sequence = best_seq

    return sequence


# <a id="neh-avec-la-regle-trapezoidale"></a>
# ### <span style="color:#27AE60; font-size:1.6em;"> NEH avec la Règle Trapézoïdale </span>
# <div style="background-color:#ECFDF5; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #27AE60; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Description :</b>
# La variante NEH avec la <i>règle de priorité trapézoïdale</i> ajuste la priorité des tâches en pondérant leurs temps de traitement selon un schéma trapézoïdal.
# Contrairement aux règles de Dong ou Rajendran, qui privilégient respectivement les premières ou dernières machines, cette approche met l'accent sur les <b>machines centrales</b>, supposant qu'elles ont un impact critique sur le <i>makespan</i> et le débit global.
# </p>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Règle de Priorité Trapézoïdale :</b>
# </p>
#
# <ul style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li>📊 <b>Calcul des Poids Trapézoïdaux :</b>
#         Les poids sont attribués aux machines selon leur position dans le <i>flow shop</i> :
#     </li>
# </ul>
#
# <div style="background-color:#DFF6FF; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
# \[
# w_j =
# \begin{cases}
# 1 + \frac{j}{m/2}, & \text{si } j < \frac{m}{2} \quad \text{(poids croissants)} \\
# 2 - \frac{j - m/2}{m/2}, & \text{si } j \geq \frac{m}{2} \quad \text{(poids décroissants)}
# \end{cases}
# \]
# </div>
#
# <ul style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li>📌 <b>Calcul de la Priorité :</b>
#         Pour chaque tâche <i>i</i>, sa priorité est déterminée par la somme pondérée des temps de traitement :
#     </li>
# </ul>
#
# <div style="background-color:#DFF6FF; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #2980B9;">
# \[
# \text{Priorité}_{i, \text{Trapézoïdale}} = \sum_{j=0}^{m-1} w_j \times p_{ij}
# \]
# </div>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Processus d'Ordonnancement NEH avec Règle Trapézoïdale :</b>
# </p>
#
# <ol style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
#     <li>🟢 <b>Calculer les Priorités Trapézoïdales</b> : Déterminer la priorité de chaque tâche en appliquant les poids définis.</li>
#     <li>📋 <b>Classer les Tâches</b> : Trier les tâches par <b>ordre décroissant</b> de leur priorité.</li>
#     <li>📌 <b>Insertion Séquentielle NEH</b> : Insérer les tâches dans la séquence optimale afin de minimiser le <i>makespan</i>.</li>
# </ol>
#
# ---
#
# <p style="color:#1B4F72; font-size:1.1em;">
# 📌 <b>Objectif de la Règle Trapézoïdale :</b>
# </p>
#
# <p style="color:#1B4F72; font-size:1.05em; padding-left:20px;">
# L’hypothèse sous-jacente est que les machines <b>centrales</b> d’un <i>flow shop</i> sont souvent plus critiques pour <b>éviter les goulots d’étranglement</b> et <b>optimiser le débit</b>.
# Cette approche permet de réduire l'impact des opérations intermédiaires et d'améliorer potentiellement l'efficacité globale de l'ordonnancement.
# </p>
#
# </div>
#

# In[19]:


def neh_trapezoidal(jobs_matrix):
    """
    NEH variant with trapezoidal priority rule.
    Assigns weights in a trapezoidal pattern, emphasizing middle machines.
    """
    n = len(jobs_matrix)
    m = len(jobs_matrix[0])

    # Trapezoidal weights
    priorities = []
    for i, job in enumerate(jobs_matrix):
        priority = 0
        for j in range(m):
            # Trapezoidal weight calculation - higher weights in the middle
            if j < m / 2:
                weight = 1 + j / (m / 2)  # Increasing weights
            else:
                weight = 2 - (j - m / 2) / (m / 2)  # Decreasing weights
            priority += weight * job[j]
        priorities.append((i, priority))

    # Sort jobs in descending order of priority
    priorities.sort(key=lambda x: x[1], reverse=True)

    sequence = []
    for idx, _ in priorities:
        best_seq = None
        best_makespan = float("inf")

        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, _ = FlowShopScheduler.compute_makespan(candidate, jobs_matrix)
            if mspan < best_makespan:
                best_makespan = mspan
                best_seq = candidate

        sequence = best_seq

    return sequence


# <a id="neh-avec-standardisation"></a>
# ### <span style="color:#229954; font-size:1.6em;"> NEH avec Standardisation des Temps de Traitement </span>
# <div style="background-color:#E8F6F3; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #229954; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Description :</b>
# La variante <i>NEH avec standardisation</i> est une adaptation de l’heuristique NEH classique.
# Elle <b>réduit l'influence des machines ayant des échelles de temps très différentes</b> en transformant les temps de traitement en <i>valeurs standardisées</i>.
# Cela permet une <b>comparaison plus équitable</b> des tâches et une meilleure optimisation du <i>makespan</i>.
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>1. Standardisation de la Matrice des Temps de Traitement :</b>
# </p>
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# Pour chaque machine \( j \), on standardise les temps de traitement \( p_{ij} \) de chaque tâche \( i \) en utilisant la moyenne \( \mu_j \) et l’écart-type \( \sigma_j \) :
# </p>
#
# <div style="background-color:#D5F5E3; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #1E8449;">
# \[
# p'_{ij} = \frac{p_{ij} - \mu_j}{\sigma_j}
# \]
# </div>
#
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# Cette transformation assure que chaque machine a une <b>moyenne de zéro</b> et un <b>écart-type unitaire</b>, rendant les valeurs comparables.
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>2. Calcul du Temps Standardisé Total :</b>
# </p>
#
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# Pour chaque tâche \( i \), on calcule la somme des temps standardisés sur toutes les machines :
# </p>
#
# <div style="background-color:#D5F5E3; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #1E8449;">
# \[
# \text{Temps Standardisé Total}_i = \sum_{j=1}^{m} p'_{ij}
# \]
# </div>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>3. Classement des Tâches :</b>
# </p>
# <ol style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li>Trier les tâches par <b>ordre décroissant</b> de leur <i>temps standardisé total</i>.</li>
#     <li>Les tâches avec le score le plus élevé sont <b>priorisées</b>.</li>
# </ol>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>4. Insertion Séquentielle NEH :</b>
# </p>
# <p style="color:#154360; font-size:1.05em; padding-left:20px;">
# L’ordre des tâches obtenu est utilisé pour le <i>processus d’insertion NEH</i>.
# À chaque insertion, on teste toutes les positions possibles et on choisit celle qui minimise le <b>makespan</b>.
# </p>
#
#
# </div>
#

# In[20]:


def neh_std(jobs_matrix):
    """
    NEH variant using standardized processing times before sorting.
    Helps to normalize the influence of different machines.
    """
    n = len(jobs_matrix)
    m = len(jobs_matrix[0])

    # Standardize the job matrix to reduce machine-specific biases
    std_matrix = FlowShopScheduler.standardize_matrix(jobs_matrix)

    # Calculate total standardized processing time
    priorities = [(i, sum(std_matrix[i])) for i in range(n)]

    # Sort jobs in descending order of priority
    priorities.sort(key=lambda x: x[1], reverse=True)

    sequence = []
    for idx, _ in priorities:
        best_seq = None
        best_makespan = float("inf")

        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, _ = FlowShopScheduler.compute_makespan(candidate, jobs_matrix)
            if mspan < best_makespan:
                best_makespan = mspan
                best_seq = candidate

        sequence = best_seq

    return sequence


# <a id="neh-avec-lindice-de-palmer"></a>
# ### <span style="color:#16A085; font-size:1.6em;">NEH avec l'Indice de Pente de Palmer </span>
# <div style="background-color:#E8F6F3; padding:15px; border-radius:8px; margin-bottom:15px; border-left:5px solid #16A085; box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);">
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Description :</b>
# Cette variante de l’algorithme <b>NEH</b> utilise l’<b>indice de pente de Palmer</b> pour déterminer l’ordre initial des tâches avant d'appliquer le processus d'<i>insertion séquentielle</i> de NEH.
# L'objectif est d'<b>anticiper et minimiser</b> les <i>goulots d’étranglement</i> potentiels en favorisant les tâches dont les temps de traitement augmentent au fil des machines.
# </p>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Utilisation de l'Indice de Pente de Palmer :</b>
# </p>
#
# <ul style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li> <b>Calculer l’indice de pente :</b>
#         Pour chaque tâche <i>i</i>, l’indice de pente <i>S<sub>i</sub></i> est calculé selon :
#     </li>
# </ul>
#
# <div style="background-color:#D1F2EB; padding:10px; border-radius:5px; margin:10px 20px; border-left:3px solid #138D75;">
# \[
# S_i = \sum_{j=1}^{m} (2j - m - 1) \times p_{ij}
# \]
# </div>
#
# <ul style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li>où :
#         <ul>
#             <li><i>m</i> est le nombre total de machines.</li>
#             <li><i>p<sub>ij</sub></i> représente le temps de traitement de la tâche <i>i</i> sur la machine <i>j</i>.</li>
#         </ul>
#     </li>
# </ul>
#
# ---
#
# <p style="color:#154360; font-size:1.1em;">
# 📌 <b>Étapes de l'algorithme :</b>
# </p>
#
# <ol style="color:#154360; font-size:1.05em; padding-left:20px;">
#     <li> <b>Classer les tâches</b> selon l’indice de pente de Palmer (ordre décroissant).</li>
#     <li> <b>Ordonnancement initial</b> basé sur ces indices.</li>
#     <li> <b>Insertion séquentielle NEH</b> : Ajouter chaque tâche à la meilleure position possible pour minimiser le <i>makespan</i>.</li>
# </ol>
#
# </div>
#

# In[21]:


def neh_palmer(jobs_matrix):
    """
    NEH variant using Palmer's slope index for initial ordering.
    Favors jobs with increasing processing times across machines.
    """
    n = len(jobs_matrix)
    m = len(jobs_matrix[0])

    # Calculate Palmer's slope index
    priorities = []
    for i, job in enumerate(jobs_matrix):
        slope_index = 0
        for j in range(m):
            # Slope weight increases from negative to positive
            slope_weight = 2 * (j + 1) - m - 1
            slope_index += slope_weight * job[j]
        priorities.append((i, slope_index))

    # Sort jobs in descending order of priority
    priorities.sort(key=lambda x: x[1], reverse=True)

    sequence = []
    for idx, _ in priorities:
        best_seq = None
        best_makespan = float("inf")

        for pos in range(len(sequence) + 1):
            candidate = sequence[:pos] + [idx] + sequence[pos:]
            mspan, _ = FlowShopScheduler.compute_makespan(candidate, jobs_matrix)
            if mspan < best_makespan:
                best_makespan = mspan
                best_seq = candidate

        sequence = best_seq

    return sequence


# <details>
#   <summary style="color:#E74C3C; font-size:1.7em;" ><b>Afficher/Masquer la Table des Instances de Problèmes de Flow Shop</b></summary>
#   <div style="background-color:#FAF3E0; padding:15px; border-radius:5px; margin-bottom:20px; border: 2px solid #E59866;">
#     <h2 style="color:#E74C3C;">Instances de Problèmes de Flow Shop</h2>
#     <p style="color:#2C3E50;">
#       Cette table présente un ensemble d'instances de problèmes de Flow Shop. Chaque instance est définie par le nombre de tâches (n_jobs), le nombre de machines (n_machines), le makespan optimal connu (optimal), et une graine aléatoire (seed) pour la reproductibilité.
#     </p>
#     <table style="width:100%; border-collapse: collapse; margin-top: 10px;">
#       <thead style="background-color:#E59866; color:white;">
#         <tr>
#           <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">Index</th>
#           <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">Nombre de Tâches</th>
#           <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">Nombre de Machines</th>
#           <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">Makespan de Tailard</th>
#           <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">Graine (Seed)</th>
#         </tr>
#       </thead>
#       <tbody>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">1</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1278</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">873654221</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">2</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1359</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">379008056</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">3</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1081</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1866992158</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">4</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1293</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">216771124</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1235</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">495070989</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">6</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1195</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">402959317</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">7</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1234</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1369363414</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">8</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1206</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2021925980</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">9</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1230</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">573109518</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1108</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">88325120</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">11</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1582</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">587595453</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">12</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1659</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1401007982</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">13</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1496</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">873136276</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">14</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1377</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">268827376</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">15</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1419</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1634173168</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">16</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1397</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">691823909</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">17</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1484</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">73807235</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">18</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1538</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1273398721</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">19</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1593</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2065119309</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1591</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1672900551</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">21</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2297</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">479340445</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">22</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2099</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">268827376</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">23</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2326</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1958948863</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">24</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2223</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">918272953</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">25</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2291</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">555010963</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">26</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2226</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2010851491</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">27</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2273</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1519833303</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">28</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2200</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1748670931</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">29</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2237</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1923497586</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">30</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2178</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1829909967</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">31</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2724</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1328042058</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">32</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2834</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">200382020</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">33</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2621</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">496319842</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">34</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2751</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1203030903</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">35</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2863</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1730708564</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">36</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2829</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">450926852</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">37</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2725</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1303135678</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">38</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2683</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1273398721</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">39</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2552</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">587288402</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">40</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2782</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">248421594</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">41</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2991</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1958948863</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">42</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2867</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">575633267</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">43</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2839</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">655816003</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">44</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3063</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1977864101</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">45</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2976</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">93805469</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">46</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3006</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1803345551</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">47</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3093</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">49612559</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">48</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3037</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1899802599</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">49</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2897</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2013025619</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3065</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">578962478</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">51</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3850</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1539989115</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">52</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3704</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">691823909</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">53</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3603</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">655816003</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">54</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3733</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1315102446</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">55</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3574</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1949668355</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">56</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3679</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1923497586</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">57</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3704</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1805594913</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">58</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3691</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1861070898</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">59</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3670</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">715643788</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">60</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">50</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">3756</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">464843328</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">61</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5493</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">896678084</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">62</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5268</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1179439976</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">63</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5175</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1122278347</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">64</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5014</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">416756875</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">65</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5250</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">267829958</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">66</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5135</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1835213917</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">67</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5246</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1328833962</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">68</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5094</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1418570761</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">69</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5448</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">161033112</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">70</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5322</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">304212574</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">71</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5770</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1539989115</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">72</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5349</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">655816003</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">73</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5676</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">960914243</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">74</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5781</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1915696806</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">75</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5467</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2013025619</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">76</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5303</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1168140026</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">77</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5595</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1923497586</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">78</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5617</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">167698528</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">79</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5871</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1528387973</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">80</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">10</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">5845</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">993794175</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">81</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6202</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">450926852</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">82</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6183</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1462772409</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">83</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6252</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1021685265</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">84</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6254</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">83696007</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">85</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6314</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">508154254</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">86</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6331</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1861070898</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">87</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6286</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">26482542</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">88</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6327</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">444956424</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">89</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6225</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2115448041</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">90</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6252</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1021685265</td>
#         </tr>
#          <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">91</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6225</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2115448041</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">92</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6252</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1021685265</td>
#         </tr>
#             <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">93</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6225</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2115448041</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">94</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6252</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1021685265</td>
#         </tr>
#             <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">95</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6225</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2115448041</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">96</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6252</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1021685265</td>
#         </tr>
#             <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">97</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6225</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2115448041</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">98</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6252</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1021685265</td>
#         </tr>
#             <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">99</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6225</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">2115448041</td>
#         </tr>
#         <tr>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">100</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">20</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">6252</td>
#           <td style="padding: 8px; border: 1px solid #ddd;">1021685265</td>
#         </tr>
#       </tbody>
#     </table>
#   </div>
# </details>

# In[22]:


instances = [
    {"n_jobs": 20, "n_machines": 5, "optimal": 1278, "seed": 873654221},
    {"n_jobs": 20, "n_machines": 5, "optimal": 1359, "seed": 379008056},
    {"n_jobs": 20, "n_machines": 5, "optimal": 1081, "seed": 1866992158},
    {"n_jobs": 20, "n_machines": 5, "optimal": 1293, "seed": 216771124},
    {"n_jobs": 20, "n_machines": 5, "optimal": 1235, "seed": 495070989},
    {"n_jobs": 20, "n_machines": 5, "optimal": 1195, "seed": 402959317},
    {"n_jobs": 20, "n_machines": 5, "optimal": 1234, "seed": 1369363414},
    {"n_jobs": 20, "n_machines": 5, "optimal": 1206, "seed": 2021925980},
    {"n_jobs": 20, "n_machines": 5, "optimal": 1230, "seed": 573109518},
    {"n_jobs": 20, "n_machines": 5, "optimal": 1108, "seed": 88325120},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1582, "seed": 587595453},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1659, "seed": 1401007982},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1496, "seed": 873136276},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1377, "seed": 268827376},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1419, "seed": 1634173168},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1397, "seed": 691823909},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1484, "seed": 73807235},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1538, "seed": 1273398721},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1593, "seed": 2065119309},
    {"n_jobs": 20, "n_machines": 10, "optimal": 1591, "seed": 1672900551},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2297, "seed": 479340445},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2099, "seed": 268827376},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2326, "seed": 1958948863},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2223, "seed": 918272953},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2291, "seed": 555010963},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2226, "seed": 2010851491},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2273, "seed": 1519833303},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2200, "seed": 1748670931},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2237, "seed": 1923497586},
    {"n_jobs": 20, "n_machines": 20, "optimal": 2178, "seed": 1829909967},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2724, "seed": 1328042058},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2834, "seed": 200382020},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2621, "seed": 496319842},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2751, "seed": 1203030903},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2863, "seed": 1730708564},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2829, "seed": 450926852},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2725, "seed": 1303135678},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2683, "seed": 1273398721},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2552, "seed": 587288402},
    {"n_jobs": 50, "n_machines": 5, "optimal": 2782, "seed": 248421594},
    {"n_jobs": 50, "n_machines": 10, "optimal": 2991, "seed": 1958948863},
    {"n_jobs": 50, "n_machines": 10, "optimal": 2867, "seed": 575633267},
    {"n_jobs": 50, "n_machines": 10, "optimal": 2839, "seed": 655816003},
    {"n_jobs": 50, "n_machines": 10, "optimal": 3063, "seed": 1977864101},
    {"n_jobs": 50, "n_machines": 10, "optimal": 2976, "seed": 93805469},
    {"n_jobs": 50, "n_machines": 10, "optimal": 3006, "seed": 1803345551},
    {"n_jobs": 50, "n_machines": 10, "optimal": 3093, "seed": 49612559},
    {"n_jobs": 50, "n_machines": 10, "optimal": 3037, "seed": 1899802599},
    {"n_jobs": 50, "n_machines": 10, "optimal": 2897, "seed": 2013025619},
    {"n_jobs": 50, "n_machines": 10, "optimal": 3065, "seed": 578962478},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3850, "seed": 1539989115},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3704, "seed": 691823909},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3603, "seed": 655816003},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3733, "seed": 1315102446},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3574, "seed": 1949668355},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3679, "seed": 1923497586},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3704, "seed": 1805594913},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3691, "seed": 1861070898},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3670, "seed": 715643788},
    {"n_jobs": 50, "n_machines": 20, "optimal": 3756, "seed": 464843328},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5493, "seed": 896678084},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5268, "seed": 1179439976},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5175, "seed": 1122278347},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5014, "seed": 416756875},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5250, "seed": 267829958},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5135, "seed": 1835213917},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5246, "seed": 1328833962},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5094, "seed": 1418570761},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5448, "seed": 161033112},
    {"n_jobs": 100, "n_machines": 5, "optimal": 5322, "seed": 304212574},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5770, "seed": 1539989115},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5349, "seed": 655816003},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5676, "seed": 960914243},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5781, "seed": 1915696806},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5467, "seed": 2013025619},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5303, "seed": 1168140026},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5595, "seed": 1923497586},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5617, "seed": 167698528},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5871, "seed": 1528387973},
    {"n_jobs": 100, "n_machines": 10, "optimal": 5845, "seed": 993794175},
    {"n_jobs": 100, "n_machines": 20, "optimal": 6202, "seed": 450926852},
    {"n_jobs": 100, "n_machines": 20, "optimal": 6183, "seed": 1462772409},
    {"n_jobs": 100, "n_machines": 20, "optimal": 6252, "seed": 1021685265},
    {"n_jobs": 100, "n_machines": 20, "optimal": 6254, "seed": 83696007},
    {"n_jobs": 100, "n_machines": 20, "optimal": 6314, "seed": 508154254},
    {"n_jobs": 100, "n_machines": 20, "optimal": 6331, "seed": 1861070898},
    {"n_jobs": 100, "n_machines": 20, "optimal": 6286, "seed": 26482542},
    {"n_jobs": 100, "n_machines": 20, "optimal": 6327, "seed": 444956424},
    {"n_jobs": 100, "n_machines": 20, "optimal": 6225, "seed": 2115448041},
]


# In[ ]:


# Dictionary of heuristics to try
heuristics = {
    "NEH": neh_heuristic,
    "Ham (Variance-Based)": neh_var_heuristic,
    "Palmer": palmer_heuristic,
    "SVD": svd_heuristic,
    "Eigenvector": eigenvector_heuristic,
    "NEH-RAES": neh_raes,
    "NEH-TBSMM": neh_tbsmm,
    "NEH-KK1": neh_kk1,
    "NEH-KK2": neh_kk2,
    "NEH-DONG": neh_dong,
    "Gupta": Gupta,
    "CDS": CDS,
    "Chen": Chen,
    "PPE": PPE,
    "PRSKE": PRSKE,
    "neh_trapezoidal": neh_trapezoidal,
    "neh_std": neh_std,
    "neh_palmer": neh_palmer,
    "neh_raj": neh_raj,
}
