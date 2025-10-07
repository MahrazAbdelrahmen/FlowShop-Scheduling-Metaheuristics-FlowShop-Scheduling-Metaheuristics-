#!/usr/bin/env python
#!/usr/bin/env python
# coding: utf-8

import copy
import random
import math
import time
import re
import numpy as np
import optuna
from Utils import FlowShopScheduler
from DeepMinds_FSP_Heuristics import heuristics


# ------------------------------
# Pure Simulated Annealing Algorithm
# ------------------------------


def simulated_annealing(
    jobs_matrix,
    debug=False,
    T=1.0,
    T_min=0.0001,
    alpha=0.9,
    nb_iter=100000,
    init_method="NEH",
    neigh_method="full",
    length_palier=1,
    jump_rate=0,
    jump_ratio=1.0,
    adaptive_cooling=False,
):
    def cumulate(job, previous_cumul=None):
        res = [0] * len(job)
        if previous_cumul is None:
            res[0] = job[0]
            for i in range(1, len(job)):
                res[i] = res[i - 1] + job[i]
        else:
            res[0] = previous_cumul[0] + job[0]
            for i in range(1, len(job)):
                res[i] = max(res[i - 1], previous_cumul[i]) + job[i]
        return res

    def cumulate_seq(seq):
        cumul = None
        for i in seq:
            cumul = cumulate(jobs_matrix[i], cumul)
        return cumul

    nb_jobs = len(jobs_matrix)

    if jump_rate != 0 and jump_ratio >= 1 / alpha:
        raise Exception("Y_exception: jump_ratio >= 1/alpha")

    if init_method == "random":
        seq = list(np.random.permutation(nb_jobs))
    elif re.match(r"^NEH.*", init_method):
        if init_method in heuristics:
            seq = heuristics[init_method](jobs_matrix)
        else:
            raise ValueError(
                f"NEH variant '{
                    init_method}' not found in heuristics dictionary."
            )
    else:
        raise NotImplementedError(
            f"Init method '{init_method}' not implemented in this version."
        )

    make_span = cumulate_seq(seq)[-1]
    seq_star = copy.deepcopy(seq)
    make_span_star = make_span

    temp_session = length_palier
    it = 1
    no_improvement_streak = 0

    # Variables for adaptive cooling
    if adaptive_cooling:
        temperature_history = []
        acceptance_ratio_history = []
        acceptance_count = 0
        trial_count = 0

    while T > T_min and it <= nb_iter:
        # Generate neighbor solution
        if neigh_method == "full":
            i, j = np.random.choice(nb_jobs, size=2, replace=False)
            seq_neigh = copy.deepcopy(seq)
            seq_neigh[i], seq_neigh[j] = seq_neigh[j], seq_neigh[i]
        elif neigh_method == "insert":
            i = np.random.randint(0, nb_jobs)
            j = np.random.randint(0, nb_jobs)
            if i != j:
                seq_neigh = copy.deepcopy(seq)
                job = seq_neigh.pop(i)
                seq_neigh.insert(j, job)
        elif neigh_method == "swap3":
            i, j, k = np.random.choice(nb_jobs, size=3, replace=False)
            seq_neigh = copy.deepcopy(seq)
            seq_neigh[i], seq_neigh[j], seq_neigh[k] = (
                seq_neigh[j],
                seq_neigh[k],
                seq_neigh[i],
            )
        else:  # "adjacent"
            i = np.random.randint(0, nb_jobs - 1)
            seq_neigh = copy.deepcopy(seq)
            seq_neigh[i], seq_neigh[i + 1] = seq_neigh[i + 1], seq_neigh[i]

        make_span_neigh = cumulate_seq(seq_neigh)[-1]
        delta = make_span - make_span_neigh

        if adaptive_cooling:
            trial_count += 1

        accept_move = False

        if delta > 0 or (delta <= 0 and random.random() < math.exp(delta / T)):
            accept_move = True
            if adaptive_cooling and delta <= 0:
                acceptance_count += 1

            seq = seq_neigh
            make_span = make_span_neigh

            if make_span < make_span_star:
                seq_star = copy.deepcopy(seq)
                make_span_star = make_span
                no_improvement_streak = 0
            else:
                no_improvement_streak += 1
        else:
            no_improvement_streak += 1

        temp_session -= 1
        if temp_session == 0:
            # Temperature update
            if adaptive_cooling and trial_count > 0:
                current_acceptance_ratio = acceptance_count / trial_count
                temperature_history.append(T)
                acceptance_ratio_history.append(current_acceptance_ratio)

                # Adjust cooling rate based on acceptance ratio
                if len(acceptance_ratio_history) >= 3:
                    if current_acceptance_ratio > 0.8:
                        T *= alpha * 0.9
                    elif current_acceptance_ratio < 0.1:
                        T *= alpha * 1.1
                    else:
                        T *= alpha
                else:
                    T *= alpha

                acceptance_count = 0
                trial_count = 0
            else:
                T = T * jump_ratio if random.random() < jump_rate else T * alpha

            temp_session = length_palier

        it += 1
        if debug and it % 1000 == 0:
            print(
                f"Iteration: {it}, Temp: {T:.5f}, Current MakeSpan: {
                    make_span}, Best: {make_span_star}"
            )

    return seq_star


def optimize_SA_parameters(jobs_matrix, n_trials=100, time_limit=60):
    def objective(trial):
        T = trial.suggest_float("T", 0.5, 10.0, log=True)
        T_min = trial.suggest_float("T_min", 0.00001, 0.01, log=True)
        alpha = trial.suggest_float("alpha", 0.8, 0.99)
        nb_iter = trial.suggest_int("nb_iter", 10000, 100000)
        neigh_method = trial.suggest_categorical(
            "neigh_method", ["full", "adjacent", "insert", "swap3"]
        )
        length_palier = trial.suggest_int("length_palier", 1, 10)
        jump_rate = trial.suggest_float("jump_rate", 0.0, 0.2)
        jump_ratio = trial.suggest_float("jump_ratio", 0.5, 0.99)
        adaptive_cooling = trial.suggest_categorical("adaptive_cooling", [True, False])

        start_time = time.time()
        try:
            best_seq = simulated_annealing(
                jobs_matrix,
                T=T,
                T_min=T_min,
                alpha=alpha,
                nb_iter=nb_iter,
                init_method="NEH",
                neigh_method=neigh_method,
                length_palier=length_palier,
                jump_rate=jump_rate,
                jump_ratio=jump_ratio,
                adaptive_cooling=adaptive_cooling,
            )
            makespan, _ = FlowShopScheduler.compute_makespan(best_seq, jobs_matrix)
            return makespan
        except Exception as e:
            print(f"Trial failed: {e}")
            return float("inf")
        finally:
            elapsed_time = time.time() - start_time
            if elapsed_time > time_limit:
                trial.report(float("inf"), 0)
                trial.should_prune()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, timeout=time_limit)

    print("Best parameters for Simulated Annealing:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    return study.best_params


def SA_with_auto_tuning(jobs_matrix, time_budget=120):
    tuning_time = time_budget // 3
    best_params = optimize_SA_parameters(
        jobs_matrix, n_trials=20, time_limit=tuning_time
    )

    best_seq = simulated_annealing(jobs_matrix, **best_params)

    return best_seq


# ------------------------------
# Iterated Local Search (ILS)
# ------------------------------
def apply_perturbation(solution, perturbation_strength):
    perturbed = solution.copy()
    n = len(perturbed)
    for _ in range(perturbation_strength):
        i, j = random.sample(range(n), 2)
        perturbed[i], perturbed[j] = perturbed[j], perturbed[i]
    return perturbed


def local_search(solution, jobs_matrix, max_iterations=200):
    best_solution = solution.copy()
    best_makespan, _ = FlowShopScheduler.compute_makespan(best_solution, jobs_matrix)
    improved = True
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1

        # all possible swaps (swap neighborhood)
        for i in range(len(solution)):
            for j in range(i + 1, len(solution)):
                neighbor = best_solution.copy()
                neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
                makespan, _ = FlowShopScheduler.compute_makespan(neighbor, jobs_matrix)
                if makespan < best_makespan:
                    best_solution = neighbor
                    best_makespan = makespan
                    improved = True
                    break
            if improved:
                break

    return best_solution, best_makespan


def insertion_local_search(solution, jobs_matrix, max_iterations=700):
    best_solution = solution.copy()
    best_makespan, _ = FlowShopScheduler.compute_makespan(best_solution, jobs_matrix)
    improved = True
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1

        # trying all possible insertions
        for i in range(len(solution)):
            job = best_solution[i]
            current = best_solution.copy()
            del current[i]

            for j in range(len(solution)):
                # skipping if insertion position is the same as removal
                if j == i or (j == i + 1 and j < len(solution)):
                    continue
                neighbor = current.copy()
                neighbor.insert(j, job)
                makespan, _ = FlowShopScheduler.compute_makespan(neighbor, jobs_matrix)
                if makespan < best_makespan:
                    best_solution = neighbor
                    best_makespan = makespan
                    improved = True
                    break
            if improved:
                break

    return best_solution, best_makespan


def acceptance_criterion(current_makespan, new_makespan, temperature):
    if new_makespan <= current_makespan:
        return True
    else:
        delta = new_makespan - current_makespan
        probability = math.exp(-delta / temperature)
        return random.random() < probability


def iterated_local_search(
    jobs_matrix,
    time_limit=200,
    perturbation_strength=2,
    init_func=None,
    local_search_type="insertion",
    adaptive_perturbation=True,
    use_path_relinking=False,
):
    num_jobs = len(jobs_matrix)

    # Generate initial solution
    if init_func:
        current_solution = init_func(jobs_matrix)
    else:
        current_solution = list(range(num_jobs))
        random.shuffle(current_solution)

    # Apply local search to initial solution
    if local_search_type == "insertion":
        current_solution, current_makespan = insertion_local_search(
            current_solution, jobs_matrix
        )
    elif local_search_type == "swap":
        current_solution, current_makespan = local_search(current_solution, jobs_matrix)
    else:  # combined
        current_solution, current_makespan = insertion_local_search(
            current_solution, jobs_matrix
        )
        current_solution, current_makespan = local_search(current_solution, jobs_matrix)

    best_solution = current_solution.copy()
    best_makespan = current_makespan

    # Elite solutions for path relinking
    elite_solutions = [(best_solution.copy(), best_makespan)]
    max_elite_size = 10

    start_time = time.time()
    iteration = 0
    temperature = 10.0  # initial temperature for acceptance criterion
    cooling_rate = 0.95

    # vars for adaptive perturbation
    non_improving_iterations = 0
    max_non_improving = 20

    while time.time() - start_time < time_limit:
        iteration += 1

        # perturbation strength based on search progress
        if adaptive_perturbation:
            if non_improving_iterations > max_non_improving:
                perturbation_strength = min(num_jobs // 2, perturbation_strength + 1)
                non_improving_iterations = 0

        # perturbation to current solution
        perturbed_solution = apply_perturbation(current_solution, perturbation_strength)

        # local search to perturbed solution
        if local_search_type == "insertion":
            improved_solution, improved_makespan = insertion_local_search(
                perturbed_solution, jobs_matrix
            )
        elif local_search_type == "swap":
            improved_solution, improved_makespan = local_search(
                perturbed_solution, jobs_matrix
            )
        else:  # combined
            improved_solution, improved_makespan = insertion_local_search(
                perturbed_solution, jobs_matrix
            )
            improved_solution, improved_makespan = local_search(
                improved_solution, jobs_matrix
            )

        #  acceptance criterion
        if acceptance_criterion(current_makespan, improved_makespan, temperature):
            current_solution = improved_solution
            current_makespan = improved_makespan
            non_improving_iterations = 0
        else:
            non_improving_iterations += 1

        # updating best solution
        if improved_makespan < best_makespan:
            best_solution = improved_solution.copy()
            best_makespan = improved_makespan
            non_improving_iterations = 0

            # adding to elite solutions
            elite_solutions.append((best_solution.copy(), best_makespan))
            elite_solutions.sort(key=lambda x: x[1])  # Sort by makespan
            if len(elite_solutions) > max_elite_size:
                elite_solutions.pop()  # Remove worst solution
        else:
            non_improving_iterations += 1

        # Path relinking between elite solutions
        if use_path_relinking and iteration % 10 == 0 and len(elite_solutions) >= 2:
            # selecting two random elite solutions
            idx1, idx2 = random.sample(range(len(elite_solutions)), 2)
            sol1, _ = elite_solutions[idx1]
            sol2, _ = elite_solutions[idx2]

            # generating path between sol1 and sol2
            path_solution = path_relinking(sol1, sol2, jobs_matrix)

            # local search to path solution
            if local_search_type == "insertion":
                path_solution, path_makespan = insertion_local_search(
                    path_solution, jobs_matrix
                )
            else:
                path_solution, path_makespan = local_search(path_solution, jobs_matrix)

            # updating best solution
            if path_makespan < best_makespan:
                best_solution = path_solution.copy()
                best_makespan = path_makespan

                # Add to elite solutions
                elite_solutions.append((best_solution.copy(), best_makespan))
                elite_solutions.sort(key=lambda x: x[1])  # Sort by makespan
                if len(elite_solutions) > max_elite_size:
                    elite_solutions.pop()  # Remove worst solution

        # updating temperature
        if iteration % 10 == 0:
            temperature *= cooling_rate

    return best_solution, best_makespan


def path_relinking(solution1, solution2, jobs_matrix):
    makespan1, _ = FlowShopScheduler.compute_makespan(solution1, jobs_matrix)
    makespan2, _ = FlowShopScheduler.compute_makespan(solution2, jobs_matrix)

    if makespan1 <= makespan2:
        start_sol = solution1.copy()
        target_sol = solution2
    else:
        start_sol = solution2.copy()
        target_sol = solution1

    # Find differences between solutions
    differences = []
    for i, job in enumerate(start_sol):
        if job != target_sol[i]:
            # Find position of start_sol[i] in target_sol
            j = target_sol.index(job)
            differences.append((i, j))

    # Apply half of the differences
    num_changes = len(differences) // 2
    for i in range(num_changes):
        pos1, pos2 = differences[i]
        # Swap positions to move towards target solution
        start_sol[pos1], start_sol[pos2] = start_sol[pos2], start_sol[pos1]

    return start_sol


def optimize_ILS_parameters(jobs_matrix, n_trials=50, time_limit=60):
    """
    Optimize parameters for Iterated Local Search using Optuna
    """

    def objective(trial):
        time_limit_ils = trial.suggest_int("time_limit", 30, 180)
        perturbation_strength = trial.suggest_int("perturbation_strength", 1, 5)
        local_search_type = trial.suggest_categorical(
            "local_search_type", ["insertion", "swap", "combined"]
        )
        adaptive_perturbation = trial.suggest_categorical(
            "adaptive_perturbation", [True, False]
        )
        use_path_relinking = trial.suggest_categorical(
            "use_path_relinking", [True, False]
        )

        init_func = heuristics["NEH"]

        start_time = time.time()
        try:
            best_seq, best_makespan = iterated_local_search(
                jobs_matrix,
                time_limit=time_limit_ils,
                perturbation_strength=perturbation_strength,
                init_func=init_func,
                local_search_type=local_search_type,
                adaptive_perturbation=adaptive_perturbation,
                use_path_relinking=use_path_relinking,
            )
            return best_makespan
        except Exception as e:
            print(f"Trial failed: {e}")
            return float("inf")
        finally:
            elapsed_time = time.time() - start_time
            if elapsed_time > time_limit:
                trial.report(float("inf"), 0)
                trial.should_prune()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, timeout=time_limit)

    print("Best parameters for Iterated Local Search:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    return study.best_params


def ILS(jobs_matrix, init_method="NEH"):
    """
    Run ILS with default parameters
    """
    init_func_v = None
    num_jobs = len(jobs_matrix)
    try:
        if init_method == "random":
            # we use a random permutation if method is 'random'
            initial_solution = list(np.random.permutation(num_jobs))
        elif re.match(r"^NEH.*", init_method):
            if init_method in heuristics:
                init_func_v = heuristics[init_method]
            else:
                raise ValueError(
                    f"NEH variant '{
                        init_method}' not found in heuristics dictionary."
                )
        else:
            raise NotImplementedError(
                f"Init method '{init_method}' not implemented in this version."
            )

        # we create the initial solution using the selected initialization function.
        if init_func_v:
            initial_solution = init_func_v(jobs_matrix)
        else:
            initial_solution = list(range(num_jobs))
            random.shuffle(initial_solution)
    except (ImportError, NameError):
        initial_solution = list(range(num_jobs))
        random.shuffle(initial_solution)

    best_sequence, best_makespan = iterated_local_search(
        jobs_matrix,
        time_limit=200,
        perturbation_strength=2,
        init_func=init_func_v,
        local_search_type="insertion",
        adaptive_perturbation=True,
    )

    return best_sequence


def ILS_with_auto_tuning(jobs_matrix, time_budget=180, init_method="NEH"):
    """
    Run ILS with automatic parameter tuning
    """
    init_func_v = None
    if init_method == "random":

        def init_func_v(x):
            return list(np.random.permutation(len(x)))
    elif re.match(r"^NEH.*", init_method):
        if init_method in heuristics:
            init_func_v = heuristics[init_method]

    # Allocate time for parameter tuning
    tuning_time = min(60, time_budget // 3)
    remaining_time = time_budget - tuning_time

    # Optimize parameters
    best_params = optimize_ILS_parameters(
        jobs_matrix, n_trials=20, time_limit=tuning_time
    )

    # Run ILS with optimized parameters
    best_sequence, _ = iterated_local_search(
        jobs_matrix, time_limit=remaining_time, init_func=init_func_v, **best_params
    )

    return best_sequence


# -----------------------------------------
# -----------------MA----------------------
# -----------------------------------------


MAX_SOLUTION_NO = 300
MIN_CYCLE = 100
MAX_NBR_SOL_CYCLE = MAX_SOLUTION_NO / MIN_CYCLE
INIT_RATIO = 0.5
SAMP_RATIO = round(1.0 - INIT_RATIO, 2)
MAX_SAMP = int(MAX_NBR_SOL_CYCLE * SAMP_RATIO)
MAX_INIT = int(MAX_NBR_SOL_CYCLE * INIT_RATIO)
MAX_REJECTED_MOVES = int(math.ceil(MAX_INIT / 2))


class FlowShopSolution:
    """Represents a solution for the flow shop problem"""

    def __init__(self, job_sequence=None, jobs_matrix=None):
        self.job_sequence = job_sequence  # Sequence of jobs
        self.jobs_matrix = jobs_matrix  # Processing time matrix
        self.makespan = float("inf")  # Equivalent to objectiveValue
        if job_sequence is not None and jobs_matrix is not None:
            self.calculate_makespan()

    def calculate_makespan(self):
        """Calculate makespan (total completion time) for the current job sequence"""
        if self.job_sequence is None or self.jobs_matrix is None:
            return

        n_jobs = len(self.job_sequence)
        n_machines = len(self.jobs_matrix[0])

        # Initialize completion times
        completion_times = [[0 for _ in range(n_machines)] for _ in range(n_jobs)]

        # Calculate completion time for first job
        for m in range(n_machines):
            if m == 0:
                completion_times[0][m] = self.jobs_matrix[self.job_sequence[0]][m]
            else:
                completion_times[0][m] = (
                    completion_times[0][m - 1]
                    + self.jobs_matrix[self.job_sequence[0]][m]
                )

        # Calculate completion times for remaining jobs
        for j in range(1, n_jobs):
            for m in range(n_machines):
                if m == 0:
                    completion_times[j][m] = (
                        completion_times[j - 1][m]
                        + self.jobs_matrix[self.job_sequence[j]][m]
                    )
                else:
                    completion_times[j][m] = (
                        max(completion_times[j][m - 1], completion_times[j - 1][m])
                        + self.jobs_matrix[self.job_sequence[j]][m]
                    )

        # Makespan is the completion time of the last job on the last machine
        self.makespan = completion_times[n_jobs - 1][n_machines - 1]
        return self.makespan

    def build_initial_solution(self, init_method="NEH"):
        """Generate initial solution using specified method"""
        num_jobs = len(self.jobs_matrix)

        try:
            if init_method == "random":
                # Random permutation if method is 'random'
                self.job_sequence = list(np.random.permutation(num_jobs))
            elif re.match(r"^NEH.*", init_method):
                if heuristics and init_method in heuristics:
                    self.job_sequence = heuristics[init_method](self.jobs_matrix)
                else:
                    # Fallback to basic NEH
                    self.job_sequence = self.neh_heuristic(self.jobs_matrix)
            else:
                raise ValueError(f"Unknown initialization method: {init_method}")

            self.calculate_makespan()

        except (ImportError, NameError) as e:
            print(f"Fallback to random initialization: {str(e)}")
            self.job_sequence = list(range(num_jobs))
            random.shuffle(self.job_sequence)
            self.calculate_makespan()

    def build_neighbor_solution(self):
        """Generate a neighbor solution by swapping two random jobs"""
        new_sequence = self.job_sequence.copy()
        n_jobs = len(new_sequence)

        # Select two random positions and swap
        i, j = random.sample(range(n_jobs), 2)
        new_sequence[i], new_sequence[j] = new_sequence[j], new_sequence[i]

        return new_sequence


class FlowShopMA:
    """Memetic Algorithm for Flow Shop Problem"""

    def __init__(self, jobs_matrix, init_method="NEH"):
        self.jobs_matrix = jobs_matrix
        self.s = None  # Current solution
        self.s_prime = None  # Solution after random move
        self.s_best = None  # Best solution found
        self.solutionNo = 0  # Number of solutions evaluated
        self.archiveList = list()  # Archive of solutions
        self.init_method = init_method

        # Register default NEH if not provided
        if "NEH" not in heuristics:
            self.heuristics["NEH"] = FlowShopSolution.neh_heuristic

    def initialize_procedure(self):
        """Initialize the algorithm with configured method"""
        self.solutionNo += 1
        self.s = FlowShopSolution(jobs_matrix=self.jobs_matrix)

        self.s.build_initial_solution(init_method=self.init_method)
        self.s_best = copy.deepcopy(self.s)
        self.archiveList.append((copy.deepcopy(self.s.job_sequence), self.s.makespan))

        return self.s.makespan

    def initialization_procedure(self):
        """Perform the initialization procedure"""
        listOfRejMoves = list()
        numRejMoves = 0
        iteration = 0
        bestSolutionChange = False

        while numRejMoves < MAX_REJECTED_MOVES and iteration < MAX_INIT:
            # Generate a new solution
            self.solutionNo += 1
            self.s_prime = FlowShopSolution(
                self.s.build_neighbor_solution(), self.jobs_matrix
            )

            energyChange = self.s_prime.makespan - self.s.makespan
            if energyChange >= 0:  # If new solution is worse or equal
                listOfRejMoves.append(energyChange)
                numRejMoves += 1
            else:  # If new solution is better
                numRejMoves = 0
                self.s = copy.deepcopy(self.s_prime)
                self.archiveList.append(
                    (copy.deepcopy(self.s.job_sequence), self.s.makespan)
                )

                if self.s.makespan < self.s_best.makespan:
                    self.s_best = copy.deepcopy(self.s)
                    bestSolutionChange = True

            iteration += 1

        return self.calculate_d_value(listOfRejMoves), bestSolutionChange

    def sampling_procedure(self, dvalue):
        """Perform the sampling procedure"""
        D_I = dvalue
        cycle_count = 0
        E_D = D_I
        bestSolutionChange = False

        while cycle_count < MAX_SAMP:
            # Generate a new solution
            self.solutionNo += 1
            self.s_prime = FlowShopSolution(
                self.s.build_neighbor_solution(), self.jobs_matrix
            )

            acceptModel = False
            energyChange = self.s_prime.makespan - self.s.makespan

            if energyChange <= 0:  # If new solution is better or equal
                acceptModel = True

                if acceptModel:
                    self.s = copy.deepcopy(self.s_prime)
                    self.archiveList.append(
                        (copy.deepcopy(self.s.job_sequence), self.s.makespan)
                    )
                    E_D = E_D - energyChange

            elif energyChange > 0:  # If new solution is worse
                if E_D - energyChange >= 0:  # But within acceptable threshold
                    acceptModel = True
                    self.s = copy.deepcopy(self.s_prime)
                    self.archiveList.append(
                        (copy.deepcopy(self.s.job_sequence), self.s.makespan)
                    )
                    E_D = E_D - energyChange

            if acceptModel and self.s_prime.makespan < self.s_best.makespan:
                self.s_best = copy.deepcopy(self.s)
                bestSolutionChange = True

            cycle_count += 1

        return bestSolutionChange

    def calculate_d_value(self, rejected_moves):
        """Calculate the D value for the sampling procedure"""
        if len(rejected_moves) != 0:
            return np.median(np.array(rejected_moves))
        return 0.05

    def start_algorithm(self):
        """Start the memetic algorithm"""
        random.seed(42)

        self.initialize_procedure()
        cycle_count = 1
        max_cycle = 0

        while self.solutionNo < MAX_SOLUTION_NO:
            D, bestChange = self.initialization_procedure()
            if self.solutionNo >= MAX_SOLUTION_NO:
                break

            solutionChange = self.sampling_procedure(D)

            if solutionChange or bestChange:
                max_cycle = 0
            else:
                max_cycle += 1

            cycle_count += 1

        sortedList = sorted(self.archiveList, key=lambda x: x[1])[
            :5
        ]  # This is not even used

        return self.s_best.job_sequence


def solve_flow_shop_MA(jobs_matrix, init_method="NEH"):
    algorithm = FlowShopMA(jobs_matrix, init_method=init_method)
    best_sequence = algorithm.start_algorithm()
    return best_sequence


# ----------------------------------------
# Dictionary of meta-heuristics to try out
# ----------------------------------------
meta_heuristics = {
    "ILS": ILS_with_auto_tuning,
    "SA": SA_with_auto_tuning,
    "MA": solve_flow_shop_MA,
}
