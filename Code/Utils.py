import numpy as np
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
import time
import sys
import os
from tabulate import tabulate
import plotly.figure_factory as ff
import plotly.express as px
import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display, HTML, Markdown
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
import ipywidgets as widgets
from IPython.display import display
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tqdm import tqdm


class RandomNumberGenerator:
    def __init__(self, seed):
        self.seed = [seed]

    def unif(self, low, high):
        m = 2147483647
        a = 16807
        b = 127773
        c = 2836
        k = self.seed[0] // b
        self.seed[0] = a * (self.seed[0] % b) - k * c
        if self.seed[0] < 0:
            self.seed[0] += m
        value_0_1 = self.seed[0] / m
        return low + int(value_0_1 * (high - low + 1))


class FlowShopInstance:
    def __init__(self, seed, nb_jobs, nb_machines):
        self.rng = RandomNumberGenerator(seed)
        self.nb_jobs = nb_jobs
        self.nb_machines = nb_machines
        self.jobs_matrix = self.generate_flow_shop()

    def generate_flow_shop(self):
        d = [[0 for _ in range(self.nb_jobs)] for _ in range(self.nb_machines)]
        for i in range(self.nb_machines):
            for j in range(self.nb_jobs):
                d[i][j] = self.rng.unif(1, 99)
        return self.transpose_matrix(d)

    @staticmethod
    def transpose_matrix(matrix):
        if not matrix:
            return []
        return [[matrix[i][j] for i in range(len(matrix))] for j in range(len(matrix[0]))]

    def print_instance(self):
        print("Processing times (each row is a job):")
        for i, job in enumerate(self.jobs_matrix):
            print(f"Job {i:2d}: " + " ".join(f"{p:2d}" for p in job))
        print()


class FlowShopScheduler:
    @staticmethod
    def compute_makespan(sequence, processing_times):
        """Compute the flow shop makespan using the standard recurrence."""
        n = len(sequence)
        m = len(processing_times[0])
        C = [[0] * m for _ in range(n)]
        C[0][0] = processing_times[sequence[0]][0]
        for j in range(1, m):
            C[0][j] = C[0][j - 1] + processing_times[sequence[0]][j]
        for i in range(1, n):
            C[i][0] = C[i - 1][0] + processing_times[sequence[i]][0]
            for j in range(1, m):
                C[i][j] = max(C[i][j - 1], C[i - 1][j]) + processing_times[sequence[i]][j]
        return C[-1][-1], C

    @staticmethod
    def percentage_gap(makespan, best_known):
        """Compute the percentage gap between the computed makespan and the best known upper bound."""
        return ((makespan - best_known) / best_known) * 100

    @staticmethod
    def standardize_matrix(matrix):
        """ Standardize the job matrix column-wise (zero mean, unit variance). """
        matrix = np.array(matrix, dtype=np.float64)
        mean = np.mean(matrix, axis=0)
        std = np.std(matrix, axis=0)
        std[std == 0] = 1  # Prevent division by zero (if std is zero, keep it as 1)
        return (matrix - mean) / std


class Util:
    @staticmethod
    def mean_completion_time(comp_matrix):
        last_job_times = comp_matrix[-1]
        return sum(last_job_times) / len(last_job_times)


display(HTML("""
<style>
    .algorithm-title {
        background-color: #4a86e8;
        color: white;
        padding: 10px;
        border-radius: 5px;
        margin-top: 20px;
        margin-bottom: 10px;
    }
    .algorithm-description {
        background-color: #e8f4f8;
        padding: 10px;
        border-left: 5px solid #4a86e8;
        margin-bottom: 15px;
    }
    .algorithm-note {
        background-color: #fff9e6;
        padding: 10px;
        border-left: 5px solid #ffcc00;
        margin: 10px 0;
    }
    .code-explanation {
        background-color: #f8f8f8;
        padding: 10px;
        border-left: 5px solid #cccccc;
        margin: 10px 0;
    }
</style>
"""))

